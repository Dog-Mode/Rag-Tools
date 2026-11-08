"""Recuperação auditável de documentos, sem resolver identidade de materiais.

O backend padrão é um baseline LOCAL de LSA (TF-IDF + TruncatedSVD). Ele
aprende apenas o vocabulário e a projeção do corpus fornecido ao construtor;
não é um modelo neural pré-treinado e nunca é ajustado com consultas.

Backends opcionais exigem seleção/configuração explícita e falham se não
estiverem disponíveis. Nenhuma falha de provedor aciona o baseline local.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import importlib
import json
import logging
import math
from numbers import Integral
import os
from pathlib import Path
import re
from typing import Any
import unicodedata
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

import numpy as np

logger = logging.getLogger(__name__)


class BackendUnavailableError(RuntimeError):
    """O backend escolhido não pôde ser usado; não houve fallback."""


class EmbeddingResponseError(RuntimeError):
    """Resposta de embeddings inválida ou incompatível com o índice."""


_TOKEN_PATTERN = re.compile(r"[^\W_]+(?:[._,/+\-][^\W_]+)*", re.UNICODE)
_MISSING = object()


def normalize_lexical(text: str) -> str:
    """Remove acentos e normaliza caixa/espaço, preservando pontuação."""
    value = unicodedata.normalize("NFKD", text)
    value = "".join(char for char in value if not unicodedata.combining(char))
    return " ".join(value.upper().split())


def tokenize(text: str) -> list[str]:
    """Preserva tokens como 6205-2RS/C3, M12X1,5 e 1.1/4POL.

    Não há dicionário de sinônimos de cenários, respostas ou referências.
    Separadores internos de códigos não são removidos ou reinterpretados.
    """
    return _TOKEN_PATTERN.findall(normalize_lexical(text))


def _unit_rows(values: Any, rows: int, dimensions: int | None = None) -> np.ndarray:
    try:
        matrix = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        logger.warning("Embedding matrix rejected: type=%s", type(exc).__name__)
        raise EmbeddingResponseError("Embeddings devem ser matrizes numéricas.") from exc
    if matrix.ndim != 2 or matrix.shape[0] != rows:
        raise EmbeddingResponseError("Quantidade/formato de embeddings não corresponde às entradas.")
    if dimensions is not None and matrix.shape[1] != dimensions:
        raise EmbeddingResponseError("A dimensão do embedding mudou em relação ao índice.")
    if matrix.shape[1] == 0 and rows and dimensions != 0:
        raise EmbeddingResponseError("O provedor devolveu embeddings sem dimensões.")
    if not np.isfinite(matrix).all():
        raise EmbeddingResponseError("Embeddings contêm NaN ou infinito.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} deve ser um inteiro positivo.")
    return int(value)


class _LSABackend:
    name = "lsa"

    def __init__(self, *, dimensions: int, random_state: int, max_features: int | None):
        try:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            import sklearn
        except ImportError as exc:
            logger.warning("LSA dependency unavailable: type=%s", type(exc).__name__)
            raise BackendUnavailableError("O backend lsa exige scikit-learn instalado.") from exc
        self.version = sklearn.__version__
        self.requested_dimensions = dimensions
        self.random_state = random_state
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize, token_pattern=None, lowercase=False,
            ngram_range=(1, 2), sublinear_tf=True, max_features=max_features,
            dtype=np.float64,
        )
        self._svd_type = TruncatedSVD
        self.svd = None
        self.dimensions = 0
        self.vocabulary_size = 0
        self.representation = "empty_corpus"

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        # Esta é a única operação de ajuste. search() usa apenas transform().
        if not texts or not any(tokenize(text) for text in texts):
            self.representation = "empty_vocabulary"
            return np.zeros((len(texts), 0), dtype=np.float64)
        matrix = self.vectorizer.fit_transform(texts)
        self.vocabulary_size = int(matrix.shape[1])
        if matrix.shape[1] == 1:
            # TruncatedSVD exige ao menos duas features. O caso degenerado é
            # explícito na proveniência; não se troca de provedor.
            projected = matrix.toarray()
            self.representation = "single_feature_tfidf"
        else:
            n_components = min(self.requested_dimensions, *matrix.shape)
            self.svd = self._svd_type(
                n_components=n_components, algorithm="randomized",
                n_iter=7, random_state=self.random_state,
            )
            # Corpus com uma linha/variância zero pode ter razão de variância
            # indefinida. Esse diagnóstico não é utilizado como score.
            with np.errstate(divide="ignore", invalid="ignore"):
                projected = self.svd.fit_transform(matrix)
            self.representation = "tfidf_truncated_svd"
        self.dimensions = int(projected.shape[1])
        return _unit_rows(projected, len(texts), self.dimensions)

    def encode_query(self, text: str) -> np.ndarray:
        if self.dimensions == 0:
            return np.zeros((1, 0), dtype=np.float64)
        matrix = self.vectorizer.transform([text])
        projected = self.svd.transform(matrix) if self.svd is not None else matrix.toarray()
        return _unit_rows(projected, 1, self.dimensions)

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "label": "Baseline semântico local: LSA (TF-IDF + TruncatedSVD)",
            "pretrained_neural_model": False,
            "fit_scope": "corpus_documents_only",
            "queries_used_for_fit": False,
            "representation": self.representation,
            "dimensions": self.dimensions,
            "requested_dimensions": self.requested_dimensions,
            "vocabulary_size": self.vocabulary_size,
            "random_state": self.random_state,
            "max_features": self.max_features,
            "tfidf_ngram_range": [1, 2],
            "tfidf_sublinear_tf": True,
            "sklearn_version": self.version,
            "limitation": "Aprende coocorrências do corpus; não fornece semântica neural pré-treinada.",
        }


class _SentenceTransformerBackend:
    name = "sentence_transformers"

    def __init__(self, *, model: str, query_prefix: str | None, document_prefix: str | None,
                 batch_size: int, device: str, local_files_only: bool,
                 revision: str | None):
        try:
            module = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            logger.warning("Neural dependency unavailable: type=%s", type(exc).__name__)
            raise BackendUnavailableError(
                "O backend sentence_transformers exige sentence-transformers e suas dependências. "
                "Instale-as e disponibilize o modelo; nenhum fallback foi executado."
            ) from exc
        self.model_name = model
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.batch_size = batch_size
        self.device = device
        self.local_files_only = local_files_only
        self.revision = revision
        self.version = getattr(module, "__version__", "unknown")
        try:
            self.model = module.SentenceTransformer(
                model_name_or_path=model, device=device,
                local_files_only=local_files_only, revision=revision,
                trust_remote_code=False,
            )
        except Exception as exc:
            logger.warning("Neural model load failed: type=%s", type(exc).__name__)
            raise BackendUnavailableError(
                f"Não foi possível carregar o modelo solicitado ({type(exc).__name__}). "
                "Verifique o caminho/cache e local_files_only; nenhum fallback foi executado."
            ) from None
        self.dimensions = int(self.model.get_sentence_embedding_dimension() or 0)
        self.encoding_api = (
            "encode_document/encode_query"
            if callable(getattr(self.model, "encode_document", None))
            and callable(getattr(self.model, "encode_query", None)) else "encode"
        )

    def _encode(self, texts: list[str], *, query: bool, prompt_override=_MISSING) -> np.ndarray:
        prefix = (self.query_prefix if query else self.document_prefix) if prompt_override is _MISSING else prompt_override
        method_name = "encode_query" if query else "encode_document"
        method = getattr(self.model, method_name) if self.encoding_api != "encode" else self.model.encode
        try:
            prompt_options = {"prompt": prefix} if prefix is not None else {}
            values = method(
                texts, **prompt_options, batch_size=self.batch_size,
                show_progress_bar=False, convert_to_numpy=True,
                normalize_embeddings=False,
            )
        except Exception as exc:
            logger.warning("Embedding inference failed: type=%s", type(exc).__name__)
            raise BackendUnavailableError(
                f"O modelo solicitado falhou ao gerar embeddings ({type(exc).__name__}); sem fallback."
            ) from None
        matrix = _unit_rows(values, len(texts), self.dimensions or None)
        self.dimensions = int(matrix.shape[1])
        return matrix

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        positions = [i for i, text in enumerate(texts) if text.strip()]
        if not positions:
            return np.zeros((len(texts), self.dimensions), dtype=np.float64)
        embedded = self._encode([texts[i] for i in positions], query=False)
        result = np.zeros((len(texts), self.dimensions), dtype=np.float64)
        result[positions] = embedded
        return result

    def encode_query(self, text: str) -> np.ndarray:
        return self._encode([text], query=True)

    def describe(self) -> dict:
        return {
            "backend": self.name, "label": "Embeddings de modelo SentenceTransformer",
            "pretrained_neural_model": True, "fit_scope": "none_embedding_inference_only",
            "queries_used_for_fit": False, "model": self.model_name,
            "revision": self.revision, "dimensions": self.dimensions,
            "query_prefix": self.query_prefix, "document_prefix": self.document_prefix,
            "batch_size": self.batch_size, "device": self.device,
            "local_files_only": self.local_files_only, "trust_remote_code": False,
            "encoding_api": self.encoding_api, "sentence_transformers_version": self.version,
        }


class _OpenAICompatibleBackend:
    name = "openai_compatible"

    def __init__(self, *, model: str, endpoint: str | None, base_url: str | None,
                 api_key_env: str, query_prefix: str, document_prefix: str,
                 batch_size: int, timeout: float, embedding_dimensions: int | None):
        if endpoint and base_url:
            raise ValueError("Informe endpoint ou base_url, não ambos.")
        if not endpoint and not base_url:
            raise ValueError("O backend openai_compatible exige endpoint ou base_url explícito.")
        url = endpoint or (base_url.rstrip("/") + "/embeddings")
        parsed = urllib_parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("endpoint deve ser uma URL HTTP(S) válida.")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Use uma URL sem credenciais/query; a chave vem de api_key_env.")
        if parsed.scheme == "http" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("Endpoints remotos com chave devem usar HTTPS.")
        if not isinstance(api_key_env, str) or not api_key_env:
            raise ValueError("api_key_env deve nomear a variável de ambiente da chave.")
        secret = os.environ.get(api_key_env)
        if not secret:
            raise BackendUnavailableError(
                f"A variável {api_key_env} não está definida; o endpoint não foi chamado e não houve fallback."
            )
        if timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("timeout deve ser positivo e finito.")
        self.endpoint = url
        self.model_name = model
        self.api_key_env = api_key_env
        self._api_key = secret
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.batch_size = batch_size
        self.timeout = timeout
        self.requested_dimensions = embedding_dimensions
        self.dimensions = embedding_dimensions or 0
        self.response_model = None

    def _request(self, texts: list[str]) -> np.ndarray:
        payload = {"input": texts, "model": self.model_name, "encoding_format": "float"}
        if self.requested_dimensions is not None:
            payload["dimensions"] = self.requested_dimensions
        request = urllib_request.Request(
            self.endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # urllib não deve encaminhar a chave se o serviço responder com redirect.
        request.add_unredirected_header("Authorization", f"Bearer {self._api_key}")
        try:
            with urllib_request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib_error.HTTPError as exc:
            # Não expor corpo de resposta, headers ou credenciais em logs.
            logger.warning("Embedding endpoint failed: status=%s", exc.code)
            raise BackendUnavailableError(f"Endpoint de embeddings devolveu HTTP {exc.code}; sem fallback.") from None
        except (urllib_error.URLError, TimeoutError, OSError) as exc:
            logger.warning("Embedding transport failed: type=%s", type(exc).__name__)
            raise BackendUnavailableError("Endpoint de embeddings indisponível ou com timeout; sem fallback.") from None
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.warning("Embedding response rejected: type=%s", type(exc).__name__)
            raise EmbeddingResponseError("Endpoint não devolveu JSON válido.") from exc
        if not isinstance(result, dict) or not isinstance(result.get("data"), list):
            raise EmbeddingResponseError("Resposta de embeddings sem data válido.")
        entries = result["data"]
        if len(entries) != len(texts):
            raise EmbeddingResponseError("Quantidade de embeddings difere da quantidade de entradas.")
        by_index = {}
        for entry in entries:
            if not isinstance(entry, dict):
                raise EmbeddingResponseError("Entrada de embedding inválida.")
            index = entry.get("index")
            if isinstance(index, bool) or not isinstance(index, int) or index not in range(len(texts)) or index in by_index:
                raise EmbeddingResponseError("Índices de embeddings inválidos ou repetidos.")
            by_index[index] = entry.get("embedding")
        observed_model = result.get("model")
        if observed_model is not None and not isinstance(observed_model, str):
            raise EmbeddingResponseError("Identificador de modelo inválido na resposta.")
        if self.response_model and observed_model and self.response_model != observed_model:
            raise EmbeddingResponseError("O modelo retornado pelo endpoint mudou durante o uso do índice.")
        if observed_model:
            self.response_model = observed_model
        matrix = _unit_rows([by_index[i] for i in range(len(texts))], len(texts), self.dimensions or None)
        self.dimensions = int(matrix.shape[1])
        return matrix

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        positions = [i for i, text in enumerate(texts) if text.strip()]
        batches = []
        for start in range(0, len(positions), self.batch_size):
            batch = positions[start:start + self.batch_size]
            batches.append(self._request([self.document_prefix + texts[i] for i in batch]))
        result = np.zeros((len(texts), self.dimensions), dtype=np.float64)
        if batches:
            result[positions] = np.vstack(batches)
        return result

    def encode_query(self, text: str) -> np.ndarray:
        return self._request([self.query_prefix + text])

    def describe(self) -> dict:
        return {
            "backend": self.name, "label": "Embeddings por endpoint compatível com OpenAI",
            "fit_scope": "none_external_embedding_inference_only", "queries_used_for_fit": False,
            "model": self.model_name, "response_model": self.response_model,
            "endpoint": self.endpoint, "api_key_env": self.api_key_env,
            "dimensions": self.dimensions, "requested_dimensions": self.requested_dimensions,
            "query_prefix": self.query_prefix, "document_prefix": self.document_prefix,
            "batch_size": self.batch_size, "timeout": self.timeout,
        }


def _validate_filters(filters: Mapping | None) -> dict:
    if filters is None:
        return {}
    if not isinstance(filters, Mapping):
        raise TypeError("filters deve ser um mapeamento de campos de metadata.")
    for key, condition in filters.items():
        if not isinstance(key, str):
            raise TypeError("As chaves de filters devem ser strings.")
        if isinstance(condition, Mapping):
            if not condition or set(condition) - {"$eq", "$ne", "$in", "$exists"}:
                raise ValueError("Operador de filtro não suportado; use $eq, $ne, $in ou $exists.")
            if "$in" in condition and not isinstance(condition["$in"], (list, tuple, set, frozenset)):
                raise TypeError("$in exige uma coleção de valores.")
            if "$exists" in condition and not isinstance(condition["$exists"], bool):
                raise TypeError("$exists exige booleano.")
    return dict(filters)


def _value_matches(actual: Any, expected: Any) -> bool:
    if actual is _MISSING:
        return False
    many = (list, tuple, set, frozenset)
    actual_values = actual if isinstance(actual, many) else [actual]
    expected_values = expected if isinstance(expected, many) else [expected]
    return any(value == allowed for value in actual_values for allowed in expected_values)


def _matches(metadata: dict, filters: dict) -> bool:
    for key, condition in filters.items():
        actual = metadata.get(key, _MISSING)
        if not isinstance(condition, Mapping):
            if not _value_matches(actual, condition):
                return False
            continue
        if "$exists" in condition and (actual is not _MISSING) != condition["$exists"]:
            return False
        if "$eq" in condition and (actual is _MISSING or actual != condition["$eq"]):
            return False
        if "$ne" in condition and (actual is _MISSING or actual == condition["$ne"]):
            return False
        if "$in" in condition and not _value_matches(actual, condition["$in"]):
            return False
    return True


class Retriever:
    """Índice de documentos com BM25, cosseno semântico e fusão RRF.

    ``filters`` aplica AND entre campos de metadata, antes do ranking.
    Um valor simples corresponde ao próprio valor ou a um elemento de lista;
    uma lista de opções corresponde a qualquer opção. Operadores explícitos:
    ``$eq``, ``$ne``, ``$in`` e ``$exists``. Não há filtro por gabarito.

    Scores são valores de ranking, NÃO probabilidades de identidade/correção.
    ``candidate_pool_size`` limita candidatos de cada fonte na fusão, sendo
    sempre ampliado a pelo menos ``k``. Empates usam ID para reprodutibilidade.
    """

    def __init__(self, documents: list[dict], backend: str = "lsa", *,
                 dimensions: int = 128, random_state: int = 42,
                 max_features: int | None = 50_000,
                 bm25_k1: float = 1.5, bm25_b: float = 0.75,
                 rrf_k: float = 60.0, rrf_weights: Mapping | None = None,
                 candidate_pool_size: int = 50,
                 model: str | None = None, model_name: str | None = None,
                 query_prefix: str | None = None, document_prefix: str | None = None,
                 batch_size: int = 32, device: str = "cpu",
                 local_files_only: bool = True, revision: str | None = None,
                 endpoint: str | None = None, base_url: str | None = None,
                 api_key_env: str = "EMBEDDINGS_API_KEY", timeout: float = 30.0,
                 embedding_dimensions: int | None = None,
                 lazy: bool = False, provider=None, group_by: str | None = None):
        dimensions = _positive_integer(dimensions, "dimensions")
        candidate_pool_size = _positive_integer(candidate_pool_size, "candidate_pool_size")
        batch_size = _positive_integer(batch_size, "batch_size")
        if max_features is not None:
            max_features = _positive_integer(max_features, "max_features")
        if embedding_dimensions is not None:
            embedding_dimensions = _positive_integer(embedding_dimensions, "embedding_dimensions")
        if not math.isfinite(bm25_k1) or bm25_k1 <= 0 or not 0 <= bm25_b <= 1:
            raise ValueError("BM25 requer k1 > 0 finito e 0 <= b <= 1.")
        if not math.isfinite(rrf_k) or rrf_k <= 0:
            raise ValueError("rrf_k deve ser positivo e finito.")
        weights = dict({"textual": 1.0, "semantic": 1.0} if rrf_weights is None else rrf_weights)
        if set(weights) != {"textual", "semantic"} or any(
            not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
            for value in weights.values()
        ):
            raise ValueError("rrf_weights exige pesos positivos para textual e semantic.")
        if any(p is not None and not isinstance(p, str) for p in (query_prefix, document_prefix)):
            raise TypeError("Os prefixos de embeddings devem ser strings ou None (sem override).")
        if model and model_name and model != model_name:
            raise ValueError("model e model_name não podem indicar modelos diferentes.")
        model = model or model_name
        self._documents = []
        identifiers = set()
        for document in documents:
            if not isinstance(document, Mapping):
                raise TypeError("Cada documento deve ser um objeto id/text/metadata.")
            identifier, text = document.get("id"), document.get("text")
            metadata = document.get("metadata", {})
            if not isinstance(identifier, str) or not identifier or not isinstance(text, str):
                raise TypeError("id deve ser string não vazia e text deve ser string.")
            if identifier in identifiers:
                raise ValueError(f"ID de documento duplicado: {identifier}")
            if not isinstance(metadata, Mapping):
                raise TypeError("metadata deve ser um objeto.")
            metadata = deepcopy(dict(metadata))
            json.dumps(metadata, ensure_ascii=False, allow_nan=False)
            identifiers.add(identifier)
            self._documents.append({"id": identifier, "text": text, "metadata": metadata})
        canonical = json.dumps(self._documents, ensure_ascii=False, sort_keys=True, allow_nan=False)
        self.corpus_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self.bm25_k1, self.bm25_b = float(bm25_k1), float(bm25_b)
        self.rrf_k, self.rrf_weights = float(rrf_k), weights
        self.candidate_pool_size = candidate_pool_size
        self.group_by = group_by
        self._group_representative = {}
        self._position_group = {}
        for position, doc in enumerate(self._documents):
            group = doc["metadata"].get(group_by) if group_by else doc["id"]
            if not isinstance(group, str) or not group:
                raise ValueError("Every grouped document needs a nonempty string group identifier.")
            self._position_group[position] = group
            self._group_representative.setdefault(group, position)
        self._terms = [Counter(tokenize(document["text"])) for document in self._documents]
        self._lengths = np.array([sum(terms.values()) for terms in self._terms], dtype=np.float64)
        self._avg_length = float(self._lengths.mean()) if len(self._lengths) else 0.0
        self._postings = defaultdict(list)
        for position, terms in enumerate(self._terms):
            for token, frequency in terms.items():
                self._postings[token].append((position, frequency))
        aliases = {
            "lsa": "lsa", "sentence_transformers": "sentence_transformers",
            "sentence_transformer": "sentence_transformers", "sentence-transformers": "sentence_transformers",
            "st": "sentence_transformers", "openai_compatible": "openai_compatible",
            "openai": "openai_compatible", "endpoint": "openai_compatible",
        }
        if backend not in aliases:
            raise ValueError("backend deve ser lsa, sentence_transformers ou openai_compatible.")
        self.backend = aliases[backend]
        def build_semantic():
            if provider is not None:
                return provider.bind(query_prefix=query_prefix, document_prefix=document_prefix)
            if self.backend == "lsa":
                return _LSABackend(dimensions=dimensions, random_state=random_state, max_features=max_features)
            if not isinstance(model, str) or not model.strip():
                raise ValueError("O backend externo exige model explicitamente.")
            common = dict(model=model, query_prefix=query_prefix, document_prefix=document_prefix, batch_size=batch_size)
            if self.backend == "sentence_transformers":
                return _SentenceTransformerBackend(
                    **common, device=device, local_files_only=local_files_only, revision=revision,
                )
            else:
                return _OpenAICompatibleBackend(
                    **{**common, "query_prefix": query_prefix or "", "document_prefix": document_prefix or ""},
                    endpoint=endpoint, base_url=base_url, api_key_env=api_key_env,
                    timeout=timeout, embedding_dimensions=embedding_dimensions,
                )
        self._build_semantic = build_semantic
        self._semantic = None
        self._vectors = None
        self._requested_config = {"backend": self.backend, "model": model, "revision": revision,
                                  "query_prefix": query_prefix, "document_prefix": document_prefix,
                                  "dimensions": dimensions if self.backend == "lsa" else embedding_dimensions}
        if not lazy:
            self._ensure_semantic()

    def _ensure_semantic(self) -> None:
        if self._vectors is not None:
            return
        self._semantic = self._build_semantic()
        self._vectors = self._semantic.fit_documents([document["text"] for document in self._documents])
        self._vector_nonzero = np.linalg.norm(self._vectors, axis=1) > 0

    def _textual_ranking(self, query: str, eligible: set[int], limit: int) -> list[tuple]:
        totals = defaultdict(float)
        details = defaultdict(list)
        count = len(self._documents)
        for token in sorted(set(tokenize(query))):
            postings = self._postings.get(token, ())
            frequency_documents = len(postings)
            if not frequency_documents:
                continue
            idf = math.log1p((count - frequency_documents + 0.5) / (frequency_documents + 0.5))
            for position, frequency in postings:
                if position not in eligible:
                    continue
                denominator = frequency + self.bm25_k1 * (
                    1 - self.bm25_b + self.bm25_b * self._lengths[position] / self._avg_length
                )
                contribution = idf * frequency * (self.bm25_k1 + 1) / denominator
                totals[position] += contribution
                details[position].append({
                    "token": token, "document_tf": frequency, "document_frequency": frequency_documents,
                    "idf": idf, "contribution": float(contribution),
                })
        ordered = sorted(totals, key=lambda i: (-totals[i], self._documents[i]["id"]))[:limit]
        return [(i, float(totals[i]), details[i]) for i in ordered]

    def _semantic_ranking(self, query: str, eligible: set[int], limit: int) -> list[tuple]:
        self._ensure_semantic()
        if self._vectors.shape[1] == 0:
            return []
        vector = self._semantic.encode_query(query)
        if vector.shape[1] != self._vectors.shape[1]:
            raise EmbeddingResponseError("Dimensão da consulta difere da dimensão do índice.")
        if not np.linalg.norm(vector):
            return []
        scores = np.clip(self._vectors @ vector[0], -1.0, 1.0)
        positions = [i for i in eligible if self._vector_nonzero[i]]
        ordered = sorted(positions, key=lambda i: (-float(scores[i]), self._documents[i]["id"]))[:limit]
        return [(i, float(scores[i]), None) for i in ordered]

    def search(self, query: str, mode: str = "hybrid", k: int = 10,
               filters: Mapping | None = None) -> list[dict]:
        if mode not in {"textual", "semantic", "hybrid"}:
            raise ValueError("mode deve ser textual, semantic ou hybrid.")
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 0:
            raise ValueError("k deve ser inteiro não negativo.")
        if not isinstance(query, str):
            raise TypeError("query deve ser string.")
        selected_filters = _validate_filters(filters)
        eligible = {i for i, doc in enumerate(self._documents) if _matches(doc["metadata"], selected_filters)}
        if k == 0 or not eligible or not tokenize(query):
            return []
        limit = max(int(k), self.candidate_pool_size) if mode == "hybrid" else int(k)
        rankings = {}
        source_limit = len(self._documents) if self.group_by else limit
        if mode in {"textual", "hybrid"}:
            rankings["textual"] = self._textual_ranking(query, eligible, source_limit)
        if mode in {"semantic", "hybrid"}:
            rankings["semantic"] = self._semantic_ranking(query, eligible, source_limit)
        if self.group_by:
            for source, ranking in rankings.items():
                unique, seen = [], set()
                for position, score, detail in ranking:
                    group = self._position_group[position]
                    if group not in seen:
                        unique.append((position, score, detail))
                        seen.add(group)
                rankings[source] = unique[:limit]
        entries = {}
        for source, ranking in rankings.items():
            for source_rank, (position, source_score, detail) in enumerate(ranking, 1):
                representative = self._group_representative[self._position_group[position]]
                entry = entries.setdefault(representative, {"score": 0.0, "components": {"score_is_probability": False}})
                component = {"rank": source_rank, "score": source_score,
                             "score_kind": "bm25" if source == "textual" else "cosine_similarity"}
                if self.group_by:
                    component["matched_chunk"] = deepcopy(self._documents[position])
                if source == "textual":
                    component["term_contributions"] = detail
                else:
                    component["backend"] = self.backend
                entry["components"][source] = component
                if mode == "hybrid":
                    contribution = self.rrf_weights[source] / (self.rrf_k + source_rank)
                    entry["score"] += contribution
                    fusion = entry["components"].setdefault("fusion", {
                        "method": "rrf", "constant": self.rrf_k,
                        "weights": dict(self.rrf_weights), "contributions": {},
                        "candidate_limit_per_source": limit,
                    })
                    fusion["contributions"][source] = contribution
                else:
                    entry["score"] = source_score
        positions = sorted(entries, key=lambda i: (-entries[i]["score"], self._documents[i]["id"]))[:int(k)]
        return [dict(
            {**deepcopy(self._documents[position]), "id": self._position_group[position]} if self.group_by else deepcopy(self._documents[position]), score=float(entries[position]["score"]),
            rank=rank, method=mode, components=entries[position]["components"],
        ) for rank, position in enumerate(positions, 1)]

    def describe(self) -> dict:
        info = self._semantic.describe() if self._semantic is not None else {**self._requested_config, "loaded": False}
        info.update({
            "document_count": len(self._documents), "corpus_sha256": self.corpus_sha256,
            "group_by": self.group_by, "group_aggregation": "best chunk per source before top-k and RRF" if self.group_by else None,
            "indexed_text_fields": ["text"], "metadata_is_filter_only": True,
            "score_is_probability": False, "identity_resolver_included": False,
            "search": "exact_dense_cosine_scan (no approximate nearest-neighbor index)",
            "lexical": {"method": "BM25", "k1": self.bm25_k1, "b": self.bm25_b,
                        "query_term_frequency": "binary", "average_document_length": self._avg_length,
                        "normalization": "uppercase, accentless, collapsed whitespace",
                        "token_pattern": _TOKEN_PATTERN.pattern,
                        "internal_code_punctuation_preserved": True},
            "hybrid": {"method": "RRF", "constant": self.rrf_k,
                       "weights": dict(self.rrf_weights), "candidate_pool_size": self.candidate_pool_size},
            "score_meaning": {
                "textual": "BM25 não limitado a [0,1]; maior é melhor.",
                "semantic": "Cosseno em [-1,1]; não é probabilidade de identidade.",
                "hybrid": "Soma de pesos/(constante + rank); não é confiança nem probabilidade.",
            },
        })
        return info

    def dump_vectors(self, path: str | Path) -> dict[str, str]:
        """Salva vetores/IDs em NPZ e proveniência/metadata em JSON.

        ``path`` pode ser um arquivo .npz ou um diretório (sem extensão).
        O export não contém consultas/chaves. Para LSA, reconstrua o
        Retriever com o mesmo corpus/config para transformar novas consultas;
        este export de vetores não é um pickle do modelo ajustado.
        """
        self._ensure_semantic()
        target = Path(path)
        if target.suffix.lower() == ".npz":
            vectors_path = target
        elif not target.suffix or target.is_dir():
            vectors_path = target / "vectors.npz"
        else:
            raise ValueError("dump_vectors espera arquivo .npz ou diretório.")
        vectors_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path = vectors_path.with_suffix(".manifest.json")
        ids = [doc["id"] for doc in self._documents]
        np.savez_compressed(vectors_path, vectors=self._vectors.astype(np.float32), ids=np.asarray(ids, dtype=np.str_))
        manifest = {
            "format_version": 1, "vectors_file": vectors_path.name,
            "vectors_sha256": hashlib.sha256(vectors_path.read_bytes()).hexdigest(),
            "shape": list(self._vectors.shape), "dtype": "float32", "normalization": "L2",
            "ordered_document_ids": ids,
            "documents": [{"id": doc["id"], "metadata": doc["metadata"],
                           "text_sha256": hashlib.sha256(doc["text"].encode("utf-8")).hexdigest()}
                          for doc in self._documents],
            "config": self.describe(), "query_history_exported": False,
            "exported_inputs": "caller_supplied_documents_only",
            "fitted_lsa_transformer_included": False,
            "rebuild_instructions": "Recrie Retriever com o corpus original e a configuração registrada para novas consultas.",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        return {"vectors_path": str(vectors_path.resolve()), "manifest_path": str(manifest_path.resolve())}
