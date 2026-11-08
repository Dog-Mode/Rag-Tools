"""Testes de recuperação: fórmulas, isolamento do corpus e contratos externos.

Adaptadores opcionais usam respostas simuladas: os testes não baixam modelos,
não fazem chamadas de rede e não precisam de credenciais reais.
"""

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadastro_rag.retrieval import (
    BackendUnavailableError, EmbeddingResponseError, Retriever, tokenize,
)


DOCUMENTS = [
    {"id": "A", "text": "RETENTOR NBR 60MM 80MM 15MM",
     "metadata": {"id_pdm": "PDM032", "status": "ATIVO", "centros": ["1100", "1200"]}},
    {"id": "B", "text": "RETENTOR FKM 60MM 80MM 15MM",
     "metadata": {"id_pdm": "PDM032", "status": "BLOQUEADO", "centros": ["1100"]}},
    {"id": "C", "text": "ROLAMENTO RIGIDO ESFERAS 6205-2RS/C3",
     "metadata": {"id_pdm": "PDM020", "status": "ATIVO", "centros": ["1200"]}},
    {"id": "D", "text": "FILTRO OLEO FABRICANTE MODELO-1",
     "metadata": {"id_pdm": "PDM100", "status": "OBSOLETO", "centros": ["9000"]}},
]


class RetrievalTests(unittest.TestCase):
    def test_rrf_equals_independent_sum_of_reciprocal_ranks(self):
        weights = {"textual": 2.0, "semantic": 0.5}
        retriever = Retriever(DOCUMENTS, dimensions=3, rrf_k=7, rrf_weights=weights)
        query = "RETENTOR NBR 80MM"
        separate = {mode: retriever.search(query, mode=mode, k=10)
                    for mode in ("textual", "semantic")}
        expected = {}
        for mode, hits in separate.items():
            for hit in hits:
                expected[hit["id"]] = expected.get(hit["id"], 0.0) + weights[mode] / (7 + hit["rank"])
        fused = retriever.search(query, mode="hybrid", k=10)
        self.assertEqual([hit["id"] for hit in fused], sorted(expected, key=lambda key: (-expected[key], key)))
        for hit in fused:
            self.assertAlmostEqual(hit["score"], expected[hit["id"]], places=13)
            self.assertAlmostEqual(hit["score"], sum(hit["components"]["fusion"]["contributions"].values()))
            for mode in ("textual", "semantic"):
                other = next((row for row in separate[mode] if row["id"] == hit["id"]), None)
                if other:
                    self.assertEqual(hit["components"][mode]["rank"], other["rank"])

    def test_filters_apply_before_ranking_and_support_list_metadata(self):
        retriever = Retriever(DOCUMENTS)
        for mode in ("textual", "semantic", "hybrid"):
            hits = retriever.search("RETENTOR", mode=mode, filters={
                "centros": "1100", "status": {"$in": ["ATIVO"]}, "id_pdm": "PDM032",
            })
            self.assertEqual([hit["id"] for hit in hits], ["A"])
            self.assertEqual(hits[0]["rank"], 1)
            for source in ("textual", "semantic"):
                if source in hits[0]["components"]:
                    self.assertEqual(hits[0]["components"][source]["rank"], 1)
        self.assertEqual(retriever.search("RETENTOR", filters={"unknown": None}), [])
        self.assertTrue(retriever.search("RETENTOR", filters={"unknown": {"$exists": False}}))
        with self.assertRaises(ValueError):
            retriever.search("RETENTOR", filters={"status": {"$gt": "A"}})

    def test_empty_inputs_and_degenerate_corpora(self):
        for documents in ([], [{"id": "empty", "text": " ; ", "metadata": {}}]):
            retriever = Retriever(documents, dimensions=128)
            for mode in ("textual", "semantic", "hybrid"):
                self.assertEqual(retriever.search("retentor", mode=mode), [])
        single = Retriever([{"id": "one", "text": "RETENTOR", "metadata": {}}])
        self.assertEqual(single.describe()["representation"], "single_feature_tfidf")
        self.assertEqual(single.search("RETENTOR", mode="semantic")[0]["id"], "one")
        for query in ("", "   ", ";;;", "VOCABULARIO_INEXISTENTE"):
            self.assertEqual(single.search(query), [])
        self.assertEqual(single.search("RETENTOR", k=0), [])
        one_many_terms = Retriever([DOCUMENTS[0]], dimensions=512)
        self.assertTrue(math.isfinite(one_many_terms.search("NBR", mode="semantic")[0]["score"]))
        self.assertLessEqual(one_many_terms.describe()["dimensions"], 1)

    def test_queries_never_refit_vectorizer_or_projection(self):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        original_tfidf = TfidfVectorizer.fit_transform
        original_svd = TruncatedSVD.fit_transform
        observed_texts, svd_fits = [], []

        def spy_tfidf(instance, raw_documents, y=None):
            documents = list(raw_documents)
            observed_texts.append(documents)
            return original_tfidf(instance, documents, y)

        def spy_svd(instance, X, y=None):
            svd_fits.append(X.shape)
            return original_svd(instance, X, y)

        with patch.object(TfidfVectorizer, "fit_transform", spy_tfidf), patch.object(TruncatedSVD, "fit_transform", spy_svd):
            retriever = Retriever(DOCUMENTS, dimensions=3)
            original_vectors = retriever._vectors.copy()
            original_vocabulary = dict(retriever._semantic.vectorizer.vocabulary_)
            original_hash = retriever.describe()["corpus_sha256"]
            for mode in ("textual", "semantic", "hybrid"):
                retriever.search("RETENTOR HOLDOUT_NUNCA_NO_CORPUS", mode=mode)
            self.assertEqual(observed_texts, [[doc["text"] for doc in DOCUMENTS]])
            self.assertEqual(len(svd_fits), 1)
            self.assertEqual(retriever._semantic.vectorizer.vocabulary_, original_vocabulary)
            np.testing.assert_array_equal(retriever._vectors, original_vectors)
            self.assertEqual(retriever.describe()["corpus_sha256"], original_hash)

    def test_metadata_is_not_a_text_training_or_search_field(self):
        docs = [{"id": "A", "text": "RETENTOR NBR", "metadata": {"note": "SEGREDO_EXCLUSIVO"}}]
        retriever = Retriever(docs)
        for mode in ("textual", "semantic", "hybrid"):
            self.assertEqual(retriever.search("SEGREDO_EXCLUSIVO", mode=mode), [])

    def test_bm25_score_is_not_a_probability(self):
        docs = [{"id": "target", "text": "ALVO ALVO ALVO", "metadata": {}}]
        docs.extend({"id": str(i), "text": f"DISTINTO{i}", "metadata": {}} for i in range(9))
        retriever = Retriever(docs)
        hit = retriever.search("ALVO", mode="textual")[0]
        expected_idf = math.log(1 + (10 - 1 + 0.5) / (1 + 0.5))
        expected_score = expected_idf * (3 * 2.5) / (3 + 1.5 * (0.25 + 0.75 * 3 / 1.2))
        self.assertAlmostEqual(hit["score"], expected_score)
        self.assertGreater(hit["score"], 1)
        self.assertFalse(hit["components"]["score_is_probability"])
        self.assertFalse(retriever.describe()["score_is_probability"])
        self.assertNotIn("confidence", hit)

    def test_tokenization_preserves_part_numbers_and_dimensions(self):
        self.assertEqual(tokenize("Vedação 6205-2RS/C3; M12X1,5; 1.1/4POL; 16,25MM"),
                         ["VEDACAO", "6205-2RS/C3", "M12X1,5", "1.1/4POL", "16,25MM"])
        self.assertNotEqual(tokenize("711.8073-81"), tokenize("7118073-81"))

    def test_invalid_modes_ids_and_configuration_fail_explicitly(self):
        with self.assertRaises(ValueError):
            Retriever([DOCUMENTS[0], DOCUMENTS[0]])
        with self.assertRaises(ValueError):
            Retriever(DOCUMENTS, backend="pretend-neural")
        retriever = Retriever(DOCUMENTS)
        with self.assertRaises(ValueError):
            retriever.search("RETENTOR", mode="approximate")
        with self.assertRaises(ValueError):
            retriever.search("RETENTOR", k=-1)

    def test_dump_keeps_ids_metadata_config_and_vector_alignment(self):
        retriever = Retriever(DOCUMENTS, dimensions=3)
        with tempfile.TemporaryDirectory() as directory:
            exported = retriever.dump_vectors(Path(directory) / "material_vectors.npz")
            with np.load(exported["vectors_path"], allow_pickle=False) as arrays:
                self.assertEqual(arrays["ids"].tolist(), [doc["id"] for doc in DOCUMENTS])
                self.assertEqual(arrays["vectors"].shape, (4, 3))
                np.testing.assert_allclose(np.linalg.norm(arrays["vectors"], axis=1), 1, atol=1e-6)
                np.testing.assert_allclose(arrays["vectors"], retriever._vectors, atol=1e-6)
            manifest = json.loads(Path(exported["manifest_path"]).read_text())
            self.assertEqual(manifest["ordered_document_ids"], [doc["id"] for doc in DOCUMENTS])
            self.assertEqual(manifest["documents"][0]["metadata"], DOCUMENTS[0]["metadata"])
            self.assertEqual(manifest["config"]["fit_scope"], "corpus_documents_only")
            self.assertFalse(manifest["config"]["pretrained_neural_model"])
            self.assertFalse(manifest["fitted_lsa_transformer_included"])

    def test_unavailable_optional_providers_never_fall_back(self):
        with patch("cadastro_rag.retrieval.importlib.import_module", side_effect=ImportError("not installed")):
            with self.assertRaises(BackendUnavailableError):
                Retriever(DOCUMENTS, backend="sentence_transformers", model="local-test-model")
        with patch.dict(os.environ, {}, clear=True), patch("cadastro_rag.retrieval.urllib_request.urlopen") as network:
            with self.assertRaises(BackendUnavailableError):
                Retriever(DOCUMENTS, backend="openai_compatible", model="model",
                          base_url="https://example.invalid/v1", api_key_env="TEST_EMBEDDING_KEY")
            network.assert_not_called()

    def test_sentence_transformer_adapter_prefixes_and_task_methods(self):
        calls = []

        class FakeModel:
            def __init__(self, **kwargs):
                calls.append(("load", kwargs))

            def get_sentence_embedding_dimension(self):
                return 2

            def encode_document(self, texts, **kwargs):
                calls.append(("document", list(texts), kwargs))
                return np.tile([1.0, 0.0], (len(texts), 1))

            def encode_query(self, texts, **kwargs):
                calls.append(("query", list(texts), kwargs))
                return np.tile([1.0, 0.0], (len(texts), 1))

        fake_module = SimpleNamespace(SentenceTransformer=FakeModel, __version__="test")
        with patch("cadastro_rag.retrieval.importlib.import_module", return_value=fake_module):
            retriever = Retriever(DOCUMENTS, backend="sentence_transformers", model="local-test-model",
                                  query_prefix="query: ", document_prefix="passage: ")
            retriever.search("RETENTOR", mode="semantic")
        self.assertTrue(calls[0][1]["local_files_only"])
        self.assertFalse(calls[0][1]["trust_remote_code"])
        self.assertEqual(calls[1][1], [doc["text"] for doc in DOCUMENTS])
        self.assertEqual(calls[1][2]["prompt"], "passage: ")
        self.assertEqual(calls[2][2]["prompt"], "query: ")
        self.assertEqual(retriever.describe()["backend"], "sentence_transformers")

    def test_endpoint_adapter_reorders_indices_and_never_exports_key(self):
        observed = []

        @contextmanager
        def fake_urlopen(request, timeout):
            payload = json.loads(request.data)
            observed.append(payload)
            vectors = [[1.0, 0.0] if "ALPHA" in text else [0.0, 1.0] for text in payload["input"]]
            body = {"model": "test-model-v1", "data": [
                {"index": index, "embedding": vector} for index, vector in reversed(list(enumerate(vectors)))
            ]}
            yield SimpleNamespace(read=lambda: json.dumps(body).encode("utf-8"))

        docs = [{"id": value, "text": value, "metadata": {}} for value in ("ALPHA", "BETA")]
        with patch.dict(os.environ, {"TEST_EMBEDDING_KEY": "never-export-this-secret"}), \
                patch("cadastro_rag.retrieval.urllib_request.urlopen", fake_urlopen):
            retriever = Retriever(docs, backend="openai_compatible", model="test-model",
                                  base_url="https://example.invalid/v1", api_key_env="TEST_EMBEDDING_KEY",
                                  query_prefix="query: ", document_prefix="passage: ")
            result = retriever.search("ALPHA", mode="semantic")
            self.assertEqual(result[0]["id"], "ALPHA")
            self.assertEqual(observed[0]["input"], ["passage: ALPHA", "passage: BETA"])
            self.assertEqual(observed[1]["input"], ["query: ALPHA"])
            with tempfile.TemporaryDirectory() as directory:
                exported = retriever.dump_vectors(directory)
                saved = Path(exported["manifest_path"]).read_text()
                self.assertNotIn("never-export-this-secret", saved)
                self.assertNotIn("never-export-this-secret", json.dumps(retriever.describe()))

    def test_endpoint_rejects_duplicate_response_indices(self):
        @contextmanager
        def fake_urlopen(request, timeout):
            body = {"data": [{"index": 0, "embedding": [1, 0]}, {"index": 0, "embedding": [0, 1]}]}
            yield SimpleNamespace(read=lambda: json.dumps(body).encode())

        with patch.dict(os.environ, {"TEST_EMBEDDING_KEY": "test"}), \
                patch("cadastro_rag.retrieval.urllib_request.urlopen", fake_urlopen):
            with self.assertRaises(EmbeddingResponseError):
                Retriever(DOCUMENTS[:2], backend="endpoint", model="test-model",
                          endpoint="https://example.invalid/v1/embeddings", api_key_env="TEST_EMBEDDING_KEY")


if __name__ == "__main__":
    unittest.main()
