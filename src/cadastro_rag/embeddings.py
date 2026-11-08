"""Shared neural provider and configuration-addressed in-memory vector cache."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from .retrieval import BackendUnavailableError, EmbeddingResponseError, _SentenceTransformerBackend


class EmbeddingCache:
    def __init__(self):
        self.vectors: dict[str, np.ndarray] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(config: dict, text: str) -> str:
        data = {**config, "text_sha256": hashlib.sha256(text.encode()).hexdigest()}
        return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class EmbeddingProvider:
    """One model load per experiment, independent of corpus and fixture indexes."""
    def __init__(self, *, model: str, revision: str | None = None, device: str = "cpu",
                 batch_size: int = 16, local_files_only: bool = True,
                 embedding_dimensions: int = 1024, max_length: int | None = None,
                 cache: EmbeddingCache | None = None, precision: str | None = None):
        if precision not in (None, "float32"):
            raise ValueError("Only native precision or explicit float32 is supported by this experiment.")
        self.options = dict(model=model, revision=revision, device=device,
                            batch_size=batch_size, local_files_only=local_files_only)
        self.expected_dimensions = embedding_dimensions
        self.requested_max_length = max_length
        self.requested_precision = precision
        self.cache = cache if cache is not None else EmbeddingCache()
        self.backend = None
        self.loads = 0
        self.cold_load_seconds = None
        self.length_observations = {"query": [], "document": []}
        self.overflows = 0

    def _load(self):
        if self.backend is not None:
            return
        started = time.perf_counter()
        model, revision = self.options["model"], self.options["revision"]
        if Path(model).is_dir():
            # Hash every local model file, including weights, to identify its space.
            files = {str(p.relative_to(model)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(Path(model).rglob("*")) if p.is_file()}
            revision = "local-sha256:" + hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        elif not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
            from huggingface_hub import HfApi, try_to_load_from_cache
            if self.options["local_files_only"]:
                cached = try_to_load_from_cache(model, "config.json", revision=revision or "main")
                if not isinstance(cached, str):
                    raise BackendUnavailableError("Immutable model revision unavailable in local cache; no fallback.")
                revision = Path(cached).parent.name
            else:
                revision = HfApi().model_info(model, revision=revision).sha
        options = {**self.options, "revision": None if Path(model).is_dir() else revision}
        options["device"] = None if options["device"] == "auto" else options["device"]
        self.backend = _SentenceTransformerBackend(**options, query_prefix=None, document_prefix=None)
        if self.requested_precision == "float32":
            self.backend.model.float()
        if self.backend.dimensions != self.expected_dimensions:
            raise EmbeddingResponseError("Model dimension differs from experiment; implicit dimension truncation disabled.")
        self.resolved_revision = revision
        st = self.backend.model
        if self.requested_max_length is not None:
            if self.requested_max_length > st.max_seq_length:
                raise ValueError("max_length cannot exceed model configuration.")
            st.max_seq_length = self.requested_max_length
        self.max_length = st.max_seq_length
        tokenizer = st.tokenizer
        tokenizer_config = {"class": type(tokenizer).__name__, "name": tokenizer.name_or_path,
                            "model_max_length": tokenizer.model_max_length, "vocab_size": tokenizer.vocab_size,
                            "special_tokens_map": tokenizer.special_tokens_map}
        self.tokenizer_hash = hashlib.sha256(json.dumps(tokenizer_config, sort_keys=True, default=str).encode()).hexdigest()
        self.precision = str(next(st.parameters()).dtype)
        self.loads += 1
        self.cold_load_seconds = time.perf_counter() - started

    def _effective_prompt(self, role: str, override: str | None) -> str:
        if override is not None:
            return override
        model = self.backend.model
        candidates = ("query",) if role == "query" else ("document", "passage", "corpus")
        prompts = getattr(model, "prompts", {})
        for name in candidates:
            if name in prompts:
                return prompts[name]
        return prompts.get(getattr(model, "default_prompt_name", None), "")

    def encode(self, texts: list[str], role: str, prompt: str | None) -> np.ndarray:
        self._load()
        effective = self._effective_prompt(role, prompt)
        config = {"model": self.options["model"], "resolved_revision": self.resolved_revision,
                  "role": role, "effective_prompt": effective, "tokenizer_config": self.tokenizer_hash,
                  "length_policy": {"max_length": self.max_length, "overflow": "fail"},
                  "dimension": self.expected_dimensions, "precision": self.precision, "normalization": "L2"}
        keys = [self.cache.key(config, text) for text in texts]
        missing = {}
        for key, text in zip(keys, texts):
            if key in self.cache.vectors:
                self.cache.hits += 1
            else:
                missing.setdefault(key, text)
        if missing:
            raw = list(missing.values())
            lengths = [len(ids) for ids in self.backend.model.tokenizer(
                [effective + text for text in raw], truncation=False, padding=False)["input_ids"]]
            self.length_observations[role].extend(lengths)
            if any(length > self.max_length for length in lengths):
                self.overflows += sum(length > self.max_length for length in lengths)
                raise EmbeddingResponseError(
                    f"Token overflow: max observed={max(lengths)}, configured={self.max_length}; no text truncated.")
            vectors = self.backend._encode(raw, query=role == "query", prompt_override=effective)
            for key, vector in zip(missing, vectors):
                self.cache.vectors[key] = vector.copy()
                self.cache.misses += 1
        return np.vstack([self.cache.vectors[k] for k in keys]) if keys else np.empty((0, self.expected_dimensions))

    def bind(self, *, query_prefix=None, document_prefix=None):
        return _BoundProvider(self, query_prefix, document_prefix)

    def measure_query_latency(self, texts: list[str], prompt: str | None) -> dict:
        """Warm model inference for one previously encoded query at a time, bypassing cache."""
        self._load()
        effective = self._effective_prompt("query", prompt)
        samples = []
        for text in texts:
            expected = self.encode([text], "query", prompt)
            started = time.perf_counter()
            vector = self.backend._encode([text], query=True, prompt_override=effective)
            duration = (time.perf_counter() - started) * 1000
            if not np.allclose(vector, expected, atol=1e-5, rtol=1e-5):
                raise EmbeddingResponseError("Uncached query vector differs from cached inference.")
            samples.append({"text_sha256": hashlib.sha256(text.encode()).hexdigest(), "latency_ms": duration})
        values = [s["latency_ms"] for s in samples]
        return {"scope": "warm model, single-query actual inference; embedding cache bypassed, no ranking",
                "effective_prompt": effective, "samples": samples, "count": len(values),
                "p50_ms": float(np.percentile(values,50)) if values else None,
                "p95_ms": float(np.percentile(values,95)) if values else None}

    def describe(self):
        info = self.backend.describe() if self.backend else {"backend": "sentence_transformers", **self.options}
        info.update({"loaded": self.backend is not None, "load_count": self.loads,
                     "precision_requested": self.requested_precision,
                     "cold_load_seconds": self.cold_load_seconds, "resolved_revision": getattr(self, "resolved_revision", None),
                     "precision_actual": getattr(self, "precision", None),
                     "tokenizer_config_sha256": getattr(self, "tokenizer_hash", None),
                     "length_policy": {"max_length": getattr(self, "max_length", self.requested_max_length), "overflow": "fail"},
                     "token_lengths": {k: {"count": len(v), "max": max(v) if v else None} for k, v in self.length_observations.items()},
                     "overflows": self.overflows,
                     "cache": {"hits": self.cache.hits, "misses": self.cache.misses, "entries": len(self.cache.vectors)}})
        return info


class _BoundProvider:
    def __init__(self, provider, query_prefix, document_prefix):
        self.provider = provider
        self.query_prefix, self.document_prefix = query_prefix, document_prefix

    def fit_documents(self, texts):
        return self.provider.encode(texts, "document", self.document_prefix)

    def encode_query(self, text):
        return self.provider.encode([text], "query", self.query_prefix)

    def describe(self):
        info = self.provider.describe()
        info.update(query_prefix=self.query_prefix, document_prefix=self.document_prefix)
        if self.provider.backend:
            info.update(effective_query_prompt=self.provider._effective_prompt("query", self.query_prefix),
                        effective_document_prompt=self.provider._effective_prompt("document", self.document_prefix))
        return info
