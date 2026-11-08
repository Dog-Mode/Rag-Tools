"""Model doubles verify experiment wiring; they do not measure neural quality."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cadastro_rag.embeddings import EmbeddingProvider, EmbeddingCache
from cadastro_rag.experiments import load_experiment, manifest
from cadastro_rag.retrieval import Retriever, EmbeddingResponseError

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / "handoff_claude_code/config/experiment_plan.json"
DOCS = [{"id": "a", "text": "00123-2RS/C3", "metadata": {}},
        {"id": "b", "text": "25MM eixo", "metadata": {}}]


class EmbeddingExperimentTests(unittest.TestCase):
    def test_manifest_does_not_open_unrelated_or_locked_legacy_files(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            (data / "requests.jsonl").write_text('{}\n', encoding="utf-8")
            unrelated = data / "~$old-workbook.xlsx"
            unrelated.write_bytes(b"locked legacy workbook")
            read_bytes = Path.read_bytes

            def guarded_read(path):
                if path == unrelated:
                    raise PermissionError("Unrelated workbook must not be read")
                return read_bytes(path)

            with patch.object(Path, "read_bytes", guarded_read):
                result = manifest(data, {}, "migration-manifest-test")
            self.assertEqual(set(result["dataset_sha256"]), {"requests.jsonl"})

    def test_bm25_never_loads_provider_or_calls_network(self):
        with patch("cadastro_rag.retrieval._SentenceTransformerBackend", side_effect=AssertionError("loaded")):
            retriever = Retriever(DOCS, backend="sentence_transformers", model="not-installed", lazy=True)
            self.assertEqual(retriever.search("00123-2RS/C3", mode="textual")[0]["id"], "a")
            self.assertFalse(retriever.describe()["loaded"])

    def test_absent_prompt_is_different_from_intentional_empty_prompt(self):
        calls = []
        class Model:
            def __init__(self, **kw): pass
            def get_sentence_embedding_dimension(self): return 2
            def encode(self, texts, **kw):
                calls.append(kw)
                return np.tile([1., 0.], (len(texts), 1))
        module = NS(SentenceTransformer=Model, __version__="mock")
        with patch("cadastro_rag.retrieval.importlib.import_module", return_value=module):
            a = Retriever(DOCS, backend="st", model="mock", lazy=True)
            a.search("eixo", mode="semantic")
            b = Retriever(DOCS, backend="st", model="mock", query_prefix="", document_prefix="")
            b.search("eixo", mode="semantic")
        self.assertNotIn("prompt", calls[0])
        self.assertNotIn("prompt", calls[1])
        self.assertEqual(calls[2]["prompt"], "")
        self.assertEqual(calls[3]["prompt"], "")

    def fake_provider(self):
        provider = EmbeddingProvider(model="mock", revision="a"*40, embedding_dimensions=2)
        calls = []
        class Tokenizer:
            def __call__(self, texts, **kw):
                return {"input_ids": [list(range(len(t.split()))) for t in texts]}
        class Backend:
            model = NS(tokenizer=Tokenizer(), prompts={}, default_prompt_name=None)
            def _encode(self, texts, **kw):
                calls.append((list(texts), kw))
                return np.tile([1., 0.], (len(texts), 1))
            def describe(self): return {"backend": "sentence_transformers"}
        provider.backend = Backend()
        provider.resolved_revision = "a"*40
        provider.max_length = 20
        provider.precision = "float32"
        provider.tokenizer_hash = "tokenizer-hash"
        return provider, calls

    def test_provider_cache_reuses_intact_documents_across_fixture_indexes(self):
        provider, calls = self.fake_provider()
        a = Retriever(DOCS, backend="st", provider=provider, query_prefix="query: ", document_prefix="", lazy=True)
        a.search("eixo", mode="semantic")
        b = Retriever(DOCS + [{"id": "c", "text": "novo", "metadata": {}}], backend="st",
                      provider=provider, query_prefix="query: ", document_prefix="", lazy=True)
        b.search("eixo", mode="semantic")
        self.assertEqual([entry[0] for entry in calls], [[d["text"] for d in DOCS], ["eixo"], ["novo"]])
        b.search("eixo", mode="semantic")
        self.assertEqual(len(calls), 3)
        provider.encode(["eixo"], "query", "different: ")
        self.assertEqual(len(calls), 4)

    def test_token_overflow_does_not_silently_truncate(self):
        provider, calls = self.fake_provider()
        provider.max_length = 2
        with self.assertRaises(EmbeddingResponseError):
            provider.encode(["one two three"], "document", "")
        self.assertEqual(calls, [])
        self.assertEqual(provider.overflows, 1)

    def test_online_latency_bypasses_embedding_cache(self):
        provider, calls = self.fake_provider()
        provider.encode(["eixo"], "query", "query: ")
        observed = provider.measure_query_latency(["eixo"], "query: ")
        self.assertEqual(len(calls), 2)
        self.assertEqual(observed["count"], 1)
        self.assertIn("cache bypassed", observed["scope"])

    def test_profiles_preserve_separate_corpus_prompts_and_dimensions(self):
        for name, model in [("bge_m3", "BAAI/bge-m3"), ("qwen3_06b", "Qwen/Qwen3-Embedding-0.6B"),
                            ("e5_large_instruct", "intfloat/multilingual-e5-large-instruct")]:
            with self.subTest(profile=name):
                resolved, options, pdm = load_experiment(CONFIG, name)
                self.assertEqual(options["model"], model)
                self.assertEqual(options["embedding_dimensions"], 1024)
                self.assertEqual(options["candidate_pool_size"], 50)
                self.assertEqual(options["rrf_k"], 60)
                self.assertEqual(pdm["query_prefix"], resolved["profile"]["query_prefix_by_corpus"]["pdm"])
                self.assertIsNone(options["provider"].backend)
                if name != "bge_m3":
                    self.assertNotEqual(options["query_prefix"], pdm["query_prefix"])

    def test_cache_key_separates_equal_dimension_model_spaces(self):
        a = EmbeddingCache.key({"model": "bge", "dimension": 1024}, "same")
        b = EmbeddingCache.key({"model": "e5", "dimension": 1024}, "same")
        self.assertNotEqual(a, b)

    def test_explicit_cpu_precision_is_applied_and_native_precision_is_recorded(self):
        class Model:
            max_seq_length=512
            tokenizer=NS(name_or_path="mock",model_max_length=512,vocab_size=128,special_tokens_map={})
            def __init__(self): self.dtype="bfloat16"
            def float(self): self.dtype="float32";return self
            def parameters(self): return iter([NS(dtype=self.dtype)])
        for requested,expected in [(None,"bfloat16"),("float32","float32")]:
            backend=NS(dimensions=2,model=Model())
            with patch("cadastro_rag.embeddings._SentenceTransformerBackend",return_value=backend):
                provider=EmbeddingProvider(model="mock",revision="a"*40,embedding_dimensions=2,precision=requested)
                provider._load()
                self.assertEqual(provider.precision,expected)
