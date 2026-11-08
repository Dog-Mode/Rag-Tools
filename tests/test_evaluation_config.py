"""Evaluator wiring and failure-oriented metrics, with real local BM25 only."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from scripts.evaluate import evaluate, summarize_decisions

PROJECT = Path(__file__).resolve().parents[1]


class EvaluationConfigurationTests(unittest.TestCase):
    def test_every_index_and_pipeline_receives_per_corpus_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "data"
            data.mkdir()
            for name in ("pdm_catalog.json", "pdm_documents.jsonl", "materials.jsonl", "fixtures.json"):
                shutil.copyfile(PROJECT/"data"/name, data/name)
            for name in ("requests.jsonl", "expected.jsonl"):
                (data/name).write_text((PROJECT/"data"/name).read_text(encoding="utf-8").splitlines()[0]+"\n",encoding="utf-8")
            report = evaluate(data, root/"output", semantic_backend="sentence_transformers",
                retrieval_modes=("textual",), pipeline_modes=("textual",),
                retriever_options={"model": "unavailable-model", "revision": "a"*40, "lazy": True,
                                   "query_prefix": "materials: ", "document_prefix": "", "device": "cpu"},
                pdm_options={"query_prefix": "pdm: "})
            self.assertEqual(report["proveniencia_backend"]["pdm"]["query_prefix"], "pdm: ")
            self.assertEqual(report["proveniencia_backend"]["materiais_base"]["query_prefix"], "materials: ")
            result=json.loads((root/"output/decisions.jsonl").read_text(encoding="utf-8"))["resultado"]
            self.assertEqual(result["acao"], "REUTILIZAR")
            self.assertEqual(result["backend"]["model"], "unavailable-model")
            self.assertFalse(result["backend"]["loaded"])
            with self.assertRaises(FileExistsError):
                evaluate(data, root/"output", retrieval_modes=("textual",), pipeline_modes=())

    def test_no_emissions_yield_null_not_perfect_safety_rates(self):
        result = summarize_decisions([])
        self.assertIsNone(result["wrong_reuse"]["rate"])
        self.assertIsNone(result["wrong_new_proposal"]["rate"])
        self.assertIsNone(result["attribute_precision"]["value"])
