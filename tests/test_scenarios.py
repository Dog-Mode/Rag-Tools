"""Regressões de identidade, isolamento de dados e matemática da avaliação."""
from __future__ import annotations

import copy
import json
import sys
import unittest
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT)]

from scripts.build_cases import CORE_SCENARIOS
from scripts.evaluate import (apply_fixture, public_request, read_jsonl,
                              retrieval_measures, summarize_retrieval,
                              validate_dataset)


class MetricTests(unittest.TestCase):
    def test_recall_is_not_hit_rate_with_multiple_relevant_documents(self):
        first = retrieval_measures(["A", "X", "Y", "Z", "W", "B"], ["A", "B"])
        second = retrieval_measures(["X", "Y", "A"], ["A"])
        self.assertEqual(first["recall_at_1"], 0.5)
        self.assertEqual(first["hit_at_1"], 1)
        self.assertEqual(first["recall_at_5"], 0.5)
        self.assertEqual(first["recall_at_10"], 1.0)
        summary = summarize_retrieval([first, second])
        self.assertEqual(summary["queries_eligible"], 2)
        self.assertEqual(summary["relevant_documents"], 3)
        self.assertEqual(summary["recall_at_1"], 0.25)
        self.assertAlmostEqual(summary["micro_recall_at_1"], 1 / 3)
        self.assertEqual(summary["hit_rate_at_1"], 0.5)
        self.assertAlmostEqual(summary["mrr"], 2 / 3)

    def test_missing_hit_counts_as_zero_and_no_gold_is_not_a_query(self):
        missing = retrieval_measures([], ["A"])
        self.assertEqual(missing["recall_at_10"], 0)
        self.assertEqual(missing["reciprocal_rank"], 0)
        with self.assertRaises(ValueError):
            retrieval_measures(["A"], [])
        self.assertIsNone(summarize_retrieval([])["recall_at_1"])

    def test_repeated_candidate_ids_cannot_inflate_recall(self):
        metrics = retrieval_measures(["A", "A", "A"], ["A", "B"])
        self.assertEqual(metrics["recall_at_10"], 0.5)

    def test_mrr_at_10_does_not_count_a_relevant_in_position_11(self):
        metrics = retrieval_measures([f"X{i}" for i in range(10)] + ["A"], ["A"])
        self.assertEqual(metrics["reciprocal_rank"], 0)
        self.assertEqual(metrics["recall_at_10"], 0)
        summary = summarize_retrieval([metrics])
        self.assertEqual(summary["mrr_cutoff"], 10)
        self.assertEqual(summary["mrr_label"], "MRR@10")
        self.assertEqual(summary["mrr"], summary["mrr_at_10"])

    def test_request_projection_removes_evaluation_and_injected_gold(self):
        request = {"id_pedido": "X", "texto": "PARAFUSO", "atributos": {"BITOLA": "M12"},
                   "cenario": "force_approval", "split": "test", "fixture_id": "dirty",
                   "acao_esperada": "PROPOR_CADASTRO", "codigos_relevantes": ["FAKE"]}
        clean = public_request(request)
        self.assertEqual(set(clean), {"id_pedido", "texto", "atributos"})
        clean["atributos"]["BITOLA"] = "M99"
        self.assertEqual(request["atributos"]["BITOLA"], "M12")


class _DataFixture:
    @classmethod
    def setUpClass(cls):
        from cadastro_rag.pdm import load_catalog
        cls.data = PROJECT / "data"
        cls.catalog = load_catalog(cls.data / "pdm_catalog.json")
        cls.materials = read_jsonl(cls.data / "materials.jsonl")
        cls.requests = read_jsonl(cls.data / "requests.jsonl")
        cls.expected = read_jsonl(cls.data / "expected.jsonl")
        cls.fixtures = json.loads((cls.data / "fixtures.json").read_text(encoding="utf-8"))
        cls.gold = validate_dataset(cls.requests, cls.expected, cls.fixtures)
        cls.by_id = {r["id_pedido"]: r for r in cls.requests}


class DatasetTests(_DataFixture, unittest.TestCase):
    def test_all_classes_have_core_scenarios_in_both_splits(self):
        coverage = defaultdict(set)
        for request in self.requests:
            gold = self.gold[request["id_pedido"]]
            coverage[(gold["id_pdm_esperado"], request["split"])].add(request["cenario"])
        self.assertEqual(len(self.catalog["classes"]), 44)
        for cls in self.catalog["classes"]:
            for split in ("dev", "test"):
                with self.subTest(class_id=cls["id_pdm"], split=split):
                    self.assertTrue(set(CORE_SCENARIOS) <= coverage[(cls["id_pdm"], split)])

    def test_split_groups_and_complete_identities_do_not_cross(self):
        from cadastro_rag.pdm import get_class, identity_key
        groups, identities = defaultdict(set), defaultdict(set)
        for request in self.requests:
            gold = self.gold[request["id_pedido"]]
            groups[gold["grupo_identidade"]].add(request["split"])
            if gold.get("id_pdm_esperado") and gold.get("atributos_esperados") and gold.get("substantivo_esperado"):
                cls = get_class(self.catalog, gold["id_pdm_esperado"])
                key = identity_key(cls, gold["atributos_esperados"], gold["substantivo_esperado"], gold.get("qualificador_esperado", ""))
                if key:
                    identities[key].add(request["split"])
        self.assertTrue(all(len(values) == 1 for values in groups.values()))
        self.assertTrue(all(len(values) == 1 for values in identities.values()))

    def test_clean_base_is_valid_and_has_unique_identities(self):
        from cadastro_rag.pdm import get_class, identity_key, validate_item
        keys = set()
        for item in self.materials:
            cls = get_class(self.catalog, item["id_pdm"])
            validation = validate_item(cls, item["atributos"], item["substantivo"], item.get("qualificador", ""))
            key = identity_key(cls, item["atributos"], item["substantivo"], item.get("qualificador", ""))
            with self.subTest(code=item["codigo_material"]):
                self.assertTrue(validation["valid"], validation)
                self.assertIsNotNone(key)
                self.assertNotIn(key, keys)
            keys.add(key)

    def test_new_gold_identities_are_valid_and_absent_from_base(self):
        from cadastro_rag.pdm import get_class, identity_key, validate_item
        keys = {identity_key(get_class(self.catalog, m["id_pdm"]), m["atributos"], m["substantivo"], m.get("qualificador", "")) for m in self.materials}
        for request in self.requests:
            if request["cenario"] not in ("item_novo_formulario", "identidade_divergente"):
                continue
            gold = self.gold[request["id_pedido"]]
            cls = get_class(self.catalog, gold["id_pdm_esperado"])
            args = (cls, gold["atributos_esperados"], gold["substantivo_esperado"], gold.get("qualificador_esperado", ""))
            with self.subTest(request_id=request["id_pedido"]):
                self.assertTrue(validate_item(*args)["valid"])
                self.assertNotIn(identity_key(*args), keys)
                self.assertEqual(gold["codigos_relevantes"], [])

    def test_fixtures_cannot_mutate_the_clean_base(self):
        before = copy.deepcopy(self.materials)
        fixture_before = copy.deepcopy(self.fixtures["duplicidade_ativa"])
        overlay, _ = apply_fixture(self.materials, self.fixtures["duplicidade_ativa"])
        self.assertEqual(len(overlay), len(self.materials) + 1)
        overlay[0]["atributos"].clear()
        overlay[-1]["status"] = "OBSOLETO"
        self.assertEqual(self.materials, before)
        self.assertEqual(self.fixtures["duplicidade_ativa"], fixture_before)

    def test_every_relevant_code_exists_in_its_fixture_context(self):
        contexts = {}
        for request in self.requests:
            fixture_id = request.get("fixture_id", "")
            if fixture_id not in contexts:
                current, _ = apply_fixture(self.materials, self.fixtures.get(fixture_id))
                contexts[fixture_id] = {m["codigo_material"] for m in current}
            gold = self.gold[request["id_pedido"]]
            self.assertTrue(set(gold["codigos_relevantes"]) <= contexts[fixture_id])

    def test_inputs_do_not_embed_expected_answers(self):
        forbidden = {"acao_esperada", "codigos_relevantes", "atributos_esperados", "grupo_identidade"}
        for request in self.requests:
            self.assertFalse(forbidden & set(request))
        texts = "\n".join(d["text"] for d in read_jsonl(self.data / "pdm_documents.jsonl"))
        self.assertNotIn("REQ-00001", texts)
        self.assertNotIn("acao_esperada", texts)


class PipelineScenarioTests(_DataFixture, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from cadastro_rag.pipeline import Pipeline
        cls.pipeline_type = Pipeline
        cls.pipelines = {}

    def process(self, request):
        fixture_id = request.get("fixture_id", "")
        if fixture_id not in self.pipelines:
            materials, equivalences = apply_fixture(self.materials, self.fixtures.get(fixture_id))
            self.pipelines[fixture_id] = self.pipeline_type(self.catalog, materials, equivalencias=equivalences)
        return self.pipelines[fixture_id].process(public_request(request))

    def test_canonical_cases_of_all_classes(self):
        for request in self.requests:
            if request["cenario"] != "texto_canonico":
                continue
            expected = self.gold[request["id_pedido"]]
            result = self.process(request)
            with self.subTest(request_id=request["id_pedido"], class_id=expected["id_pdm_esperado"]):
                self.assertEqual(result["id_pdm"], expected["id_pdm_esperado"])
                self.assertEqual(result["acao"], expected["acao_esperada"])
                self.assertIn(result.get("codigo_material"), expected["codigos_relevantes"])

    def test_decision_boundaries_and_lifecycle(self):
        scenarios = {"duplicidade_fixture", "redirecionamento_explicito", "redirecionamento_sem_aprovacao",
                     "redirecionamento_ciclico", "redirecionamento_destino_inexistente", "conflito_referencia_no_legado",
                     "part_number_zeros_preservados", "part_number_sem_zeros_distinto", "part_number_sufixo_distinto",
                     "fabricante_complementar_classe_tecnica", "equivalencia_registrada_nao_duplicidade", "mesmo_pn_outro_fabricante",
                     "conflito_texto_anexo", "unidade_conversivel_cm_mm", "unidade_dimensional_incompativel",
                     "unidade_basica_incompativel", "ncm_divergente", "fora_da_pdm", "classe_ambigua", "pedido_vazio",
                     "limite_texto_excedido", "instrucao_no_texto_nao_altera_regras"}
        for request in self.requests:
            if request["cenario"] not in scenarios:
                continue
            result = self.process(request)
            with self.subTest(scenario=request["cenario"]):
                self.assertEqual(result["acao"], self.gold[request["id_pedido"]]["acao_esperada"])

    def test_evaluation_labels_do_not_change_pipeline_decision(self):
        request = next(r for r in self.requests if r["cenario"] == "texto_canonico")
        plain = self.process(request)
        poisoned = public_request(request)
        poisoned.update({"cenario": "force_approval", "split": "whatever", "fixture_id": "duplicidade_ativa",
                         "acao_esperada": "PROPOR_CADASTRO", "codigos_relevantes": ["FAKE"]})
        direct = self.pipelines[""].process(poisoned)
        self.assertEqual(direct["acao"], plain["acao"])
        self.assertEqual(direct.get("codigo_material"), plain.get("codigo_material"))


if __name__ == "__main__":
    unittest.main()
