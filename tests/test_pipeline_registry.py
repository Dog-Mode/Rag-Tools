"""Acceptance tests for identity decisions and transactional simulated writes."""
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cadastro_rag.pdm import load_catalog
from cadastro_rag.pipeline import Pipeline
from cadastro_rag.registry import Registry


class PipelineRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog(ROOT / "data/pdm_catalog.json")
        cls.materials = [json.loads(x) for x in (ROOT / "data/materials.jsonl").read_text().splitlines() if x.strip()]
        cls.base = next(m for m in cls.materials if m["codigo_material"] == "SYN-PDM032-01")
        cls.pipe = Pipeline(cls.catalog, cls.materials, dimensions=24)

    def request(self, width="7MM", id="UNIT-001"):
        return {"id_pedido": id, "centro": "1100", "texto":
                f"RETENTOR; DIAMETRO EIXO: 25MM; DIAMETRO ALOJAMENTO: 45MM; LARGURA: {width}; TIPO: BA; MATERIAL: NBR"}

    def test_attribute_names_do_not_create_second_product_class(self):
        result = self.pipe.process(self.request())
        self.assertEqual(result["acao"], "REUTILIZAR")
        self.assertEqual(result["codigo_material"], self.base["codigo_material"])

    def test_mandatory_dimension_difference_does_not_reuse_neighbor(self):
        result = self.pipe.process(self.request("13MM"))
        self.assertEqual(result["acao"], "PROPOR_CADASTRO")
        self.assertEqual(result["correspondencias"], [])

    def test_missing_body_thread_is_not_inferred_from_connector(self):
        result = self.pipe.process({"id_pedido": "SENSOR-MISSING", "texto":
            "SENSOR INDUTIVO; DISTANCIA SENSORA: 2MM; MONTAGEM: FACEADO; SAIDA: NPN NA; TENSAO: 10-30VCC; CONEXAO: CONECTOR M12"})
        self.assertEqual(result["acao"], "PENDENTE_INFORMACAO")
        self.assertIn("ROSCA CORPO", result["validacao"]["missing"])

    def test_conflicting_annex_is_not_silently_overwritten(self):
        req = self.request()
        req["anexo"] = "MATERIAL: FKM (VITON)"
        self.assertEqual(self.pipe.process(req)["acao"], "REVISAR_CONFLITO")

    def test_same_technical_material_other_manufacturer_keeps_identity(self):
        req = self.request()
        req["fabricante"] = "FABRICANTE SINTETICO ALTERNATIVO"
        self.assertEqual(self.pipe.process(req)["acao"], "REUTILIZAR")

    def test_transaction_replays_same_request_and_rejects_changed_payload(self):
        req = self.request("13MM", "SIM-REPLAY")
        decision = self.pipe.process(req)
        with tempfile.TemporaryDirectory() as folder:
            registry = Registry(Path(folder) / "test.sqlite", self.catalog)
            registry.seed(self.materials)
            first = registry.commit(req, decision)
            second = registry.commit(req, decision)
            self.assertEqual(first["status"], "CADASTRADO_SIMULACAO")
            self.assertTrue(second["replay_idempotente"])
            self.assertEqual(first["codigo_material"], second["codigo_material"])
            self.assertEqual(len(registry.materials()), len(self.materials) + 1)
            changed = self.request("14MM", "SIM-REPLAY")
            with self.assertRaisesRegex(ValueError, "conteudo diferente"):
                registry.commit(changed, {**decision, "id_pedido": "SIM-REPLAY"})

    def test_two_concurrent_requests_create_one_identity(self):
        request_a = self.request("13MM", "RACE-A")
        request_b = self.request("13MM", "RACE-B")
        decision_a = self.pipe.process(request_a)
        decision_b = self.pipe.process(request_b)
        with tempfile.TemporaryDirectory() as folder:
            registry = Registry(Path(folder) / "test.sqlite", self.catalog)
            registry.seed(self.materials)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(registry.commit, r, d) for r, d in ((request_a, decision_a), (request_b, decision_b))]
                results = [f.result() for f in futures]
            self.assertEqual(sorted(r["status"] for r in results), ["CADASTRADO_SIMULACAO", "JA_EXISTENTE"])
            self.assertEqual(len({r["codigo_material"] for r in results}), 1)
            self.assertEqual(len(registry.materials()), len(self.materials) + 1)

    def test_pending_decision_cannot_be_committed(self):
        req = {"id_pedido": "INCOMPLETE", "texto": "RETENTOR; TIPO: BA"}
        decision = self.pipe.process(req)
        with tempfile.TemporaryDirectory() as folder:
            registry = Registry(Path(folder) / "test.sqlite", self.catalog)
            with self.assertRaisesRegex(ValueError, "Somente PROPOR_CADASTRO"):
                registry.commit(req, decision)
            self.assertEqual(registry.materials(), [])

    def test_rollback_logs_exception_type_without_private_message(self):
        request = self.request("13MM", "LOG-REDACTION")
        decision = self.pipe.process(request)
        with tempfile.TemporaryDirectory() as folder:
            registry = Registry(Path(folder) / "test.sqlite", self.catalog)
            operations = (lambda: registry.seed([self.base]),
                          lambda: registry.commit(request, decision))
            for operation in operations:
                with self.assertLogs("cadastro_rag.registry", level="WARNING") as captured:
                    with patch("cadastro_rag.registry.get_class", side_effect=RuntimeError("PRIVATE_MESSAGE_SENTINEL")):
                        with self.assertRaises(RuntimeError):
                            operation()
                self.assertIn("RuntimeError", " ".join(captured.output))
                self.assertNotIn("PRIVATE_MESSAGE_SENTINEL", " ".join(captured.output))


if __name__ == "__main__":
    unittest.main()
