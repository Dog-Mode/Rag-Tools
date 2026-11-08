"""Offline regression tests; no external models are exercised."""
import unittest

from cadastro_rag.evidence import verify_source
from cadastro_rag.extraction import extract_llm, extract_rules, identify_class
from cadastro_rag.pdm import get_class, load_catalog


class InterpretationGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.ret = get_class(cls.catalog, "PDM032")

    def test_same_class_explicit_multiple_items_stays_ambiguous(self):
        classification = identify_class(self.catalog, {"texto": "Preciso de dois materiais: RETENTOR BA e RETENTOR BASL"})
        self.assertEqual(classification["state"], "ambiguous")
        self.assertTrue(classification["multiple_items"])

    def test_mixed_known_and_outside_items_are_not_silently_discarded(self):
        for text in ("Preciso de RETENTOR e uma CADEIRA.", "CADEIRA e um RETENTOR", "CADEIRA e NOTEBOOK"):
            with self.subTest(text=text):
                classification=identify_class(self.catalog,{"texto":text})
                self.assertEqual(classification["state"],"ambiguous")
                self.assertIsNone(classification["id_pdm"])
                self.assertTrue(classification["multiple_items"])

    def test_parser_failure_does_not_prove_outside_pdm(self):
        classification = identify_class(self.catalog, {"texto": "peca industrial escrita de modo desconhecido"})
        self.assertEqual(classification["state"], "insufficient")

    def test_local_negated_attribute_is_not_a_confirmed_automatic_fact(self):
        result = extract_rules(self.ret, {"texto": "RETENTOR; nao DIAMETRO EIXO: 25MM; TIPO: BA"})
        self.assertTrue(any(i["tipo"] == "LINGUAGEM_CONFLITANTE" for i in result["issues"]))

    def test_contextual_homonyms(self):
        for text, expected in [("Te envio um RETENTOR", "PDM032"), ("LUVA ROSCADA NPT", "PDM050"),
                               ("TE ROSCADO NPT", "PDM050"), ("rol", None)]:
            with self.subTest(text=text):
                self.assertEqual(identify_class(self.catalog, {"texto": text})["id_pdm"], expected)

    def test_local_offsets_preserve_original_unicode_and_spaces(self):
        request = {"texto": "Retentor; DIÂMETRO EIXO:  25mm; TIPO: BA"}
        result = extract_rules(self.ret, request)
        for evidence in result["evidencias"]:
            self.assertEqual(request[evidence["origem"]][evidence["inicio"]:evidence["fim"]], evidence["trecho"])
            self.assertIn("valor_original", evidence)
        dimension = next(e for e in result["evidencias"] if e["campo"] == "DIAMETRO EIXO")
        self.assertEqual(dimension["valor_original"], "25mm")

    def test_negation_cannot_be_removed_by_quoting_only_positive_fragment(self):
        class Model:
            model = "mock"
            def call(self, system, payload):
                return {"valores": [{"campo": "TIPO", "valor": "BA", "origem": "texto", "trecho": "TIPO: BA"}]}
        result = extract_llm(self.ret, {"texto": "RETENTOR; não TIPO: BA; corrigindo TIPO: BASL"}, Model())
        self.assertTrue(result["issues"])

    def test_native_evidence_rejects_offsets_and_unknown_paths(self):
        request = {"texto": "eixo 25MM", "atributos": {"LARGURA": "7MM"}}
        ev = {"fonte": "texto", "inicio": 0, "fim": 4, "trecho": "25MM", "associacao": "CONTEXTO"}
        self.assertFalse(verify_source(request, ev, "25MM"))
        ev = {"fonte": "formulario", "caminho_formulario": "atributos.LARGURA", "associacao": "ESTRUTURADO"}
        self.assertTrue(verify_source(request, ev, "7MM"))
        self.assertFalse(verify_source(request, ev, "25MM"))

    def test_attribute_citation_does_not_need_to_repeat_multiname_class(self):
        cls = get_class(self.catalog, "PDM100")
        class Model:
            model = "offline-mock"
            def call(self, system, payload):
                return {"substantivo":"FILTRO","qualificador":"AR","valores":[
                    {"campo":"FABRICANTE","valor":"DONALDSON","origem":"texto","trecho":"FABRICANTE: DONALDSON"}]}
        result = extract_llm(cls, {"texto":"FILTRO AR; FABRICANTE: DONALDSON"}, Model())
        self.assertEqual(result["atributos"]["FABRICANTE"], "DONALDSON")
        self.assertFalse(any(i.get("campo")=="FABRICANTE" for i in result["issues"]))
