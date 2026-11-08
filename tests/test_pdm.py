"""Domain rules that must not be delegated to a similarity threshold."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from cadastro_rag.pdm import (
    applicable, format_description, get_class, identity_key, load_catalog,
    normalize_text, normalize_value, resolve_ncm, validate_item,
)

PROJECT = Path(__file__).resolve().parents[1]


class PDMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog(PROJECT / "data" / "pdm_source.json")
        cls.materials = [json.loads(line) for line in (PROJECT / "data" / "materials.jsonl").read_text(encoding="utf-8").splitlines()]

    def rule(self, pid, attribute):
        c = get_class(self.catalog, pid)
        return next(r for r in c["atributos"] if r["nome"] == attribute)

    def item(self, pid, ordinal=1):
        return copy.deepcopy(next(m for m in self.materials if m["codigo_material"] == f"SYN-{pid}-{ordinal:02d}"))

    def test_catalog_retains_complete_sources(self):
        self.assertEqual(44, len(self.catalog["classes"]))
        self.assertEqual(229, sum(len(c["atributos"]) for c in self.catalog["classes"]))
        self.assertEqual(64, len(self.catalog["source_sha256"]))
        self.assertEqual(92, self.rule("PDM032", "DIAMETRO EIXO")["fonte"]["linha"])
        self.assertIn("VIGENCIA_OFICIAL_NAO_VERIFICADA", self.catalog["ncm_scope"])

    def test_compound_class_names_are_expanded(self):
        self.assertEqual(11, len(get_class(self.catalog,"PDM050")["nomes_permitidos"]))
        self.assertEqual(62, len(get_class(self.catalog,"PDM110")["nomes_permitidos"]))
        self.assertEqual(5, len(get_class(self.catalog,"PDM100")["nomes_permitidos"]))

    def test_metric_units_and_decimal_comma(self):
        rule = self.rule("PDM032", "DIAMETRO EIXO")
        self.assertEqual("25MM", normalize_value(rule, "2,5 cm"))
        self.assertEqual("25MM", normalize_value(rule, "0.025 m"))
        self.assertEqual("25MM", normalize_value(rule, "25.000 mm"))
        self.assertEqual("1M", normalize_value(self.rule("PDM006","COMPRIMENTO"),"1000mm"))
        self.assertEqual("50MM", normalize_value(self.rule("PDM001","COMPRIMENTO"),"5 cm"))

    def test_fractional_inches_keep_meaning(self):
        rule = self.rule("PDM011", "DIAMETRO INTERNO")
        self.assertEqual("1.1/4POL", normalize_value(rule, '1 1/4"'))
        self.assertEqual("1POL", normalize_value(rule, "25,4 mm"))
        self.assertEqual("1/2POL", normalize_value(rule,"0.5 pol"))

    def test_enums_are_conservative(self):
        rule = self.rule("PDM001", "MATERIAL")
        self.assertEqual("ACO INOX 316", normalize_value(rule,"inox 316"))
        self.assertEqual("INOX", normalize_value(rule,"inox"))
        self.assertEqual("FKM (VITON)", normalize_value(self.rule("PDM032","MATERIAL"),"viton"))
        self.assertEqual("ACO CARBONO", normalize_text(" Aço   carbono "))

    def test_pressure_class_is_not_measured_pressure(self):
        self.assertEqual("150#", normalize_value(self.rule("PDM040","CLASSE PRESSAO"),"150#"))
        self.assertEqual("150BAR", normalize_value(self.rule("PDM010","PRESSAO TRABALHO"),"15MPa"))

    def test_part_number_punctuation_and_zeroes_are_preserved(self):
        rule = self.rule("PDM100", "REFERENCIA FABRICANTE")
        self.assertEqual("SYN-001/A", normalize_value(rule, "syn-001/a"))
        self.assertNotEqual(normalize_value(rule,"SYN-001/A"), normalize_value(rule,"SYN001A"))

    def test_missing_and_invalid_are_different(self):
        m = self.item("PDM032")
        c = get_class(self.catalog,m["id_pdm"])
        m["atributos"].pop("MATERIAL")
        result = validate_item(c,m["atributos"],m["substantivo"],m["qualificador"])
        self.assertIn("MATERIAL",result["missing"])
        self.assertFalse(result["invalid"])
        m["atributos"]["MATERIAL"] = "INOX"
        result = validate_item(c,m["atributos"],m["substantivo"],m["qualificador"])
        self.assertFalse(result["missing"])
        self.assertEqual("VALOR_FORA_DA_LISTA",result["invalid"][0]["motivo"])

    def test_unknown_condition_does_not_mean_not_applicable(self):
        c = get_class(self.catalog,"PDM062")
        rule = self.rule("PDM062","CURVA")
        self.assertIsNone(applicable(c,rule,{"POLOS":"3P"},"DISJUNTOR",""))
        result = validate_item(c,{"POLOS":"3P"},"DISJUNTOR","")
        self.assertIn("CURVA",result["conditional_unknown"])
        self.assertNotIn("CURVA",result["not_applicable"])
        self.assertIsNone(identity_key(c,{"POLOS":"3P"},"DISJUNTOR",""))

    def test_flange_condition_works_without_connection(self):
        m = self.item("PDM050",1)
        c = get_class(self.catalog,"PDM050")
        self.assertNotIn("CONEXAO",m["atributos"])
        self.assertIs(True, applicable(c,self.rule("PDM050","CLASSE PRESSAO"),m["atributos"],"FLANGE",""))
        self.assertIs(False, applicable(c,self.rule("PDM050","SCHEDULE"),m["atributos"],"FLANGE",""))

    def test_nonapplicable_values_are_reported(self):
        m = self.item("PDM062",3)
        m["atributos"]["CURVA"] = "C"
        result = validate_item(get_class(self.catalog,"PDM062"),m["atributos"],m["substantivo"],m["qualificador"])
        self.assertIn("CURVA",result["not_applicable"])
        self.assertTrue(any(r["motivo"]=="ATRIBUTO_NAO_APLICAVEL" for r in result["invalid"]))

    def test_optional_fields_do_not_change_identity(self):
        m = self.item("PDM020")
        c = get_class(self.catalog,"PDM020")
        before = identity_key(c,m["atributos"],m["substantivo"],m["qualificador"])
        m["atributos"]["DIAMETRO INTERNO"] = "20MM"
        after = identity_key(c,m["atributos"],m["substantivo"],m["qualificador"])
        self.assertEqual(before,after)

    def test_required_missing_is_never_an_identity(self):
        m = self.item("PDM032")
        m["atributos"].pop("MATERIAL")
        self.assertIsNone(identity_key(get_class(self.catalog,"PDM032"),m["atributos"],m["substantivo"],m["qualificador"]))

    def test_reference_identity_and_registration_completeness_are_separate(self):
        m = self.item("PDM110")
        c = get_class(self.catalog,"PDM110")
        before = identity_key(c,m["atributos"],m["substantivo"],m["qualificador"])
        m["atributos"].pop("MODELO EQUIPAMENTO")
        self.assertEqual(before,identity_key(c,m["atributos"],m["substantivo"],m["qualificador"]))
        self.assertIn("MODELO EQUIPAMENTO",validate_item(c,m["atributos"],m["substantivo"],m["qualificador"])["missing"])

    def test_different_filter_manufacturers_remain_distinct(self):
        m = self.item("PDM100")
        c = get_class(self.catalog,"PDM100")
        before = identity_key(c,m["atributos"],m["substantivo"],m["qualificador"])
        m["atributos"]["FABRICANTE"] = "MANN"
        self.assertNotEqual(before,identity_key(c,m["atributos"],m["substantivo"],m["qualificador"]))

    def test_bearing_suffix_conflict_is_not_silently_repaired(self):
        m = self.item("PDM020",1)
        m["atributos"]["VEDACAO"] = "ABERTO"
        result = validate_item(get_class(self.catalog,"PDM020"),m["atributos"],m["substantivo"],m["qualificador"])
        self.assertTrue(any(r["motivo"]=="CONFLITO_COM_REFERENCIA" for r in result["invalid"]))

    def test_ncm_belt_boundaries_and_absence(self):
        m = self.item("PDM030")
        c = get_class(self.catalog,"PDM030")
        for value,expected in [("600MM","4010.39.00"),("600,1MM","4010.32.00"),("1800MM","4010.32.00"),
                               ("1800,1MM","4010.34.00"),("2400MM","4010.34.00"),("2400,1MM","4010.39.00")]:
            with self.subTest(value=value):
                m["atributos"]["COMPRIMENTO EXTERNO"] = value
                self.assertEqual(expected,resolve_ncm(c,m["atributos"],m["substantivo"],m["qualificador"]))
        m["atributos"].pop("COMPRIMENTO EXTERNO")
        self.assertTrue(validate_item(c,m["atributos"],m["substantivo"],m["qualificador"])["valid"])
        self.assertIsNone(resolve_ncm(c,m["atributos"],m["substantivo"],m["qualificador"]))

    def test_unmapped_ncm_returns_none(self):
        m = self.item("PDM070",3)
        m["atributos"]["MATERIAL"] = "ANTICORTE"
        c = get_class(self.catalog,"PDM070")
        self.assertTrue(validate_item(c,m["atributos"],m["substantivo"],m["qualificador"])["valid"])
        self.assertIsNone(resolve_ncm(c,m["atributos"],m["substantivo"],m["qualificador"]))

    def test_brake_exceptions_precede_equipment_default(self):
        c = get_class(self.catalog,"PDM110")
        attrs = {"APLICACAO":"CAMINHAO FORA DE ESTRADA"}
        self.assertEqual("8708.30.11",resolve_ncm(c,attrs,"PASTILHA FREIO",""))
        self.assertEqual("8708.30.90",resolve_ncm(c,attrs,"DISCO FREIO",""))
        self.assertEqual("8708.99.90",resolve_ncm(c,attrs,"CUBO RODA",""))

    def test_all_materials_are_complete_and_have_unique_identity(self):
        identities = []
        for m in self.materials:
            with self.subTest(code=m["codigo_material"]):
                c = get_class(self.catalog,m["id_pdm"])
                self.assertTrue(validate_item(c,m["atributos"],m["substantivo"],m["qualificador"])["valid"])
                self.assertEqual(m["ncm"],resolve_ncm(c,m["atributos"],m["substantivo"],m["qualificador"]))
                self.assertEqual(m["descricao_padronizada"],format_description(c,m["atributos"],m["substantivo"],m["qualificador"]))
                identities.append(identity_key(c,m["atributos"],m["substantivo"],m["qualificador"]))
        self.assertEqual(264,len(identities))
        self.assertNotIn(None,identities)
        self.assertEqual(264,len(set(identities)))

    def test_all_fourteen_required_conditions_have_both_branches(self):
        count = 0
        for c in self.catalog["classes"]:
            rows = [m for m in self.materials if m["id_pdm"] == c["id_pdm"]]
            for rule in c["atributos"]:
                if rule["obrigatorio"] and rule["quando_se_aplica"] != "sempre":
                    observed = {applicable(c,rule,m["atributos"],m["substantivo"],m["qualificador"]) for m in rows}
                    self.assertEqual({True,False},observed,(c["id_pdm"],rule["nome"]))
                    count += 1
        self.assertEqual(14,count)


if __name__ == "__main__":
    unittest.main()
