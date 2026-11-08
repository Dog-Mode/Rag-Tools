import unittest

from scripts.analyze_compatible_candidates import compatible_codes


class CompatibleCandidateTests(unittest.TestCase):
    def test_missing_resistance_does_not_pick_hidden_original_or_join_variants(self):
        cls={"id_pdm":"PDM001","atributos":[{"nome":n,"obrigatorio":True,"quando_se_aplica":"sempre","formato":"texto","valores_permitidos":[]} for n in ("BITOLA","CLASSE RESISTENCIA")]}
        records=[{"codigo_material":"A","id_pdm":"PDM001","atributos":{"BITOLA":"M12","CLASSE RESISTENCIA":"8.8"}},
                 {"codigo_material":"C","id_pdm":"PDM001","atributos":{"BITOLA":"M12","CLASSE RESISTENCIA":"10.9"}},
                 {"codigo_material":"D","id_pdm":"PDM001","atributos":{"BITOLA":"M16","CLASSE RESISTENCIA":"8.8"}}]
        self.assertEqual(compatible_codes(cls,{"BITOLA":"M12"},records),["A","C"])
        self.assertEqual(compatible_codes(cls,{"BITOLA":"M12","CLASSE RESISTENCIA":"8.8"},records),["A"])
