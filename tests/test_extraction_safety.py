"""Regressões de cadastro que não podem ser decididas apenas pelo ranking.

Corpus mínimo da classe PDM032 do catálogo compilado. Os modelos abaixo são
stubs em memória: estes testes não usam rede, credenciais ou modelos externos.
"""

import copy
import unittest

from cadastro_rag.pdm import format_description, get_class, load_catalog, resolve_ncm
from cadastro_rag.pipeline import Pipeline


class _EmptyValuesModel:
    """Os atributos já vêm do formulário; o LLM só identifica o nome."""

    model = "offline-regression-stub"

    def call(self, system, payload):
        return {"substantivo": "RETENTOR", "qualificador": "", "valores": []}


class _WrongSubstringModel:
    """Cita corretamente BASL, mas tenta devolver o valor diferente BA."""

    model = "offline-regression-stub"

    def __init__(self, attributes):
        self.attributes = copy.deepcopy(attributes)

    def call(self, system, payload):
        values = []
        for field, value in self.attributes.items():
            quoted_value = "BASL" if field == "TIPO" else value
            values.append({
                "campo": field,
                "valor": value,
                "origem": "texto",
                "trecho": field + ": " + quoted_value,
            })
        return {"substantivo": "RETENTOR", "qualificador": "", "valores": values}


class ExtractionSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.class_def = get_class(cls.catalog, "PDM032")

    def setUp(self):
        # Valores permitidos e medidas do exemplo sintético PDM032 compilado.
        self.attributes = {
            "DIAMETRO EIXO": "25MM",
            "DIAMETRO ALOJAMENTO": "45MM",
            "LARGURA": "7MM",
            "TIPO": "BA",
            "MATERIAL": "NBR",
        }
        self.material = self._material("TEST-RETENTOR-BA", self.attributes)

    def _material(self, code, attributes):
        attrs = copy.deepcopy(attributes)
        return {
            "codigo_material": code,
            "id_pdm": "PDM032",
            "substantivo": "RETENTOR",
            "qualificador": "",
            "atributos": attrs,
            "descricao_padronizada": format_description(self.class_def, attrs, "RETENTOR", ""),
            "unidade_medida": self.class_def["unidade_padrao"],
            "ncm": resolve_ncm(self.class_def, attrs, "RETENTOR", ""),
            "grupo_mercadoria": self.class_def["grupo_mercadoria"],
            "fabricante": None,
            "referencia_fabricante": None,
            "centros": ["1100"],
            "status": "ATIVO",
            "substituto_codigo": None,
            "sintetico": True,
        }

    def _pipeline(self, materials=None, **kwargs):
        return Pipeline(
            self.catalog,
            [self.material] if materials is None else materials,
            mode="textual",
            dimensions=2,
            **kwargs,
        )

    def test_structured_name_identifies_class_without_free_text(self):
        # Intencionalmente sem id_pdm, texto ou anexo: o nome foi informado
        # pelos campos estruturados autorizados no contrato da pipeline.
        request = {
            "id_pedido": "REGRESSION-FORM-NAME",
            "substantivo": "RETENTOR",
            "qualificador": "",
            "atributos": copy.deepcopy(self.attributes),
            "centro": "1100",
        }
        result = self._pipeline().process(request)
        self.assertEqual(result["id_pdm"], "PDM032")
        self.assertEqual(result["acao"], "REUTILIZAR")
        self.assertEqual(result["codigo_material"], self.material["codigo_material"])

    def test_llm_preserves_explicit_unit_conflict_from_source_text(self):
        request = {
            "id_pedido": "REGRESSION-UNIT-CONFLICT",
            "id_pdm": "PDM032",
            "substantivo": "RETENTOR",
            "qualificador": "",
            "texto": "RETENTOR; UNIDADE: CX",
            "atributos": copy.deepcopy(self.attributes),
            "centro": "1100",
        }
        rules_result = self._pipeline().process(request)
        llm_result = self._pipeline(extractor="llm", llm=_EmptyValuesModel()).process(request)
        self.assertEqual(rules_result["acao"], "REVISAR_CONFLITO")
        self.assertEqual(llm_result["acao"], "REVISAR_CONFLITO")

    def test_llm_substring_is_not_evidence_for_a_different_controlled_value(self):
        requested_attributes = {**self.attributes, "TIPO": "BASL"}
        request = {
            "id_pedido": "REGRESSION-BA-BASL",
            "id_pdm": "PDM032",
            "texto": format_description(self.class_def, requested_attributes, "RETENTOR", ""),
            "centro": "1100",
        }
        result = self._pipeline(
            extractor="llm", llm=_WrongSubstringModel(self.attributes),
        ).process(request)
        self.assertEqual(result["acao"], "REVISAR_CONFLITO")
        self.assertEqual(result["atributos"]["TIPO"], "BASL")
        self.assertTrue(result["issues"])

    def test_compatible_incomplete_legacy_outside_top_k_blocks_new_registration(self):
        incomplete = copy.deepcopy(self.material)
        incomplete["codigo_material"] = "TEST-LEGACY-INCOMPLETE"
        del incomplete["atributos"]["LARGURA"]
        incomplete["descricao_padronizada"] = "LEGADO SEM DESCRICAO"
        distinct = self._material("TEST-DISTINCT-BASL", {**self.attributes, "TIPO": "BASL"})
        pipeline = self._pipeline([incomplete, distinct], top_k=1)
        request = {
            "id_pedido": "REGRESSION-INCOMPLETE-OUTSIDE-RANKING",
            "texto": self.material["descricao_padronizada"],
            "centro": "1100",
        }

        # Verifica a condição do bug sem impor como a pipeline deve apresentar
        # a checagem adicional: o legado compatível não está no top-1 textual.
        retrieval_only = pipeline.material_retriever.search(
            request["texto"], mode="textual", k=1, filters={"id_pdm": "PDM032"},
        )
        self.assertEqual([hit["id"] for hit in retrieval_only], [distinct["codigo_material"]])
        result = pipeline.process(request)
        self.assertEqual(result["acao"], "REVISAR_CONFLITO")


if __name__ == "__main__":
    unittest.main()
