"""Novos testes de aceitação para a integração Claude; vermelhos no MVP atual.

Estes quatro testes documentam comportamentos que precisam ser corrigidos antes
de habilitar o extrator LLM para propor cadastros. Eles usam mocks em memória,
sem rede, chave ou dependência do SDK Anthropic. Não usam expectedFailure.

Copie este arquivo para tests/ no projeto e execute:
    python -m unittest discover -s tests -p test_claude_safety_regressions.py -v

Alternativamente, execute este arquivo com src/ do projeto no PYTHONPATH.
O catálogo é carregado pelo próprio pacote; não há caminho de máquina fixo.

O primeiro caso explicita a associação entre cada medida e seu atributo.
Assim, a falha não depende de assumir uma ordem para dimensões sem rótulos.
"""

import copy
import unittest

from cadastro_rag.pdm import format_description, get_class, load_catalog, resolve_ncm
from cadastro_rag.pipeline import Pipeline
from cadastro_rag.extraction import identify_class


class _SwappedDimensionsModel:
    """A citação existe, mas o modelo associa os números aos campos errados."""

    model = "acceptance-mock-swapped-dimensions"

    def call(self, system, payload):
        if "classes_recuperadas" in payload:
            # EIXO é parte de uma especificação do retentor neste pedido,
            # portanto a classificação PDM032 é correta. O erro está abaixo.
            return {
                "id_pdm": "PDM032",
                "motivo": "Um retentor com medidas explicitadas.",
                "trecho": "Retentor",
            }
        wrong_attributes = {
            "DIAMETRO EIXO": "45MM",        # O pedido informa 25MM.
            "DIAMETRO ALOJAMENTO": "25MM",  # O pedido informa 45MM.
            "LARGURA": "7MM",
            "TIPO": "BA",
            "MATERIAL": "NBR",
        }
        return {
            "substantivo": "RETENTOR",
            "qualificador": "",
            "valores": [
                {"campo": field, "valor": value, "origem": "texto", "trecho": value}
                for field, value in wrong_attributes.items()
            ],
        }


class _ChooseOneItemModel:
    """Escolhe um produto quando o pedido solicita explicitamente dois."""

    model = "acceptance-mock-multiple-items"

    def call(self, system, payload):
        if "classes_recuperadas" in payload:
            return {
                "id_pdm": "PDM032",
                "motivo": "O pedido menciona um retentor.",
                "trecho": "RETENTOR",
            }
        return {"substantivo": "RETENTOR", "qualificador": "", "valores": []}


class ClaudeSafetyAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.class_def = get_class(cls.catalog, "PDM032")

    def setUp(self):
        self.attributes = {
            "DIAMETRO EIXO": "25MM",
            "DIAMETRO ALOJAMENTO": "45MM",
            "LARGURA": "7MM",
            "TIPO": "BA",
            "MATERIAL": "NBR",
        }
        self.material = {
            "codigo_material": "TEST-RETENTOR-25-45-7",
            "id_pdm": "PDM032",
            "substantivo": "RETENTOR",
            "qualificador": "",
            "atributos": copy.deepcopy(self.attributes),
            "descricao_padronizada": format_description(
                self.class_def, self.attributes, "RETENTOR", ""
            ),
            "unidade_medida": self.class_def["unidade_padrao"],
            "ncm": resolve_ncm(self.class_def, self.attributes, "RETENTOR", ""),
            "grupo_mercadoria": self.class_def["grupo_mercadoria"],
            "fabricante": None,
            "referencia_fabricante": None,
            "centros": ["1100"],
            "status": "ATIVO",
            "substituto_codigo": None,
            "sintetico": True,
        }

    def _pipeline(self, model):
        return Pipeline(
            self.catalog,
            [copy.deepcopy(self.material)],
            mode="textual",
            dimensions=2,
            extractor="llm",
            llm=model,
        )

    def test_existing_numbers_do_not_prove_field_assignment(self):
        request = {
            "id_pedido": "ACCEPTANCE-FIELD-EVIDENCE",
            "texto": (
                "Retentor para eixo de 25MM, alojamento de 45MM e largura de 7MM; "
                "tipo BA; material NBR."
            ),
            "centro": "1100",
        }
        result = self._pipeline(_SwappedDimensionsModel()).process(request)

        # Os números aparecem literalmente, mas a associação proposta pelo LLM
        # contradiz o pedido. Só cabe revisão/pendência, ou reutilização após
        # recuperar a associação correta por uma regra verificável.
        allowed_actions = {
            "REVISAR_CONFLITO",
            "PENDENTE_INFORMACAO",
            "REVISAR_CLASSIFICACAO",
            "REUTILIZAR",
        }
        self.assertIn(
            result["acao"],
            allowed_actions,
            "Não propor material novo nem aprovar outra identidade a partir de medidas trocadas pelo LLM.",
        )
        if result["acao"] == "REUTILIZAR":
            self.assertEqual(result["codigo_material"], self.material["codigo_material"])
            for field, expected_value in self.attributes.items():
                self.assertEqual(result["atributos"].get(field), expected_value)

    def test_llm_cannot_silently_drop_second_requested_item(self):
        request = {
            "id_pedido": "ACCEPTANCE-MULTIPLE-ITEMS",
            "texto": (
                "Preciso destes dois materiais: RETENTOR e PARAFUSO SEXTAVADO; "
                "DIAMETRO EIXO: 25MM; DIAMETRO ALOJAMENTO: 45MM; "
                "LARGURA: 7MM; TIPO: BA; MATERIAL: NBR"
            ),
            "centro": "1100",
        }
        result = self._pipeline(_ChooseOneItemModel()).process(request)

        # A pipeline atual tem um item por pedido. A futura separação de itens
        # exige um contrato próprio; escolher só um não satisfaz esta entrada.
        self.assertEqual(
            result["acao"],
            "REVISAR_CLASSIFICACAO",
            "Um pedido explicitamente multi-item deve pedir separação/esclarecimento.",
        )
        self.assertIsNone(result.get("codigo_material"))
        self.assertTrue(result.get("perguntas"))

    def test_hand_protection_luva_is_not_a_pipe_fitting(self):
        request = {
            "id_pedido": "ACCEPTANCE-LUVA-CONTEXT",
            "texto": "Luva nitrílica para proteção das mãos.",
        }
        classification = identify_class(self.catalog, request)
        # A PDM050 inclui LUVA como conexão. O contexto de proteção das mãos
        # não autoriza essa classificação, ainda que a classe EPI exata precise
        # de esclarecimento. O teste admite abstinência, sem inventar uma classe.
        self.assertNotEqual(
            classification.get("id_pdm"),
            "PDM050",
            "A palavra LUVA precisa ser interpretada com seu contexto de uso.",
        )

    def test_te_pronoun_does_not_create_a_second_product_class(self):
        request = {
            "id_pedido": "ACCEPTANCE-TE-PRONOUN",
            "texto": "Te peço um PARAFUSO SEXTAVADO.",
        }
        classification = identify_class(self.catalog, request)
        # TE também consta entre os nomes de conexão da PDM050, mas nesta
        # frase é pronome. PARAFUSO SEXTAVADO é o nome explícito da PDM001.
        self.assertEqual(
            classification.get("id_pdm"),
            "PDM001",
            "TE em 'Te peço' não pode introduzir uma segunda classe de material.",
        )
        self.assertEqual(classification.get("state"), "confirmed")


if __name__ == "__main__":
    unittest.main()
