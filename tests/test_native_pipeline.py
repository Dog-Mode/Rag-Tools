"""End-to-end safety using native response mocks, never a real Claude model."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

from jsonschema import Draft202012Validator

from cadastro_rag.llm import LLMExecutionError
from cadastro_rag.llm.anthropic_provider import AnthropicProvider
from cadastro_rag.llm.interpretation import SCHEMA
from cadastro_rag.pdm import load_catalog
from cadastro_rag.pipeline import Pipeline

PROJECT = Path(__file__).resolve().parents[1]


class NativePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.material = next(json.loads(line) for line in (PROJECT/'data/materials.jsonl').read_text(encoding="utf-8").splitlines()
                            if json.loads(line)["codigo_material"] == "SYN-PDM032-01")

    def source(self, quote, text):
        start = text.index(quote)
        return {"fonte": "texto", "caminho_formulario": None, "trecho": quote,
                "inicio": start, "fim": start + len(quote), "associacao": "ROTULO_EXPLICITO", "motivo_associacao": "rotulo"}

    def response(self, text):
        facts = [{"id_item": "one", "campo": k, "valor_original": v, "status": "PRESENTE",
                  "evidencias": [self.source(k + ": " + v, text)], "regra_derivacao_id": None}
                 for k, v in self.material["atributos"].items()]
        return {"schema_version": "1.0", "estado": "CONFIRMADA", "id_pdm": "PDM032",
                "candidatos": [{"id_pdm": "PDM032", "motivo": "rotulo", "evidencias": [self.source("RETENTOR", text)]}],
                "itens_detectados": [{"id_item": "one", "descricao_original": "RETENTOR", "evidencias": [self.source("RETENTOR", text)]}],
                "fatos": facts, "perguntas": [], "conflitos": [], "motivo": "um retentor"}

    def pipeline(self, response=None, error=None):
        client = Mock()
        if error:
            client.messages.create.side_effect = error
        else:
            client.messages.create.return_value = NS(model="mock-native-returned", id="msg", stop_reason="end_turn",
                usage=NS(input_tokens=1, output_tokens=1), content=[NS(type="text", text=json.dumps(response))])
        provider = AnthropicProvider("mock-native", client=client)
        return Pipeline(self.catalog, [self.material], mode="textual", extractor="anthropic", llm=provider), client

    def test_native_valid_offsets_reuse_correct_material(self):
        text = self.material["descricao_padronizada"]
        data = self.response(text)
        original = json.loads((PROJECT/'handoff_claude_code/schemas/interpretation.schema.json').read_text(encoding="utf-8"))
        Draft202012Validator(original).validate(data)
        Draft202012Validator(SCHEMA).validate(data)
        pipeline, _ = self.pipeline(data)
        result = pipeline.process({"id_pedido": "native-mock", "texto": text})
        self.assertEqual(result["acao"], "REUTILIZAR")
        self.assertEqual(result["codigo_material"], self.material["codigo_material"])
        self.assertEqual(result["llm_execution"]["execution_kind"], "mock")

    def test_native_swapped_fields_or_invented_offsets_block_decision(self):
        text = self.material["descricao_padronizada"]
        for mutation in ("swapped", "offsets", "rule", "uncertain"):
            data = self.response(text)
            fact = next(f for f in data["fatos"] if f["campo"] == "DIAMETRO EIXO")
            if mutation == "swapped":
                fact["valor_original"] = "45MM"
            elif mutation == "offsets":
                fact["evidencias"][0]["inicio"] += 1
            elif mutation == "rule":
                fact["regra_derivacao_id"] = "invented-by-model"
            else:
                fact["evidencias"][0]["associacao"] = "INCERTA"
            pipeline, _ = self.pipeline(data)
            result = pipeline.process({"id_pedido": "bad-native", "texto": text})
            self.assertEqual(result["acao"], "REVISAR_CONFLITO")

    def test_native_failure_never_proposes_new_material(self):
        pipeline, _ = self.pipeline(error=TimeoutError("secret-do-not-serialize"))
        result = pipeline.process({"id_pedido": "failed-native", "texto": self.material["descricao_padronizada"]})
        self.assertEqual(result["acao"], "ERRO_EXECUCAO")
        self.assertNotIn("secret", json.dumps(result))

    def test_ambiguous_multiple_items_do_not_call_native_provider(self):
        pipeline, client = self.pipeline(error=AssertionError("must not call"))
        result = pipeline.process({"id_pedido": "multiple-native", "texto": "Dois materiais: RETENTOR e PARAFUSO SEXTAVADO"})
        self.assertEqual(result["acao"], "REVISAR_CLASSIFICACAO")
        client.messages.create.assert_not_called()
