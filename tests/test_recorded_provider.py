"""A recorded real generation is reusable only with an identical full context."""
import hashlib
import json
import unittest

from cadastro_rag.llm import RequestBudget,LLMExecutionError
from cadastro_rag.llm.recorded_provider import RecordedProvider


class RecordedProviderTests(unittest.TestCase):
    def test_replay_is_explicit_free_and_rejects_changed_candidates(self):
        system,payload,schema="s",{"classes":["A"]},{"type":"object"}
        digest=hashlib.sha256(json.dumps({"system":system,"payload":payload,"schema":schema},sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        provider=RecordedProvider({"ok":True},{"execution_kind":"real_api","prompt_sha256":digest,"model_returned":"test","usage":{"input_tokens":10}})
        result=provider.generate(system,payload,schema,RequestBudget())
        self.assertEqual(result.metadata["execution_kind"],"recorded_api_replay")
        self.assertEqual(result.metadata["usage"],{})
        with self.assertRaises(LLMExecutionError):
            provider.generate(system,{"classes":["B"]},schema,RequestBudget())

    def test_mock_cannot_be_relabelled_as_real_recorded_response(self):
        with self.assertRaises(ValueError):
            RecordedProvider({}, {"execution_kind":"mock"})
