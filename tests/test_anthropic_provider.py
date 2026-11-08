"""SDK/HTTP mocks only. No paid model calls in this suite."""
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import httpx2 as httpx
import anthropic

from cadastro_rag.llm import LLMExecutionError, RequestBudget
from cadastro_rag.llm.anthropic_provider import AnthropicProvider

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}


class AnthropicProviderTests(unittest.TestCase):
    def provider(self, *, stop="end_turn", content=None):
        client = Mock()
        client.messages.create.return_value = NS(model="test-returned", id="msg_test", stop_reason=stop,
            _request_id="req_test", usage=NS(input_tokens=10, output_tokens=3),
            content=content if content is not None else [NS(type="text", text='{"ok": true}')])
        return AnthropicProvider("test-requested", client=client, max_retries=0), client

    def test_native_message_shape_and_separate_metadata(self):
        provider, client = self.provider()
        result = provider.generate("system", {"pedido": "sintetico"}, SCHEMA, RequestBudget())
        self.assertEqual(result.data, {"ok": True})
        self.assertEqual(result.metadata["execution_kind"], "mock")
        self.assertEqual(result.metadata["model_returned"], "test-returned")
        args = client.messages.create.call_args.kwargs
        self.assertEqual(args["system"], "system")
        self.assertEqual(args["output_config"]["format"]["schema"], SCHEMA)
        self.assertNotIn("temperature", args)
        self.assertNotIn("response_format", args)

    def test_refusal_truncation_tool_use_and_unknown_stop_are_failures(self):
        for stop in ("refusal", "max_tokens", "tool_use", "pause_turn", None):
            with self.subTest(stop=stop):
                provider, _ = self.provider(stop=stop)
                with self.assertRaises(LLMExecutionError) as raised:
                    provider.generate("s", {}, SCHEMA, RequestBudget())
                self.assertEqual(raised.exception.metadata["stop_reason"], stop)

    def test_unexpected_block_and_schema_violation_are_failures(self):
        for content in ([NS(type="tool_use")], [NS(type="text", text='{"ok":"yes"}')],
                        [NS(type="text", text='{"ok":true,"write":true}')], []):
            provider, _ = self.provider(content=content)
            with self.assertRaises(LLMExecutionError):
                provider.generate("s", {}, SCHEMA, RequestBudget())

    def test_budget_limits_network_calls(self):
        provider, client = self.provider()
        budget = RequestBudget(max_calls=1)
        provider.generate("s", {}, SCHEMA, budget)
        with self.assertRaises(LLMExecutionError):
            provider.generate("s", {}, SCHEMA, budget)
        self.assertEqual(client.messages.create.call_count, 1)

    def test_real_sdk_retry_policy_with_http_transport_mock(self):
        for status, expected_calls in [(400, 1), (401, 1), (429, 2), (500, 2), (503, 2)]:
            calls = []
            def handle(request):
                calls.append(request)
                return httpx.Response(status, headers={"retry-after": "0", "request-id": "safe-id"},
                    json={"type": "error", "error": {"type": "api_error", "message": "secret-never-log"}})
            client = anthropic.Anthropic(api_key="mock-secret", max_retries=1, timeout=1,
                http_client=httpx.Client(transport=httpx.MockTransport(handle)))
            provider = AnthropicProvider("test-model", client=client, max_retries=1)
            with self.subTest(status=status), self.assertRaises(LLMExecutionError) as raised:
                provider.generate("s", {}, SCHEMA, RequestBudget())
            self.assertEqual(len(calls), expected_calls)
            self.assertNotIn("secret", json.dumps(raised.exception.metadata))
            client.close()

    def test_timeout_is_not_a_business_decision(self):
        def handle(request):
            raise httpx.ReadTimeout("secret-never-log", request=request)
        client = anthropic.Anthropic(api_key="mock", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handle)))
        provider = AnthropicProvider("test", client=client, max_retries=0)
        with self.assertRaises(LLMExecutionError) as raised:
            provider.generate("s", {}, SCHEMA, RequestBudget())
        self.assertEqual(raised.exception.metadata["error"], "PROVIDER_EXECUTION_FAILED")
        client.close()
