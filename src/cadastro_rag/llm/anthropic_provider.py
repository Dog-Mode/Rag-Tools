"""Native Messages API. SDK alone owns bounded retries; no business fallback."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import math
import os
from threading import BoundedSemaphore
import time

from jsonschema import Draft202012Validator, ValidationError

from . import Generation, LLMExecutionError, RequestBudget

logger = logging.getLogger(__name__)


class AnthropicProvider:
    def __init__(self, model: str | None = None, *, client=None,
                 timeout: float | None = None, max_retries: int | None = None,
                 max_output_tokens: int | None = None, concurrency: int | None = None,
                 max_calls: int | None = None, prompt_version: str = "interpretation-v2.1"):
        self.model = model or os.getenv("CLAUDE_MODEL", "")
        self.timeout = float(timeout if timeout is not None else os.getenv("LLM_TIMEOUT_SECONDS", "60"))
        self.max_retries = int(max_retries if max_retries is not None else os.getenv("LLM_MAX_RETRIES", "2"))
        self.max_output_tokens = int(max_output_tokens if max_output_tokens is not None else os.getenv("CLAUDE_MAX_OUTPUT_TOKENS", "2048"))
        concurrency = int(concurrency if concurrency is not None else os.getenv("LLM_CONCURRENCY", "1"))
        self.max_calls = int(max_calls if max_calls is not None else os.getenv("LLM_MAX_CALLS_PER_REQUEST", "3"))
        self.prompt_version = prompt_version
        if not self.model:
            raise ValueError("Configure CLAUDE_MODEL ou --claude-model; nenhum modelo e escolhido implicitamente.")
        if not math.isfinite(self.timeout) or self.timeout <= 0 or not 0 <= self.max_retries <= 5 or self.max_output_tokens < 1 or concurrency < 1 or self.max_calls < 1:
            raise ValueError("Orcamentos Claude invalidos.")
        self._slots = BoundedSemaphore(concurrency)
        self.execution_kind = "mock" if client is not None else "real_api"
        if client is None:
            if not os.getenv("ANTHROPIC_API_KEY"):
                raise ValueError("Configure ANTHROPIC_API_KEY no processo; .env nao e carregado automaticamente.")
            import anthropic
            client = anthropic.Anthropic(timeout=self.timeout, max_retries=self.max_retries)
        self.client = client

    def generate(self, system: str, payload: dict, schema: dict,
                 budget: RequestBudget) -> Generation:
        budget.consume()
        Draft202012Validator.check_schema(schema)
        started = time.perf_counter()
        canonical = json.dumps({"system": system, "payload": payload, "schema": schema}, sort_keys=True, ensure_ascii=False)
        meta = {"provider": "anthropic_native", "execution_kind": self.execution_kind,
                "model_requested": self.model, "model_returned": None,
                "prompt_version": self.prompt_version, "prompt_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
                "schema_sha256": hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest(),
                "timeout_seconds": self.timeout, "sdk_max_retries": self.max_retries,
                "max_output_tokens": self.max_output_tokens, "request_id": None,
                "stop_reason": None, "usage": {}, "error": None}
        try:
            meta["sdk_version"] = importlib.metadata.version("anthropic")
        except importlib.metadata.PackageNotFoundError:
            logger.debug("Anthropic package metadata unavailable for injected client")
            meta["sdk_version"] = "not_installed_mock"
        try:
            with self._slots:
                response = self.client.messages.create(
                    model=self.model, max_tokens=self.max_output_tokens,
                    system=system,
                    messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                    output_config={"format": {"type": "json_schema", "schema": schema}},
                )
            meta.update(model_returned=response.model, stop_reason=response.stop_reason,
                        request_id=getattr(response, "_request_id", None),
                        message_id=response.id)
            usage = response.usage.model_dump() if hasattr(response.usage, "model_dump") else vars(response.usage)
            meta["usage"] = {k: v for k, v in usage.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            if response.stop_reason != "end_turn":
                raise LLMExecutionError("NON_FINAL_RESPONSE", meta)
            texts = []
            for block in response.content:
                if block.type == "text":
                    texts.append(block.text)
                elif block.type not in ("thinking", "redacted_thinking"):
                    raise LLMExecutionError("UNEXPECTED_CONTENT_BLOCK", meta)
            if len(texts) != 1:
                raise LLMExecutionError("EXPECTED_SINGLE_JSON_BLOCK", meta)
            data = json.loads(texts[0])
            Draft202012Validator(schema).validate(data)
        except LLMExecutionError as exc:
            logger.warning("Claude output rejected: %s", str(exc))
            meta.update(exc.metadata)
            meta["latency_ms"] = (time.perf_counter() - started) * 1000
            raise LLMExecutionError(meta["error"], meta) from None
        except Exception as exc:
            # Exception bodies/headers can contain credentials or echoed prompts.
            status = getattr(exc, "status_code", None)
            code = "INVALID_STRUCTURED_OUTPUT" if isinstance(exc, (ValidationError, json.JSONDecodeError)) else "PROVIDER_EXECUTION_FAILED"
            logger.warning("Claude failed: type=%s status=%s", type(exc).__name__, status)
            meta.update(error=code, http_status=status if isinstance(status, int) else None,
                        request_id=getattr(exc, "request_id", None),
                        latency_ms=(time.perf_counter() - started) * 1000)
            raise LLMExecutionError(code, meta) from None
        meta["latency_ms"] = (time.perf_counter() - started) * 1000
        return Generation(data, meta)
