"""Replay real structured responses only when the entire prompt context matches."""
from __future__ import annotations

import copy
import hashlib
import json

from . import Generation, LLMExecutionError


class RecordedProvider:
    def __init__(self, data: dict, metadata: dict):
        if metadata.get("execution_kind") != "real_api" or metadata.get("error"):
            raise ValueError("Only successful, real API generations can be replayed.")
        self.data, self.metadata = copy.deepcopy(data), copy.deepcopy(metadata)
        self.max_calls = 1

    def generate(self, system, payload, schema, budget):
        budget.consume()
        canonical = json.dumps({"system":system,"payload":payload,"schema":schema},sort_keys=True,ensure_ascii=False)
        digest=hashlib.sha256(canonical.encode()).hexdigest()
        if digest != self.metadata["prompt_sha256"]:
            raise LLMExecutionError("REPLAY_CONTEXT_MISMATCH", {"execution_kind":"recorded_api_replay"})
        meta={**self.metadata,"execution_kind":"recorded_api_replay","usage":{},"latency_ms":0,
              "source_execution":self.metadata,"new_paid_calls":0}
        return Generation(copy.deepcopy(self.data),meta)
