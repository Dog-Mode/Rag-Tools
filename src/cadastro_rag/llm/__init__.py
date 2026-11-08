"""Provider-independent structured generation contracts."""
from dataclasses import dataclass
from typing import Protocol


@dataclass
class RequestBudget:
    max_calls: int = 3
    calls: int = 0

    def consume(self) -> None:
        if self.calls >= self.max_calls:
            raise LLMExecutionError("CALL_BUDGET_EXHAUSTED", {"calls": self.calls})
        self.calls += 1


@dataclass(frozen=True)
class Generation:
    data: dict
    metadata: dict


class LLMExecutionError(RuntimeError):
    def __init__(self, code: str, metadata: dict):
        self.metadata = {**metadata, "error": code}
        super().__init__(code)


class StructuredProvider(Protocol):
    def generate(self, system: str, payload: dict, schema: dict,
                 budget: RequestBudget) -> Generation: ...
