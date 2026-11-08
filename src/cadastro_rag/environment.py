"""Explicit dotenv loading, restricted to documented application settings."""
from __future__ import annotations

import os
from pathlib import Path


ENV_KEYS = frozenset({
    "ANTHROPIC_API_KEY", "CLAUDE_MODEL", "CLAUDE_MAX_OUTPUT_TOKENS",
    "LLM_TIMEOUT_SECONDS", "LLM_MAX_RETRIES", "LLM_MAX_CALLS_PER_REQUEST",
    "LLM_CONCURRENCY", "RAG_LLM_BASE_URL", "RAG_LLM_MODEL", "RAG_LLM_API_KEY",
    "EMBEDDINGS_API_KEY",
})


def load_environment(path: Path | None) -> dict:
    """Read a selected file without shell execution, interpolation or secret output."""
    if path is None:
        return {"source": "process", "loaded_keys": []}
    from dotenv import dotenv_values
    path = path.resolve(strict=True)
    values = dotenv_values(path, interpolate=False)
    loaded = []
    for key in ENV_KEYS:
        value = values.get(key)
        if value and not os.environ.get(key):
            os.environ[key] = value
            loaded.append(key)
    return {"source": str(path), "loaded_keys": sorted(loaded)}
