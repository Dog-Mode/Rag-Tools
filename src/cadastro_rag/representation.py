"""Versioned retrieval documents, independent of model, query and gold labels."""
from __future__ import annotations

import copy
import hashlib


def pdm_representation(documents: list[dict], name: str = "full_document_v1") -> list[dict]:
    if name == "full_document_v1":
        return documents
    if name != "pdm_chunks_chars_v1":
        raise ValueError("Unknown PDM representation.")
    result = []
    for document in documents:
        text = document["text"]
        # Fixed characters give exactly the same corpus to every tokenizer.
        # No content is discarded; overlapping windows retain boundary context.
        header = document["id"] + "\n" + text.splitlines()[1][:96] + "\n"
        for ordinal, start in enumerate(range(0, len(text), 360)):
            end = min(start + 480, len(text))
            result.append({"id": document["id"] + "#" + str(ordinal),
                           "text": header + text[start:end],
                           "metadata": {**copy.deepcopy(document["metadata"]),
                                        "representation": name, "source_id": document["id"],
                                        "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                        "source_start": start, "source_end": end,
                                        "header_characters": len(header)}})
            if end == len(text):
                break
    return result
