"""Conservative source checks shared by local and native interpretation paths."""
from __future__ import annotations

import re
import unicodedata

from .pdm import normalize_text


def original_span(raw: str, quote: str) -> tuple[int, int] | None:
    """Map a normalized parser citation back to original character offsets."""
    chars, offsets = [], []
    for index, char in enumerate(raw):
        expanded = unicodedata.normalize("NFKD", char)
        for value in expanded:
            if unicodedata.combining(value):
                continue
            for upper in value.upper():
                if upper.isspace():
                    if chars and chars[-1] == " ":
                        continue
                    upper = " "
                chars.append(upper)
                offsets.append(index)
    needle = normalize_text(quote)
    position = "".join(chars).find(needle)
    if not needle or position < 0:
        return None
    return offsets[position], offsets[position + len(needle) - 1] + 1


def uncertain_language(raw: str) -> bool:
    """Until scope resolution is approved, negation/corrections require review."""
    # NAO FACEADO is the exact controlled PDM value for sensor mounting,
    # rather than a denial of a requested fact.
    text = re.sub(r"\bNAO FACEADO\b", "", normalize_text(raw))
    return bool(re.search(r"\b(?:NAO|CORRIGINDO|CORRECAO|OU|DESCONSIDERE|EM VEZ)\b", text))


def verify_source(request: dict, evidence: dict, value: str) -> bool:
    """Validate exact source offsets or an explicit structured field path."""
    source = evidence.get("fonte")
    if evidence.get("associacao") == "INCERTA":
        return False
    if source == "formulario":
        path = evidence.get("caminho_formulario")
        if not isinstance(path, str):
            return False
        keys = path.removeprefix("/" ).replace("/", ".").split(".")
        if keys[0] not in {"atributos", "fabricante", "referencia_fabricante", "substantivo", "qualificador", "id_pdm", "unidade_medida", "ncm"}:
            return False
        current = request
        for key in keys:
            if not isinstance(current, dict) or key not in current:
                return False
            current = current[key]
        return str(current) == value and evidence.get("inicio") is None and evidence.get("fim") is None
    raw = request.get(source) if source in ("texto", "anexo") else None
    start, end, quote = evidence.get("inicio"), evidence.get("fim"), evidence.get("trecho")
    return (isinstance(raw, str) and type(start) is int and type(end) is int
            and 0 <= start < end <= len(raw) and raw[start:end] == quote
            and not uncertain_language(raw))
