"""Executable, source-traceable interpretation of the supplied PDM snapshot.

The NCM functions implement only the supplied workbook. They do not certify
official current NCM validity. Original evidence is retained in the catalog.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
NCM_SCOPE = "SNAPSHOT_PDM; VIGENCIA_OFICIAL_NAO_VERIFICADA"


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(c for c in text if not unicodedata.combining(c)).upper()
    return " ".join(text.split())


def _source(sheet: str, row: int) -> dict:
    return {"arquivo": "03_padrao_cadastro_PDM.xlsx", "aba": sheet, "linha": row}


def _compile_catalog(raw: dict, digest: str) -> dict:
    attrs_by_class: dict[str, list] = {}
    for row_number, row in enumerate(raw["ATRIBUTOS"][1:], 2):
        pid, order, name, required, when, fmt, values = row
        attrs_by_class.setdefault(pid, []).append({
            "nome": normalize_text(name), "ordem": int(order),
            "obrigatorio": required == "S", "quando_se_aplica": when,
            "formato": fmt,
            "valores_permitidos": [normalize_text(v) for v in str(values).split("|")] if values else [],
            "fonte": _source("ATRIBUTOS", row_number),
        })
    ncm_by_class: dict[str, list] = {}
    for row_number, row in enumerate(raw["NCM_REFERENCIA"][1:], 2):
        pid, codes, rule = row
        ncm_by_class.setdefault(pid, []).append({
            "codigos": [v.strip() for v in codes.split(",")],
            "regra": rule, "fonte": _source("NCM_REFERENCIA", row_number),
        })
    classes = []
    for row_number, row in enumerate(raw["CLASSES"][1:], 2):
        pid, noun, qualifier, group, unit, ncm, criterion = row
        name_sources = []
        if pid in {"PDM050", "PDM110"}:
            sheet = "SUBSTANTIVOS_CONEXOES" if pid == "PDM050" else "SUBSTANTIVOS_SOBRESSALENTES"
            names = [normalize_text(r[0]) for r in raw[sheet][1:]]
            name_sources = [_source(sheet, n) for n in range(2, len(raw[sheet]) + 1)]
            clean_noun, clean_qualifier = "", ""
        elif pid == "PDM100":
            names = [normalize_text(noun + " " + v.strip()) for v in qualifier.split("|")]
            clean_noun, clean_qualifier = "FILTRO", ""
        else:
            clean_noun, clean_qualifier = normalize_text(noun), normalize_text(qualifier)
            names = [normalize_text(clean_noun + " " + clean_qualifier)]
        classes.append({
            "id_pdm": pid, "substantivo": clean_noun, "qualificador": clean_qualifier,
            "substantivo_fonte": noun, "qualificador_fonte": qualifier,
            "nomes_permitidos": names, "fontes_nomes": name_sources,
            "grupo_mercadoria": group, "unidade_padrao": unit,
            "criterio_identidade": criterion,
            "tipo_identidade": "REFERENCIA_FABRICANTE" if pid in {"PDM100", "PDM110"} else "ESPECIFICACAO_TECNICA",
            "atributos": sorted(attrs_by_class[pid], key=lambda r: r["ordem"]),
            "regras_ncm": ncm_by_class[pid], "ncm_fonte": ncm,
            "fonte": _source("CLASSES", row_number), "version": digest[:16],
        })
    return {
        "version": digest[:16], "source_sha256": digest,
        "source_hash_target": "data/pdm_source.json (extracao tabular do arquivo original)",
        "fonte": "03_padrao_cadastro_PDM.xlsx",
        "ncm_scope": NCM_SCOPE,
        "regras_gerais": [
            {"texto": row[0], "fonte": _source("REGRAS_GERAIS", i)}
            for i, row in enumerate(raw["REGRAS_GERAIS"][1:], 2)
        ],
        "classes": classes,
        "limitacoes": [
            "PDM nao define politica de obsolescencia, reativacao ou codigo sobrevivente.",
            "NCM usa apenas o snapshot fornecido; vigencia oficial nao foi consultada.",
            "PDM030 requer comprimento externo para NCM, embora ele seja opcional para identidade.",
            "PDM070 ANTICORTE e MALHA PIGMENTADA nao possuem mapeamento fiscal inequivoco no snapshot.",
        ],
    }


def load_catalog(path: str | Path | None = None) -> dict:
    chosen = Path(path) if path else ROOT / "data" / "pdm_catalog.json"
    if not chosen.exists() and path is None:
        chosen = ROOT / "data" / "pdm_source.json"
    content = chosen.read_bytes()
    raw = json.loads(content)
    if "classes" in raw:
        return raw
    return _compile_catalog(raw, hashlib.sha256(content).hexdigest())


def get_class(catalog: dict, id_pdm: str) -> dict:
    return next(c for c in catalog["classes"] if c["id_pdm"] == id_pdm)


def _decimal(text: str) -> Decimal | None:
    if not re.fullmatch(r"[+]?[0-9]+(?:[.,][0-9]+)?", text.strip()):
        return None
    try:
        return Decimal(text.strip().replace(",", "."))
    except InvalidOperation:
        logger.debug("Decimal normalization rejected an invalid value")
        return None


def _num(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",")


def _parse_inches(text: str) -> Fraction | None:
    text = normalize_text(text).replace("POLEGADAS", "POL").replace("POLEGADA", "POL")
    text = text.replace('"', "POL").replace("″", "POL")
    if text.endswith("POL"):
        text = text[:-3].strip()
    m = re.fullmatch(r"(\d+)[. ](\d+)/(\d+)", text)
    if m and int(m[3]):
        return Fraction(int(m[1])) + Fraction(int(m[2]), int(m[3]))
    m = re.fullmatch(r"(\d+)/(\d+)", text)
    if m and int(m[2]):
        return Fraction(int(m[1]), int(m[2]))
    value = _decimal(text)
    return Fraction(value) if value is not None else None


def _inches(value: Fraction) -> str:
    whole, remainder = divmod(value.numerator, value.denominator)
    if remainder == 0:
        return f"{whole}POL"
    fraction = f"{remainder}/{value.denominator}"
    return f"{whole}.{fraction}POL" if whole else fraction + "POL"


def _measure(text: str, expected: str | None) -> str:
    text = normalize_text(text)
    text = text.replace("MILIMETROS", "MM").replace("MILIMETRO", "MM")
    text = text.replace("CENTIMETROS", "CM").replace("CENTIMETRO", "CM")
    text = text.replace("METROS", "M").replace("METRO", "M")
    text = text.replace("POLEGADAS", "POL").replace("POLEGADA", "POL")
    text = text.replace("MM²", "MM2").replace("MM^2", "MM2").replace("MM 2", "MM2")
    if expected == "POL" or text.endswith("POL") or text.endswith(('"', "″")):
        m = re.fullmatch(r"([+]?\d+(?:[.,]\d+)?)\s*(MM|CM|M)", text)
        if m and expected == "POL":
            value = _decimal(m[1])
            scale = {"MM": Decimal(1), "CM": Decimal(10), "M": Decimal(1000)}[m[2]]
            return _inches(Fraction(value * scale / Decimal("25.4")))
        inches = _parse_inches(text)
        if inches is not None:
            if expected in {"MM", "CM", "M"}:
                value = Decimal(inches.numerator) / Decimal(inches.denominator) * Decimal("25.4")
                value /= {"MM": Decimal(1), "CM": Decimal(10), "M": Decimal(1000)}[expected]
                return _num(value) + expected
            return _inches(inches)
    m = re.fullmatch(r"([+]?\d+(?:[.,]\d+)?)\s*(MM2|MM|CM|M|BAR|MPA|KPA|PSI|KA|A|W)?", text)
    if not m:
        return text
    value = _decimal(m[1])
    unit = m[2] or expected
    if not unit:
        return _num(value)
    if expected in {"MM", "CM", "M"} and unit in {"MM", "CM", "M"}:
        factors = {"MM": Decimal(1), "CM": Decimal(10), "M": Decimal(1000)}
        value = value * factors[unit] / factors[expected]
        unit = expected
    elif expected == "BAR" and unit in {"BAR", "MPA", "KPA", "PSI"}:
        factors = {"BAR": Decimal(1), "MPA": Decimal(10), "KPA": Decimal("0.01"), "PSI": Decimal("0.0689475729")}
        value *= factors[unit]
        unit = "BAR"
    elif expected == "A" and unit == "KA":
        value *= 1000
        unit = "A"
    return _num(value) + unit


_ENUM_ALIASES = {
    "FKM": "FKM (VITON)", "VITON": "FKM (VITON)",
    "INOX 304": "ACO INOX 304", "INOX 316": "ACO INOX 316",
    "ACO INOXIDAVEL 304": "ACO INOX 304", "ACO INOXIDAVEL 316": "ACO INOX 316",
    "BORRACHA NITRILICA": "NBR", "GALVANIZADO A QUENTE": "GALVANIZADO A FOGO",
    "METRICA": "METRICA GROSSA", "ROSCA METRICA GROSSA": "METRICA GROSSA",
    "ROSCA METRICA FINA": "METRICA FINA", "FEMEA RETA BSPP": "FEMEA RETA BSP",
    "NAO-FACEADO": "NAO FACEADO",
}


def normalize_value(rule: dict, value: Any) -> str:
    text = normalize_text(value)
    if not text:
        return ""
    values = rule.get("valores_permitidos") or []
    if isinstance(values, str):
        values = [normalize_text(v) for v in values.split("|")]
    text = text.replace("²", "2")
    if text in values:
        return text
    alias = _ENUM_ALIASES.get(text)
    if alias in values:
        return alias
    # Whitespace and decimal separators are harmless within controlled enums.
    compact = re.sub(r"\s+", "", text).replace(".", ",")
    equivalent = [v for v in values if re.sub(r"\s+", "", v).replace(".", ",") == compact]
    if len(equivalent) == 1:
        return equivalent[0]
    fmt = normalize_text(rule.get("formato", ""))
    name = normalize_text(rule.get("nome", ""))
    if name in {"REFERENCIA FABRICANTE", "MODELO EQUIPAMENTO"}:
        return text
    if name in {"BITOLA", "PARA PARAFUSO", "ROSCA CORPO", "FURO"} and re.fullmatch(r"M\s*\d+(?:\s*X\s*\d+(?:[.,]\d+)?)?", text):
        return re.sub(r"\s+", "", text).replace(".", ",")
    if "ROSCA METRICA:" in fmt and "ROSCA EM POLEGADA:" in fmt:
        if text.endswith(("POL", '"', "\u2033")) or re.fullmatch(r"\d+(?:[. ]\d+)?/\d+", text):
            return _measure(text, "POL")
        return _measure(text, "MM")
    if "ROSCA METRICA:" in fmt and "POLEGADA:" in fmt:
        return _measure(text, None)
    if "POLEGADA EM FRACAO" in fmt:
        return _measure(text, "POL")
    for unit in ("MM2", "MM", "BAR", "M", "A", "W"):
        if re.search(r"NUMERO\s*\+\s*" + unit + r"(?![A-Z0-9])", fmt):
            return _measure(text, unit)
    if name == "FAIXA" and "BAR" in fmt:
        match = re.fullmatch(r"0\s*-\s*(.+)", text)
        if match:
            return "0-" + _measure(match[1], "BAR")
    if name == "REFERENCIA" and "2RS" in fmt:
        match = re.fullmatch(r"(\d{4,5})\s*[- ]?\s*(2RS|ZZ)?\s*(?:[/ -]\s*(C3))?", text)
        if match:
            return match[1] + ("-" + match[2] if match[2] else "") + ("/C3" if match[3] else "")
    return text


def normalized_attributes(class_def: dict, attrs: dict) -> dict[str, str]:
    rules = {r["nome"]: r for r in class_def["atributos"]}
    result = {}
    for key, value in attrs.items():
        name = normalize_text(key)
        rule = rules.get(name, {"nome": name})
        result[name] = normalize_value(rule, value)
    return result


def _name(substantivo: str, qualificador: str) -> str:
    return normalize_text((substantivo or "") + " " + (qualificador or ""))


def applicable(class_def: dict, rule: dict, attrs: dict, substantivo: str, qualificador: str) -> bool | None:
    condition = normalize_text(rule["quando_se_aplica"])
    attrs = normalized_attributes(class_def, attrs)
    name = _name(substantivo, qualificador)
    pid = class_def["id_pdm"]
    if condition in {"SEMPRE", "QUANDO INFORMADO PELO FABRICANTE"}:
        return True
    if pid == "PDM050":
        if not name or name not in class_def["nomes_permitidos"]:
            return None
        if condition == "SOMENTE FLANGE":
            return name == "FLANGE"
        if condition == "SOMENTE TE REDUCAO, LUVA REDUCAO E BUCHA REDUCAO":
            return name in {"TE REDUCAO", "LUVA REDUCAO", "BUCHA REDUCAO"}
        if condition == "TODAS, EXCETO FLANGE":
            return name != "FLANGE"
        connection = attrs.get("CONEXAO")
        if name == "FLANGE":
            is_bw = False
        elif connection in {"ROSCA BSP", "ROSCA NPT", "SOLDA ENCAIXE SW", "SOLDA TOPO BW"}:
            is_bw = connection == "SOLDA TOPO BW"
        else:
            return None
        if condition.startswith("TODAS, EXCETO CONEXOES"):
            return not is_bw
        if condition.startswith("SOMENTE CONEXOES"):
            return is_bw
    if pid == "PDM060":
        value = attrs.get("NUMERO CONDUTORES", "")
        if not re.fullmatch(r"[1-9]\d*", value):
            return None
        return int(value) == 1
    if pid == "PDM061":
        value = attrs.get("TIPO")
        allowed = next(r["valores_permitidos"] for r in class_def["atributos"] if r["nome"] == "TIPO")
        if value not in allowed:
            return None
        return "OLHAL" in value or "FORQUILHA" in value
    if pid == "PDM062":
        value = attrs.get("TIPO")
        if value not in {"MINIDISJUNTOR DIN", "CAIXA MOLDADA", "MOTOR"}:
            return None
        if condition == "SOMENTE DISJUNTOR MOTOR":
            return value == "MOTOR"
        if condition == "SOMENTE MINIDISJUNTOR DIN":
            return value == "MINIDISJUNTOR DIN"
        return value in {"MINIDISJUNTOR DIN", "CAIXA MOLDADA"}
    if pid == "PDM070":
        value = attrs.get("MATERIAL")
        if not value:
            return None
        return value in {"VAQUETA", "RASPA"}
    if pid == "PDM081":
        value = attrs.get("TIPO")
        if value not in {"CORTE", "DESBASTE", "FLAP"}:
            return None
        return value == "FLAP" if condition == "SOMENTE FLAP" else value in {"CORTE", "DESBASTE"}
    return None


def _value_error(rule: dict, value: str) -> str | None:
    allowed = rule["valores_permitidos"]
    if allowed and value not in allowed:
        return "VALOR_FORA_DA_LISTA"
    if allowed:
        return None
    name, fmt = rule["nome"], normalize_text(rule["formato"])
    if name == "CA":
        return None if re.fullmatch(r"\d{5}", value) else "CA_DEVE_TER_CINCO_DIGITOS_SINTETICOS"
    if fmt == "INTEIRO":
        return None if re.fullmatch(r"[1-9]\d*", value) else "INTEIRO_POSITIVO_ESPERADO"
    if "POLEGADA EM FRACAO" in fmt:
        inches = _parse_inches(value) if value.endswith("POL") else None
        return None if inches is not None and inches > 0 else "POLEGADAS_POSITIVAS_ESPERADAS"
    if "ROSCA METRICA:" in fmt and "ROSCA EM POLEGADA:" in fmt:
        if value.endswith("POL"):
            inches = _parse_inches(value)
            return None if inches is not None and inches > 0 else "COMPRIMENTO_INVALIDO"
        return None if re.fullmatch(r"\d+(?:,\d+)?MM", value) and _decimal(value[:-2]) > 0 else "COMPRIMENTO_MM_OU_POL_ESPERADO"
    for unit in ("MM2", "MM", "BAR", "M", "A", "W"):
        if re.search(r"NUMERO\s*\+\s*" + unit + r"(?![A-Z0-9])", fmt):
            match = re.fullmatch(r"(\d+(?:,\d+)?)" + unit, value)
            return None if match and _decimal(match[1]) > 0 else "MEDIDA_POSITIVA_EM_" + unit + "_ESPERADA"
    if name == "FAIXA" and "BAR" in fmt:
        match = re.fullmatch(r"0-(\d+(?:,\d+)?)BAR", value)
        return None if match and _decimal(match[1]) > 0 else "FAIXA_0_MAXIMO_BAR_ESPERADA"
    if name in {"REFERENCIA FABRICANTE", "REFERENCIA", "MODELO EQUIPAMENTO"} and not re.search(r"[A-Z0-9]", value):
        return "CODIGO_INVALIDO"
    return None


def validate_item(class_def: dict, attrs: dict, substantivo: str, qualificador: str) -> dict:
    attrs = normalized_attributes(class_def, attrs)
    missing, invalid, not_applicable, unknown = [], [], [], []
    name = _name(substantivo, qualificador)
    if name not in class_def["nomes_permitidos"]:
        invalid.append({"atributo": "SUBSTANTIVO_QUALIFICADOR", "valor": name, "motivo": "NOME_FORA_DA_CLASSE"})
    rules = {r["nome"]: r for r in class_def["atributos"]}
    for attr_name, value in attrs.items():
        if attr_name not in rules and value:
            invalid.append({"atributo": attr_name, "valor": value, "motivo": "ATRIBUTO_NAO_PREVISTO_NA_CLASSE"})
    for rule in class_def["atributos"]:
        attr_name = rule["nome"]
        value = attrs.get(attr_name, "")
        applies = applicable(class_def, rule, attrs, substantivo, qualificador)
        if applies is None:
            unknown.append(attr_name)
            continue
        if not applies:
            not_applicable.append(attr_name)
            if value:
                invalid.append({"atributo": attr_name, "valor": value, "motivo": "ATRIBUTO_NAO_APLICAVEL"})
            continue
        if not value:
            if rule["obrigatorio"]:
                missing.append(attr_name)
            continue
        reason = _value_error(rule, value)
        if reason:
            invalid.append({"atributo": attr_name, "valor": value, "motivo": reason})
    if class_def["id_pdm"] == "PDM020" and attrs.get("REFERENCIA"):
        ref = attrs["REFERENCIA"]
        match = re.fullmatch(r"\d{4,5}(?:-(2RS|ZZ))?(?:/(C3))?", ref)
        if match:
            expected_seal = {None: "ABERTO", "2RS": "BORRACHA AMBOS LADOS", "ZZ": "METALICA AMBOS LADOS"}[match[1]]
            if attrs.get("VEDACAO") and attrs["VEDACAO"] != expected_seal:
                invalid.append({"atributo": "VEDACAO", "valor": attrs["VEDACAO"], "motivo": "CONFLITO_COM_REFERENCIA"})
            if match[2] and attrs.get("FOLGA") and attrs["FOLGA"] != "C3":
                invalid.append({"atributo": "FOLGA", "valor": attrs["FOLGA"], "motivo": "CONFLITO_COM_REFERENCIA"})
    return {"valid": not (missing or invalid or unknown), "missing": missing, "invalid": invalid,
            "not_applicable": not_applicable, "conditional_unknown": unknown}


def identity_key(class_def: dict, attrs: dict, substantivo: str, qualificador: str) -> str | None:
    attrs = normalized_attributes(class_def, attrs)
    pid = class_def["id_pdm"]
    if pid in {"PDM100", "PDM110"}:
        identity = {}
        for attr_name in ("FABRICANTE", "REFERENCIA FABRICANTE"):
            rule = next(r for r in class_def["atributos"] if r["nome"] == attr_name)
            value = attrs.get(attr_name, "")
            if not value or _value_error(rule, value):
                return None
            identity[attr_name] = value
        payload = {"id_pdm": pid, "atributos": identity}
    else:
        name = _name(substantivo, qualificador)
        if name not in class_def["nomes_permitidos"]:
            return None
        identity = {}
        for rule in class_def["atributos"]:
            if not rule["obrigatorio"]:
                continue
            applies = applicable(class_def, rule, attrs, substantivo, qualificador)
            if applies is None:
                return None
            if not applies:
                continue
            value = attrs.get(rule["nome"], "")
            if not value or _value_error(rule, value):
                return None
            identity[rule["nome"]] = value
        payload = {"id_pdm": pid, "nome": name, "atributos": identity}
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def format_description(class_def: dict, attrs: dict, substantivo: str, qualificador: str) -> str:
    attrs = normalized_attributes(class_def, attrs)
    parts = [_name(substantivo, qualificador)]
    for rule in class_def["atributos"]:
        value = attrs.get(rule["nome"], "")
        if value and applicable(class_def, rule, attrs, substantivo, qualificador) is True:
            parts.append(rule["nome"] + ": " + value)
    return "; ".join(p for p in parts if p)


def resolve_ncm(class_def: dict, attrs: dict, substantivo: str, qualificador: str) -> str | None:
    """Resolve only the provided PDM snapshot; no claim of official validity."""
    attrs = normalized_attributes(class_def, attrs)
    pid, name = class_def["id_pdm"], _name(substantivo, qualificador)
    material = attrs.get("MATERIAL", "")
    if pid == "PDM012":
        if material == "PVC":
            return "3917.39.00"
        if material in {"EPDM", "NBR", "SBR"}:
            return {"LONAS TEXTEIS": "4009.31.00", "ESPIRAL ACO + LONAS TEXTEIS": "4009.41.00"}.get(attrs.get("REFORCO"))
        return None
    if pid == "PDM014":
        if material.startswith("PVC"):
            return "3917.39.00"
        return "4009.41.00" if material == "BORRACHA COM ESPIRAL ACO" else None
    if pid == "PDM030":
        value = attrs.get("COMPRIMENTO EXTERNO", "")
        if not re.fullmatch(r"\d+(?:,\d+)?MM", value):
            return None
        mm = _decimal(value[:-2])
        if mm is None or mm <= 0:
            return None
        return "4010.39.00" if mm <= 600 or mm > 2400 else "4010.32.00" if mm <= 1800 else "4010.34.00"
    if pid == "PDM034":
        return {"PTFE EXPANDIDO": "3926.90.90", "EPDM": "4016.93.00", "NBR": "4016.93.00"}.get(material)
    if pid == "PDM050":
        if name not in class_def["nomes_permitidos"]:
            return None
        if material == "FERRO MALEAVEL GALVANIZADO":
            return "7307.19.90"
        inox = material.startswith("ACO INOX")
        if not inox and not material.startswith("ACO CARBONO"):
            return None
        if name == "FLANGE":
            return "7307.21.00" if inox else "7307.91.00"
        connection = attrs.get("CONEXAO")
        if connection == "SOLDA TOPO BW":
            return "7307.23.00" if inox else "7307.93.00"
        if connection == "SOLDA ENCAIXE SW":
            return "7307.29.00" if inox else "7307.99.00"
        if connection in {"ROSCA BSP", "ROSCA NPT"}:
            if name.startswith(("COTOVELO", "LUVA")):
                return "7307.22.00" if inox else "7307.92.00"
            return "7307.29.00" if inox else "7307.99.00"
        return None
    if pid == "PDM051":
        seam = attrs.get("COSTURA")
        if material == "ACO CARBONO API 5L GR B":
            return "7304.19.00"
        if material == "ACO GALVANIZADO NBR 5580" and seam == "COM COSTURA":
            return "7306.30.00"
        if material == "ACO INOX A312 TP316L" and seam == "COM COSTURA":
            return "7306.40.00"
        if material == "ACO CARBONO A106 GR B" and seam == "SEM COSTURA":
            diameter = _parse_inches(attrs.get("DIAMETRO NOMINAL", ""))
            if diameter is not None and 0 < diameter <= 8:
                return "7304.39.10"
            if diameter in {Fraction(10), Fraction(12)}:
                return "7304.39.90"
        return None
    if pid == "PDM070":
        return {"VAQUETA": "4203.29.00", "RASPA": "4203.29.00", "NITRILICA": "4015.19.00", "LATEX": "4015.19.00", "MALHA REVESTIDA PU": "6116.10.00"}.get(material)
    if pid == "PDM071":
        return {"ACO": "6403.40.00", "COMPOSITE": "6403.99.90"}.get(attrs.get("BIQUEIRA"))
    if pid == "PDM081":
        return {"CORTE": "6804.22.11", "DESBASTE": "6804.22.11", "FLAP": "6805.10.00"}.get(attrs.get("TIPO"))
    if pid == "PDM100":
        return {"FILTRO AR": "8421.31.00", "FILTRO COMBUSTIVEL": "8421.23.00", "FILTRO OLEO LUBRIFICANTE": "8421.23.00", "FILTRO HIDRAULICO": "8421.29.90", "FILTRO SEPARADOR AR/OLEO": "8421.39.90"}.get(name)
    if pid == "PDM110":
        if name == "PASTILHA FREIO":
            return "8708.30.11"
        if name == "DISCO FREIO":
            return "8708.30.90"
        return {
            "BRITADOR CONICO": "8474.90.00", "BRITADOR MANDIBULA": "8474.90.00",
            "PENEIRA VIBRATORIA": "8474.90.00", "MOINHO BOLAS": "8474.90.00",
            "BOMBA CENTRIFUGA": "8413.91.90", "BOMBA POLPA": "8413.91.90",
            "CORREIA TRANSPORTADORA": "8431.39.00", "ESCAVADEIRA HIDRAULICA": "8431.49.29",
            "CAMINHAO FORA DE ESTRADA": "8708.99.90", "PERFURATRIZ": "8431.43.90",
            "COMPRESSOR": "8414.90.39", "REDUTOR": "8483.90.00", "TURBINA HIDRAULICA": "8410.90.00",
        }.get(attrs.get("APLICACAO"))
    rules = class_def["regras_ncm"]
    return rules[0]["codigos"][0] if len(rules) == 1 and len(rules[0]["codigos"]) == 1 else None


def pdm_documents(catalog: dict) -> list[dict]:
    documents = []
    for c in catalog["classes"]:
        lines = [c["id_pdm"], "NOMES: " + "; ".join(c["nomes_permitidos"]),
                 "IDENTIDADE: " + c["criterio_identidade"], "UNIDADE: " + c["unidade_padrao"],
                 "GRUPO: " + c["grupo_mercadoria"]]
        for rule in c["atributos"]:
            lines.append(f"ATRIBUTO {rule['ordem']}: {rule['nome']}; OBRIGATORIO: {'SIM' if rule['obrigatorio'] else 'NAO'}; APLICACAO: {rule['quando_se_aplica']}; FORMATO: {rule['formato']}; VALORES: {' | '.join(rule['valores_permitidos'])}")
        lines.extend("NCM: " + ", ".join(r["codigos"]) + "; " + r["regra"] for r in c["regras_ncm"])
        documents.append({"id": c["id_pdm"], "text": "\n".join(lines), "metadata": {
            "id_pdm": c["id_pdm"], "version": catalog["version"], "fonte": c["fonte"],
            "tipo": "PDM", "ncm_scope": NCM_SCOPE,
        }})
    return documents
