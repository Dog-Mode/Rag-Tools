"""Simulador transacional de gravação; não se conecta a ERP real."""
from __future__ import annotations

import hashlib
from contextlib import closing
import json
import logging
import sqlite3
import uuid
from pathlib import Path

from .extraction import allowed_input
from .pdm import get_class, identity_key, validate_item

logger = logging.getLogger(__name__)


class Registry:
    def __init__(self, path: str | Path, catalog: dict):
        self.path = str(path)
        self.catalog = catalog
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS materiais (
                  codigo TEXT PRIMARY KEY, identidade TEXT NOT NULL UNIQUE,
                  status TEXT NOT NULL, dados TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pedidos (
                  id TEXT PRIMARY KEY, digest TEXT NOT NULL, resultado TEXT NOT NULL);
            """)

    def connect(self):
        # sqlite3's transaction context does not close the connection; Windows
        # retains the file handle until GC, breaking temporary-file cleanup.
        return closing(sqlite3.connect(self.path, timeout=15, isolation_level=None))

    def seed(self, materials: list[dict]):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                for item in materials:
                    cls = get_class(self.catalog, item["id_pdm"])
                    key = identity_key(cls, item["atributos"], item["substantivo"], item.get("qualificador", ""))
                    if not key:
                        raise ValueError("Simulador exige base inicial com identidades completas.")
                    existing = db.execute("SELECT identidade FROM materiais WHERE codigo=?", (item["codigo_material"],)).fetchone()
                    if existing:
                        if existing[0] != key:
                            raise ValueError("Codigo existente tem identidade diferente; nao substituir silenciosamente.")
                        continue
                    db.execute("INSERT INTO materiais VALUES (?,?,?,?)",
                               (item["codigo_material"], key, item["status"], json.dumps(item, ensure_ascii=False)))
                db.commit()
            except Exception as exc:
                db.rollback()
                logger.warning("Registry seed rolled back: type=%s", type(exc).__name__)
                raise

    def commit(self, request: dict, decision: dict) -> dict:
        """Same request+payload replays; concurrent same identity creates one row."""
        clean = allowed_input(request)
        request_id = clean.get("id_pedido")
        if not request_id or decision.get("id_pedido") != request_id:
            raise ValueError("Decisao deve corresponder ao pedido identificado.")
        digest = hashlib.sha256(json.dumps(clean, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                previous = db.execute("SELECT digest,resultado FROM pedidos WHERE id=?", (request_id,)).fetchone()
                if previous:
                    if previous[0] != digest:
                        raise ValueError("ID de pedido reutilizado com conteudo diferente.")
                    result = json.loads(previous[1])
                    result["replay_idempotente"] = True
                    db.commit()
                    return result
                if decision.get("acao") != "PROPOR_CADASTRO":
                    raise ValueError("Somente PROPOR_CADASTRO pode gerar material no simulador.")
                cls = get_class(self.catalog, decision["id_pdm"])
                attrs = decision["atributos"]
                validation = validate_item(cls, attrs, decision["substantivo"], decision.get("qualificador", ""))
                key = identity_key(cls, attrs, decision["substantivo"], decision.get("qualificador", ""))
                if not validation["valid"] or not key or key != decision.get("identity_key"):
                    raise ValueError("Identidade ou atributos da proposta nao passaram na revalidacao.")
                if not decision.get("ncm"):
                    raise ValueError("Proposta possui pendencia fiscal.")
                existing = db.execute("SELECT codigo,status FROM materiais WHERE identidade=?", (key,)).fetchone()
                if existing:
                    result = {"id_pedido": request_id, "status": "JA_EXISTENTE", "codigo_material": existing[0],
                              "status_material": existing[1], "replay_idempotente": False,
                              "motivo": "Identidade ja presente no momento da gravacao; nenhum segundo codigo criado."}
                else:
                    code = "SIM-" + uuid.uuid4().hex.upper()
                    item = {"codigo_material": code, "id_pdm": decision["id_pdm"], "atributos": attrs,
                            "substantivo": decision["substantivo"], "qualificador": decision.get("qualificador", ""),
                            "descricao_padronizada": decision["descricao_padronizada"], "ncm": decision["ncm"],
                            "unidade_medida": decision["unidade_medida"], "grupo_mercadoria": decision["grupo_mercadoria"],
                            "status": "ATIVO", "centros": [str(clean.get("centro") or "9000")], "sintetico": True}
                    db.execute("INSERT INTO materiais VALUES (?,?,?,?)", (code, key, "ATIVO", json.dumps(item, ensure_ascii=False)))
                    result = {"id_pedido": request_id, "status": "CADASTRADO_SIMULACAO", "codigo_material": code,
                              "replay_idempotente": False, "ncm_validade_oficial_verificada": False}
                db.execute("INSERT INTO pedidos VALUES (?,?,?)", (request_id, digest, json.dumps(result, ensure_ascii=False)))
                db.commit()
                return result
            except Exception as exc:
                db.rollback()
                logger.warning("Registry commit rolled back: type=%s", type(exc).__name__)
                raise

    def materials(self) -> list[dict]:
        with self.connect() as db:
            return [json.loads(row[0]) for row in db.execute("SELECT dados FROM materiais ORDER BY codigo")]

    def replay(self, request: dict) -> dict | None:
        clean = allowed_input(request)
        digest = hashlib.sha256(json.dumps(clean, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        with self.connect() as db:
            previous = db.execute("SELECT digest,resultado FROM pedidos WHERE id=?", (clean.get("id_pedido"),)).fetchone()
        if previous is None:
            return None
        if previous[0] != digest:
            raise ValueError("ID de pedido reutilizado com conteudo diferente.")
        result = json.loads(previous[1])
        result["replay_idempotente"] = True
        return result
