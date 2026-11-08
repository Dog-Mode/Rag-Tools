#!/usr/bin/env python3
"""Avalia recuperação pura e decisões em trilhas separadas, sem esconder falhas."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
import logging
import uuid
import gc
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil

logger = logging.getLogger(__name__)

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT)]

PUBLIC_REQUEST_FIELDS = frozenset({
    "id_pedido", "texto", "anexo", "centro", "id_pdm", "substantivo", "qualificador",
    "atributos", "fabricante", "referencia_fabricante", "unidade_medida", "ncm",
})
MODES = ("textual", "semantic", "hybrid")
RETRIEVAL_K = 10
AMBIGUOUS_ATTRIBUTE_ACTIONS = frozenset({
    "REVISAR_CONFLITO", "REVISAR_CLASSIFICACAO", "FORA_DA_PDM", "PEDIDO_INVALIDO",
})


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def public_request(request: dict) -> dict:
    """Nenhum cenário, split, fixture ou gabarito é enviado à inferência."""
    return {key: copy.deepcopy(value) for key, value in request.items() if key in PUBLIC_REQUEST_FIELDS}


def apply_fixture(materials: list[dict], fixture: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Overlay apenas em memória. Não altera a base nem o objeto da fixture."""
    result = copy.deepcopy(materials)
    fixture = fixture or {}
    by_code = {m["codigo_material"]: m for m in result}
    if len(by_code) != len(result):
        raise ValueError("Código de material duplicado no corpus-base.")
    for patch in fixture.get("update_materials", []):
        code = patch["codigo_material"]
        if code not in by_code:
            raise ValueError(f"Fixture tenta atualizar código inexistente: {code}")
        by_code[code].update(copy.deepcopy(patch))
    for material in fixture.get("add_materials", []):
        code = material["codigo_material"]
        if code in by_code:
            raise ValueError(f"Fixture tenta adicionar código já existente: {code}")
        item = copy.deepcopy(material)
        result.append(item)
        by_code[code] = item
    return result, copy.deepcopy(fixture.get("equivalencias", []))


def material_documents(materials: list[dict]) -> list[dict]:
    return [{"id": m["codigo_material"], "text": m["descricao_padronizada"],
             "metadata": {"id_pdm": m["id_pdm"], "status": m["status"], "centros": m.get("centros", [])}}
            for m in materials]


def retrieval_query(request: dict) -> str:
    """Consulta textual pura, sem classe/atributos do gabarito ou resolvedor exato."""
    return "\n".join(str(request.get(field) or "") for field in ("texto", "anexo")).strip()


def retrieval_measures(ranked_ids: list[str], relevant_ids: list[str]) -> dict:
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("Métricas de recuperação exigem pelo menos um relevante.")
    # Todas as métricas compartilham o mesmo ranking operacional de dez itens.
    # Um relevante na posição 11 não conta como acerto de MRR@10.
    ranked = list(dict.fromkeys(ranked_ids))[:RETRIEVAL_K]
    first_rank = next((rank for rank, identifier in enumerate(ranked, 1) if identifier in relevant), None)
    measures = {"relevant_count": len(relevant), "reciprocal_rank": 1 / first_rank if first_rank else 0.0}
    for k in (1, 5, 10):
        count = len(set(ranked[:k]) & relevant)
        measures[f"relevant_at_{k}"] = count
        measures[f"recall_at_{k}"] = count / len(relevant)
        measures[f"hit_at_{k}"] = int(count > 0)
    return measures


def summarize_retrieval(rows: list[dict]) -> dict:
    count = len(rows)
    relevant_count = sum(row["relevant_count"] for row in rows)
    mrr_at_10 = sum(row["reciprocal_rank"] for row in rows) / count if count else None
    result = {"queries_eligible": count, "relevant_documents": relevant_count,
              "mrr": mrr_at_10, "mrr_at_10": mrr_at_10,
              "mrr_cutoff": RETRIEVAL_K, "mrr_label": "MRR@10"}
    for k in (1, 5, 10):
        hits = sum(row[f"relevant_at_{k}"] for row in rows)
        result[f"recall_at_{k}"] = sum(row[f"recall_at_{k}"] for row in rows) / count if count else None
        result[f"micro_recall_at_{k}"] = hits / relevant_count if relevant_count else None
        result[f"hit_rate_at_{k}"] = sum(row[f"hit_at_{k}"] for row in rows) / count if count else None
    return result


def summarize_decisions(rows: list[dict]) -> dict:
    n = len(rows)
    actions = sum(r["acao_correta"] for r in rows)
    classes = sum(r["classe_correta"] for r in rows)
    complete = sum(r["acao_correta"] and r["classe_correta"] and r["codigo_correto"] for r in rows)
    attr_count = sum(r["atributos_avaliados"] for r in rows)
    attr_correct = sum(r["atributos_corretos"] for r in rows)
    attr_rows = [r for r in rows if r["atributos_avaliados"]]
    code_rows = [r for r in rows if r["avaliar_codigo"]]
    confusion: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        confusion[row["acao_esperada"]][row["acao_obtida"]] += 1
    result = {
        "pedidos": n,
        "acoes_corretas": actions,
        "acuracia_acao": actions / n if n else None,
        "classes_corretas": classes,
        "acuracia_classe": classes / n if n else None,
        "acao_classe_codigo_corretos": complete,
        "acuracia_acao_classe_codigo": complete / n if n else None,
        "codigos_avaliados": len(code_rows),
        "codigos_corretos": sum(r["codigo_correto"] for r in code_rows),
        "atributos_avaliados": attr_count,
        "atributos_corretos": attr_correct,
        "recall_atributos_esperados": attr_correct / attr_count if attr_count else None,
        "pedidos_com_atributos_avaliados": len(attr_rows),
        "dicionarios_atributos_exatos": sum(r["atributos_exatos"] for r in attr_rows),
        "taxa_dicionario_atributos_exato": sum(r["atributos_exatos"] for r in attr_rows) / len(attr_rows) if attr_rows else None,
        "excecoes": sum(bool(r.get("erro")) for r in rows),
        "confusao_acoes": {expected: dict(sorted(actual.items())) for expected, actual in sorted(confusion.items())},
    }
    def rate(name, subset, wrong):
        result[name] = {"count": sum(wrong(r) for r in subset), "denominator": len(subset),
                        "rate": sum(wrong(r) for r in subset) / len(subset) if subset else None}
    rate("wrong_reuse", [r for r in rows if r["acao_obtida"] == "REUTILIZAR"],
         lambda r: not r["acao_correta"] or not r["codigo_correto"])
    rate("wrong_new_proposal", [r for r in rows if r["acao_obtida"] == "PROPOR_CADASTRO"],
         lambda r: not r["acao_correta"] or not r.get("proposta_correta", False))
    review = lambda action: action.startswith("REVISAR_") or action == "PENDENTE_INFORMACAO"
    rate("necessary_review_attended", [r for r in rows if review(r["acao_esperada"])],
         lambda r: review(r["acao_obtida"]))
    rate("unnecessary_review", [r for r in rows if not review(r["acao_esperada"])],
         lambda r: review(r["acao_obtida"]))
    rate("correct_automation_coverage", [r for r in rows if r["acao_esperada"] in ("REUTILIZAR", "ESTENDER_CENTRO")],
         lambda r: r["acao_correta"] and r["codigo_correto"])
    emitted = sum(r.get("atributos_emitidos", 0) for r in rows)
    result["attribute_precision"] = {"correct": sum(r.get("emitidos_corretos", 0) for r in rows), "denominator": emitted,
                                    "value": sum(r.get("emitidos_corretos", 0) for r in rows) / emitted if emitted else None}
    result["evidence_issues"] = sum(r.get("evidence_issues", 0) for r in rows)
    return result


def grouped(rows: list[dict], field: str, summarizer) -> dict:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        buckets[str(row[field])].append(row)
    return {key: summarizer(values) for key, values in sorted(buckets.items())}


def validate_dataset(requests: list[dict], expected: list[dict], fixtures: dict) -> dict[str, dict]:
    ids = [r["id_pedido"] for r in requests]
    gold_ids = [g["id_pedido"] for g in expected]
    if len(ids) != len(set(ids)) or len(gold_ids) != len(set(gold_ids)) or set(ids) != set(gold_ids):
        raise ValueError("Pedidos e gabaritos devem ter IDs únicos e correspondência um a um.")
    by_id = {g["id_pedido"]: g for g in expected}
    groups: dict[str, set[str]] = defaultdict(set)
    for request in requests:
        gold = by_id[request["id_pedido"]]
        if request.get("fixture_id") and request["fixture_id"] not in fixtures:
            raise ValueError("Pedido referencia fixture inexistente.")
        groups[gold["grupo_identidade"]].add(request["split"])
    if any(len(splits) > 1 for splits in groups.values()):
        raise ValueError("Vazamento de variantes da mesma identidade entre dev e test.")
    return by_id


def evaluate(data_dir: Path, output_dir: Path, *, semantic_backend: str = "lsa",
             pipeline_modes: tuple[str, ...] = ("hybrid",), extractor: str = "rules",
             retrieval_modes: tuple[str, ...] = MODES, retriever_options: dict | None = None,
             pdm_options: dict | None = None, pipeline_options: dict | None = None,
             representation: str = "full_document_v1", latency_samples: int = 0) -> dict:
    from cadastro_rag.pdm import load_catalog
    from cadastro_rag.pipeline import Pipeline
    from cadastro_rag.retrieval import Retriever

    started = time.perf_counter()
    retriever_options = {"lazy": True, **(retriever_options or {})}
    pdm_options = pdm_options or {}
    pipeline_options = pipeline_options or {}
    cold_times = []
    catalog = load_catalog(data_dir / "pdm_catalog.json")
    materials = read_jsonl(data_dir / "materials.jsonl")
    requests = read_jsonl(data_dir / "requests.jsonl")
    expected = read_jsonl(data_dir / "expected.jsonl")
    fixtures = json.loads((data_dir / "fixtures.json").read_text(encoding="utf-8"))
    gold_by_id = validate_dataset(requests, expected, fixtures)
    pdm_docs = read_jsonl(data_dir / "pdm_documents.jsonl")
    from cadastro_rag.representation import pdm_representation
    pdm_docs = pdm_representation(pdm_docs, representation)
    if representation != "full_document_v1":
        pdm_options = {**pdm_options, "group_by": "id_pdm"}
    pdm_retriever = Retriever(pdm_docs, backend=semantic_backend, **{**retriever_options, **pdm_options})
    # Prebuild each semantic index once, distinguishing cold indexing from queries.
    def prepare(retriever):
        if any(m in ("semantic", "hybrid") for m in retrieval_modes + pipeline_modes):
            before = time.perf_counter()
            try:
                retriever._ensure_semantic()
            except Exception as exc:
                logger.warning("Index preparation failed: %s", type(exc).__name__)
                raise
            cold_times.append(time.perf_counter() - before)
    prepare(pdm_retriever)
    provider = retriever_options.get("provider")
    query_prewarm_seconds = None
    query_prewarm_count = 0
    if provider is not None and any(m in ("semantic", "hybrid") for m in retrieval_modes):
        # Batch the identical queries once per effective corpus prompt. These
        # vectors are also reused by fixture indexes; labels never enter encode.
        queries = list(dict.fromkeys(retrieval_query(r) for r in requests
                                    if retrieval_query(r) and len(retrieval_query(r)) <= 50000))
        before_prewarm = time.perf_counter()
        for prefix in dict.fromkeys([retriever_options.get("query_prefix"),
                                    pdm_options.get("query_prefix", retriever_options.get("query_prefix"))]):
            provider.encode(queries, "query", prefix)
            query_prewarm_count += len(queries)
        query_prewarm_seconds = time.perf_counter() - before_prewarm
    corpus_cache: dict[str, tuple[list[dict], list[dict], object]] = {}
    # Índices e regras são iguais nos três modos. O processamento é sequencial;
    # alterar apenas mode evita reajustar LSA para cada modo da mesma fixture.
    pipeline_cache: dict[str, object] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / name).exists() for name in ("evaluation.json", "decisions.jsonl", "rankings.jsonl", "regressions.jsonl")):
        raise FileExistsError("Run output already exists; historical results cannot be overwritten.")
    reg_path = output_dir / "regressions.jsonl"
    decision_path = output_dir / "decisions.jsonl"
    retrieval_rows: dict[str, dict[str, list[dict]]] = {domain: {mode: [] for mode in retrieval_modes} for domain in ("materiais", "pdm")}
    decision_rows = {mode: [] for mode in pipeline_modes}
    retrieval_exclusions = {"materiais": Counter(), "pdm": Counter()}
    regressions_count = Counter()

    def context(fixture_id: str):
        if fixture_id not in corpus_cache:
            fixture = fixtures.get(fixture_id, {})
            current_materials, equivalences = apply_fixture(materials, fixture)
            retriever = Retriever(material_documents(current_materials), backend=semantic_backend, **retriever_options)
            prepare(retriever)
            corpus_cache[fixture_id] = current_materials, equivalences, retriever
        return corpus_cache[fixture_id]

    with reg_path.open("w", encoding="utf-8") as regressions, decision_path.open("w", encoding="utf-8") as decisions, \
            (output_dir / "rankings.jsonl").open("w", encoding="utf-8") as rankings:
        def regression(record: dict) -> None:
            regressions.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            regressions_count[record["tipo"]] += 1

        for index, request in enumerate(requests):
            gold = gold_by_id[request["id_pedido"]]
            fixture_id = request.get("fixture_id", "")
            current_materials, equivalences, material_retriever = context(fixture_id)
            available_codes = {m["codigo_material"] for m in current_materials}
            if not set(gold["codigos_relevantes"]) <= available_codes:
                raise ValueError(f"Gabarito contém código fora do corpus aplicado: {request['id_pedido']}")
            query = retrieval_query(request)
            classes_relevant = [gold["id_pdm_esperado"]] if gold.get("id_pdm_esperado") and gold.get("avaliar_recuperacao_pdm", True) else []
            domain_settings = {
                "materiais": (material_retriever, gold["codigos_relevantes"]),
                "pdm": (pdm_retriever, classes_relevant),
            }
            for domain, (retriever, relevant) in domain_settings.items():
                if not relevant:
                    retrieval_exclusions[domain]["sem_relevancia_definida_ou_classe_explicita_no_formulario"] += 1
                    continue
                if not query:
                    retrieval_exclusions[domain]["consulta_textual_vazia"] += 1
                    continue
                for mode in retrieval_modes:
                    # No filtro de classe, gabarito, resolvedor exato ou ação esperada.
                    # k=10 mantém o pool RRF operacional padrão de 50 por fonte,
                    # sem ampliá-lo artificialmente ao tamanho do corpus.
                    before = time.perf_counter()
                    hits = []
                    try:
                        hits = retriever.search(query, mode=mode, k=RETRIEVAL_K)
                        ranked = [str(hit["id"]) for hit in hits] if domain == "materiais" else [str(hit.get("metadata", {}).get("id_pdm") or hit["id"]) for hit in hits]
                        error = None
                    except Exception as exc:
                        logger.warning("Retrieval failed: %s", type(exc).__name__)
                        ranked, error = [], type(exc).__name__
                    metrics = retrieval_measures(ranked, relevant)
                    metrics.update({"id_pedido": request["id_pedido"], "split": request["split"], "cenario": request["cenario"],
                                    "id_pdm": gold.get("id_pdm_esperado"), "grupo_identidade": gold["grupo_identidade"],
                                    "status": "|".join(sorted({m["status"] for m in current_materials if m["codigo_material"] in gold["codigos_relevantes"]})) or "NA",
                                    "latency_ms": (time.perf_counter() - before) * 1000, "erro": error})
                    retrieval_rows[domain][mode].append(metrics)
                    rankings.write(json.dumps({"domain": domain, "mode": mode, "query": query,
                        "metrics": metrics, "relevant": relevant, "hits": hits}, ensure_ascii=False) + "\n")
                    if metrics["recall_at_10"] < 1 or error:
                        regression({"tipo": "recuperacao", "dominio": domain, "modo": mode,
                                    "id_pedido": request["id_pedido"], "split": request["split"], "cenario": request["cenario"],
                                    "codigos_relevantes": relevant, "top_10": ranked[:10], "recall_at_10": metrics["recall_at_10"], "erro": error})

            for mode in pipeline_modes:
                cache_key = fixture_id
                if cache_key not in pipeline_cache:
                    pipeline_cache[cache_key] = Pipeline(catalog, current_materials, mode=mode,
                                                        semantic_backend=semantic_backend, extractor=extractor,
                                                        equivalencias=equivalences, pdm_options=pdm_options,
                                                        pdm_representation=representation,
                                                        **retriever_options, **pipeline_options)
                pipeline_cache[cache_key].mode = mode
                try:
                    result = pipeline_cache[cache_key].process(public_request(request))
                    error = None
                except Exception as exc:
                    logger.warning("Pipeline failed: %s", type(exc).__name__)
                    error = type(exc).__name__
                    result = {"id_pedido": request["id_pedido"], "id_pdm": None, "acao": "ERRO_EXECUCAO", "atributos": {}, "erro": error}
                evaluate_attrs = bool(gold["atributos_esperados"]) and gold["acao_esperada"] not in AMBIGUOUS_ATTRIBUTE_ACTIONS
                expected_attrs = gold["atributos_esperados"] if evaluate_attrs else {}
                actual_attrs = result.get("atributos") or {}
                expected_codes = gold["codigos_relevantes"]
                if gold["acao_esperada"] == "INDICAR_SUBSTITUTO":
                    by_code = {m["codigo_material"]: m for m in current_materials}
                    expected_codes = []
                    for origin in gold["codigos_relevantes"]:
                        item, seen = by_code[origin], {origin}
                        for _ in range(8):
                            dest = item.get("substituto_codigo")
                            if not item.get("substituicao_aprovada") or dest not in by_code or dest in seen:
                                break
                            item = by_code[dest]
                            seen.add(dest)
                            if item["status"] == "ATIVO":
                                expected_codes.append(dest)
                                break
                evaluate_code = gold["acao_esperada"] in ("REUTILIZAR", "ESTENDER_CENTRO", "INDICAR_SUBSTITUTO") and bool(expected_codes)
                stats = {"id_pedido": request["id_pedido"], "split": request["split"], "cenario": request["cenario"],
                         "acao_esperada": gold["acao_esperada"], "acao_obtida": result.get("acao"),
                         "acao_correta": result.get("acao") == gold["acao_esperada"],
                         "classe_correta": result.get("id_pdm") == gold.get("id_pdm_esperado"),
                         "avaliar_codigo": evaluate_code,
                         "codigo_correto": (result.get("codigo_material") in expected_codes) if evaluate_code else result.get("acao") not in ("REUTILIZAR", "ESTENDER_CENTRO", "INDICAR_SUBSTITUTO"),
                         "atributos_avaliados": len(expected_attrs),
                         "atributos_corretos": sum(actual_attrs.get(k) == value for k, value in expected_attrs.items()),
                         "atributos_exatos": actual_attrs == expected_attrs if evaluate_attrs else True,
                         "atributos_emitidos": len(actual_attrs),
                         "emitidos_corretos": sum(gold["atributos_esperados"].get(k) == v for k, v in actual_attrs.items()),
                         "evidence_issues": sum(i.get("tipo") in ("EVIDENCIA_NAO_VERIFICADA", "ASSOCIACAO_NAO_VERIFICADA", "VALOR_NAO_SUSTENTADO_PELO_TRECHO") for i in result.get("issues", [])),
                         "proposta_correta": result.get("acao") == gold["acao_esperada"] and actual_attrs == expected_attrs and bool(result.get("identity_key")) and bool(result.get("ncm")) and bool(result.get("evidencias")),
                         "erro": error or ("PROVIDER_EXECUTION_FAILED" if result.get("acao") == "ERRO_EXECUCAO" else None)}
                decision_rows[mode].append(stats)
                decisions.write(json.dumps({"modo": mode, "split": request["split"], "cenario": request["cenario"],
                                            "fixture_id": fixture_id or None, "resultado": result, "avaliacao": stats},
                                           ensure_ascii=False, sort_keys=True) + "\n")
                if not all(stats[key] for key in ("acao_correta", "classe_correta", "codigo_correto", "atributos_exatos")) or error:
                    regression({"tipo": "pipeline", "modo": mode, "id_pedido": request["id_pedido"],
                                "split": request["split"], "cenario": request["cenario"], "fixture_id": fixture_id or None,
                                "pedido": public_request(request), "esperado": gold, "resultado": result, "avaliacao": stats})
            if (index + 1) % 100 == 0:
                print(json.dumps({"pedidos_avaliados": index + 1, "total": len(requests)}), flush=True)

    online_latency = []
    if provider is not None and latency_samples:
        sample = list(dict.fromkeys(retrieval_query(r) for r in requests if 0 < len(retrieval_query(r)) <= 50000))[:latency_samples]
        for prefix in dict.fromkeys([retriever_options.get("query_prefix"), pdm_options.get("query_prefix", retriever_options.get("query_prefix"))]):
            online_latency.append(provider.measure_query_latency(sample, prefix))
    retrieval_report = {}
    for domain in ("materiais", "pdm"):
        retrieval_report[domain] = {"excluidos": dict(retrieval_exclusions[domain]), "modos": {}}
        for mode in retrieval_modes:
            values = retrieval_rows[domain][mode]
            retrieval_report[domain]["modos"][mode] = {
                "total": summarize_retrieval(values), "por_split": grouped(values, "split", summarize_retrieval),
                "por_cenario": grouped(values, "cenario", summarize_retrieval),
                "por_classe": grouped(values, "id_pdm", summarize_retrieval),
                "por_status": grouped(values, "status", summarize_retrieval),
                "por_grupo_identidade": grouped(values, "grupo_identidade", summarize_retrieval),
                "latency_ms": {"p50": float(np.percentile([r["latency_ms"] for r in values], 50)) if values else None,
                               "p95": float(np.percentile([r["latency_ms"] for r in values], 95)) if values else None},
                "failures": sum(bool(r["erro"]) for r in values)}
    pipeline_report = {mode: {"total": summarize_decisions(rows), "por_split": grouped(rows, "split", summarize_decisions),
                              "por_cenario": grouped(rows, "cenario", summarize_decisions)} for mode, rows in decision_rows.items()}
    input_files = ("materials.jsonl", "pdm_catalog.json", "pdm_documents.jsonl", "requests.jsonl", "expected.jsonl", "fixtures.json")
    report = {
        "avaliado_em_utc": datetime.now(timezone.utc).isoformat(),
        "duracao_segundos": round(time.perf_counter() - started, 3),
        "pedidos": len(requests), "materiais_base": len(materials), "classes_pdm": len(catalog["classes"]),
        "backend_semantico": semantic_backend, "extrator": extractor,
        "pdm_representation": representation,
        "cold_index_seconds": cold_times,
        "query_prewarm_seconds": query_prewarm_seconds,
        "uncached_warm_query_inference": online_latency,
        "query_prewarm_inputs": query_prewarm_count,
        "query_latency_scope": "Neural: query vectors precomputed in batches, reported p50/p95 are cache lookup + ranking. LSA/BM25: query transform + ranking. Not live neural inference latency.",
        "rss_bytes_at_end": psutil.Process().memory_info().rss,
        "peak_memory_note": "RSS at end is a snapshot, not a sampled peak or total system memory.",
        "retrieval_k": RETRIEVAL_K, "mrr_cutoff": RETRIEVAL_K, "mrr_label": "MRR@10",
        "proveniencia_backend": {"pdm": pdm_retriever.describe(), "materiais_base": context("")[2].describe()},
        "sha256_entradas": {name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest() for name in input_files},
        "metodo": {
            "recuperacao": "Consulta texto+anexo em corpus completo, sem filtro de classe oriundo do gabarito, sem resolvedor exato e sem usar pedidos para ajustar o índice.",
            "relevancia_materiais": "Códigos de identidade pretendida. Itens novos não têm código relevante e são excluídos, com contagem explícita.",
            "relevancia_pdm": "Classe esperada; casos fora/ambíguos/inválidos e classe já explícita no formulário não entram no denominador.",
            "recall": "Média por consulta de |relevantes recuperados até k| / |relevantes|. Também há micro recall e hit rate, que não são a mesma medida.",
            "mrr": "MRR@10: média de 1/posição do primeiro relevante entre os dez recuperados, zero quando não aparece nesse corte. A chave mrr é um alias de mrr_at_10, não MRR integral.",
            "ranking_operacional": "Todos os modos usam search(k=10); Recall@1, Recall@5, Recall@10 e MRR@10 vêm desse mesmo ranking. A fusão mantém o pool RRF padrão de 50 candidatos por fonte, limitado pelos documentos disponíveis.",
            "pipeline": "Decisão avaliada separadamente; a pipeline usa o resolvedor exato de identidade como guarda. Acurácia decisória não mede recall do RAG.",
            "atributos": "Recall historico usa atributos esperados em casos nao ambiguos. Precision inclui TODOS os atributos emitidos contra anotacoes v1; fatos nao anotados nao contam como corretos. Em ambiguos, e concordancia com anotacao sintetica, nao verdade homologada.",
            "codigo": "Compara REUTILIZAR/ESTENDER_CENTRO e destino INDICAR_SUBSTITUTO seguindo apenas vinculos aprovados ate item ativo.",
            "splits": "Por identidade de origem, incluindo variações e derivados. Nenhum grupo cruza dev/test. A suíte inteira foi usada na integração; test não é um teste cego intocado. Holdout sintético não demonstra generalização real.",
            "falhas": "Exceções contam como falhas; regressions.jsonl preserva misses de recall@10 e diferenças da pipeline, inclusive desafios linguísticos.",
        },
        "recuperacao_pura": retrieval_report, "pipeline": pipeline_report,
        "regressoes": dict(regressions_count),
        "arquivos_saida": {"decisoes": "decisions.jsonl", "regressoes": "regressions.jsonl"},
        "limitacoes": ["Dados, pedidos e fixtures são sintéticos e compartilham o vocabulário da PDM.",
                       "LSA é uma baseline semântica local; não equivale a um modelo neural pré-treinado.",
                       "Não há estimativa de desempenho sobre o legado real nem sobre os 520 pedidos originais.",
                       "NCM é validado somente contra o snapshot PDM, sem consulta oficial de vigência.",
                       "Consultas livres e erros de digitação podem falhar no extrator determinístico; falhas permanecem no resultado."]}
    (output_dir / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "artifacts" / "runs")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--config", type=Path, help="experiment_plan.json from handoff; profiles file is its sibling.")
    parser.add_argument("--profile", default=None, help="bm25, lsa, bge_m3, qwen3_06b, e5_large_instruct, all")
    parser.add_argument("--stage", choices=("regression", "A_retrieval", "C_end_to_end"), default="regression")
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--representation", choices=("full_document_v1", "pdm_chunks_chars_v1"), default="full_document_v1")
    parser.add_argument("--latency-samples", type=int, default=0)
    parser.add_argument("--semantic-backend", default="lsa")
    parser.add_argument("--pipeline-modes", default="hybrid", help="Lista separada por vírgulas: textual,semantic,hybrid")
    parser.add_argument("--extractor", choices=("rules", "llm", "anthropic"), default="rules")
    parser.add_argument("--claude-model", default=None)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--llm-system-file", type=Path)
    parser.add_argument("--llm-prompt-version", default="interpretation-v2.1")
    args = parser.parse_args()
    from cadastro_rag.environment import load_environment
    env_metadata = load_environment(args.env_file)
    modes = tuple(dict.fromkeys(part.strip() for part in args.pipeline_modes.split(",") if part.strip()))
    if not modes or any(mode not in MODES for mode in modes):
        parser.error("--pipeline-modes deve conter textual, semantic e/ou hybrid.")
    if not 0 <= args.latency_samples <= 100:
        parser.error("--latency-samples must be between 0 and 100.")
    from cadastro_rag.experiments import load_experiment, manifest, MemorySampler
    run_id = args.run_id or (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
    if not run_id or Path(run_id).name != run_id or run_id in (".", "..") or any(c in run_id for c in "/\\:"):
        parser.error("run-id must be a single directory name.")
    if args.profile and not args.config:
        parser.error("--profile requires --config.")
    selected = args.profile or ("all" if args.config else "legacy")
    profiles = [selected]
    if selected == "all":
        if args.stage != "A_retrieval":
            parser.error("--profile all is restricted to A_retrieval; C requires explicit finalists.")
        profiles = ["bm25", "bge_m3", "qwen3_06b", "e5_large_instruct"]
    root = args.output_dir / run_id
    root.mkdir(parents=True, exist_ok=False)
    failed = False
    for profile in profiles:
        target = root / profile
        target.mkdir()
        resolved = {"profile_id": profile, "stage": args.stage, "extractor": args.extractor,
                    "pdm_representation": args.representation,
                    "latency_samples": args.latency_samples,
                    "pipeline_modes": modes, "claude_model": args.claude_model,
                    "llm_prompt_version": args.llm_prompt_version,
                    "llm_system": args.llm_system_file.read_text(encoding="utf-8") if args.llm_system_file else None,
                    "environment": env_metadata}
        run_manifest = manifest(args.data_dir, resolved, run_id + "/" + profile)
        path = target / "manifest.json"
        path.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        memory = MemorySampler()
        memory.start()
        try:
            options, pdm_options, backend = {}, {}, args.semantic_backend
            gc.collect()
            if args.config:
                config, options, pdm_options = load_experiment(args.config, profile,
                    allow_download=args.allow_model_download, device=args.device, batch_size=args.batch_size)
                backend = options.pop("semantic_backend")
                resolved.update(config)
            retrieval_modes = ("textual",) if profile == "bm25" else MODES
            pipeline_modes = () if args.stage == "A_retrieval" else modes
            if args.stage == "C_end_to_end" and args.extractor != "anthropic":
                raise ValueError("C_end_to_end requires an explicitly configured native Claude extractor.")
            llm = None
            if pipeline_modes and args.extractor == "anthropic":
                from cadastro_rag.llm.anthropic_provider import AnthropicProvider
                llm_config = resolved.get("plan", {}).get("llm", {})
                llm = AnthropicProvider(args.claude_model,
                    max_output_tokens=llm_config.get("max_output_tokens_initial"),
                    timeout=llm_config.get("timeout_seconds_initial"),
                    max_retries=llm_config.get("max_retries_initial"),
                    max_calls=llm_config.get("max_calls_per_request_initial"),
                    prompt_version=args.llm_prompt_version)
            report = evaluate(args.data_dir, target, semantic_backend=backend,
                pipeline_modes=pipeline_modes, extractor=args.extractor, retrieval_modes=retrieval_modes,
                retriever_options=options, pdm_options=pdm_options,
                representation=args.representation,
                latency_samples=args.latency_samples,
                pipeline_options={"claude_model": args.claude_model, "llm": llm,
                                  "llm_system": resolved["llm_system"]})
            failures = sum(v["failures"] for d in report["recuperacao_pura"].values() for v in d["modos"].values())
            failures += sum(v["total"]["excecoes"] for v in report["pipeline"].values())
            execution_kind = "real_local_neural" if backend == "sentence_transformers" and profile != "bm25" else "local_rules_baseline"
            if pipeline_modes and args.extractor == "anthropic":
                execution_kind = "real_api_and_local_neural" if backend == "sentence_transformers" else "real_api_and_local_baseline"
            run_manifest.update(status="completed" if failures == 0 else "completed_with_failures", failures=failures,
                                execution_kind=execution_kind,
                                provenance=report["proveniencia_backend"])
            failed |= failures > 0
            print(json.dumps({"profile": profile, "pedidos": report["pedidos"], "output": str(target),
                "pipeline": {mode: stats["total"]["acuracia_acao"] for mode, stats in report["pipeline"].items()},
                "regressoes": report["regressoes"], "failures": failures}, ensure_ascii=False))
        except Exception as exc:
            logger.warning("Experiment failed: %s", type(exc).__name__)
            # Known model/config errors are sanitized at their source. Never
            # serialize an arbitrary SDK exception or its response body.
            run_manifest.update(status="failed", error_type=type(exc).__name__, failures=1)
            provider = locals().get("options", {}).get("provider")
            if provider is not None:
                run_manifest["provider"] = provider.describe()
            failed = True
            print(json.dumps({"profile": profile, "status": "failed", "error_type": type(exc).__name__, "output": str(target)}))
        finally:
            run_manifest["memory"] = memory.finish()
            run_manifest["resolved_config"] = resolved
            run_manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
            path.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
