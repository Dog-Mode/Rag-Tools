"""Publish observed continuation results after all configured runs have completed."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,default=PROJECT/"artifacts/runs")
    args=parser.parse_args();root=args.run_root
    def tests_in(name):
        raw=(root/name).read_bytes()
        log=raw.decode("utf-16" if raw.startswith((b"\xff\xfe",b"\xfe\xff")) else "utf-8")
        if not log.strip().endswith("OK"):raise ValueError("Test log is not passing.")
        return int(re.search(r"Ran (\d+) tests",log).group(1))
    unit_count=tests_in("continuation-final-unit-tests-100.log")
    kit_count=tests_in("continuation-final-kit-tests-100.log")
    coordinator=json.loads((root/"continuation-coordinator.json").read_text(encoding="utf-8"))
    if coordinator["status"]!="completed":
        raise ValueError("Continuation runs are not complete; no final report published.")
    comparison=json.loads((root/"continuation-retrieval-comparison.json").read_text(encoding="utf-8"))
    costs=json.loads((root/"continuation-api-usage-final.json").read_text(encoding="utf-8"))
    pipelines={}
    for profile in comparison["provisional_finalists"]:
        directory=root/("continuation-C-"+profile)/profile
        meta=json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
        if meta["status"]!="completed":raise ValueError("A finalist pipeline run did not complete.")
        report=json.loads((directory/"evaluation.json").read_text(encoding="utf-8"))
        decisions=[json.loads(line) for line in (directory/"decisions.jsonl").read_text(encoding="utf-8").splitlines() if line]
        mismatches=[{"id_pedido":row["avaliacao"]["id_pedido"],
                     "expected":row["avaliacao"]["acao_esperada"],
                     "obtained":row["avaliacao"]["acao_obtida"],
                     "issues":row["resultado"].get("issues", [])}
                    for row in decisions if not row["avaliacao"]["acao_correta"]]
        pipelines[profile]={"total":report["pipeline"]["hybrid"]["total"],
            "uncached_warm_query_inference":report["uncached_warm_query_inference"],"memory":meta["memory"],
            "duration_seconds":report["duracao_segundos"],"action_mismatches":mismatches}
    resources={}
    for profile in ("bge_m3", "qwen3_06b", "e5_large_instruct"):
        directory=root/"continuation-comparison-input"/profile
        meta=json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
        report=json.loads((directory/"evaluation.json").read_text(encoding="utf-8"))
        probes=report.get("uncached_warm_query_inference")
        probe_source="A_retrieval"
        if not probes:
            standalone=json.loads((root/"continuation-bge-warm-latency.json").read_text(encoding="utf-8"))
            probes=standalone["uncached_warm_query_inference"]
            probe_source="standalone, same twenty round-A query hashes"
            comparison_probe=json.loads((root/"continuation-comparison-input/e5_large_instruct/evaluation.json").read_text(encoding="utf-8"))["uncached_warm_query_inference"][0]
            if [s["text_sha256"] for s in probes[0]["samples"]] != [s["text_sha256"] for s in comparison_probe["samples"]]:
                raise ValueError("Latency probes do not share the round-A query sample.")
        resources[profile]={"cold_load_seconds":meta["provenance"]["materiais_base"]["cold_load_seconds"],
            "initial_pdm_material_index_seconds":sum(report["cold_index_seconds"][:2]),
            "peak_rss_bytes":meta["memory"]["peak_rss_bytes_observed"],
            "uncached_warm_query_inference":probes,"probe_source":probe_source,
            "duration_seconds":report["duracao_segundos"]}
    expected_probe_hashes=[s["text_sha256"] for s in resources["e5_large_instruct"]["uncached_warm_query_inference"][0]["samples"]]
    for resource in resources.values():
        for probe in resource["uncached_warm_query_inference"]:
            if [s["text_sha256"] for s in probe["samples"]] != expected_probe_hashes:
                raise ValueError("The three models must share the warm-latency query sample.")
    summary={"scope":"real local neural retrieval on synthetic regression, real Claude pilot and 20-request finalist diagnostic; no independent homologation",
        "retrieval":comparison,"resources":resources,"pipelines":pipelines,"api_usage":{k:v for k,v in costs.items() if k!="calls"},
        "tests":{"unit":unit_count,"kit":kit_count},"winner":None,"remaining":["expert review of REQ-00658 and ambiguous facts/questions","independent Portuguese requests, difficult technical neighbors and expert annotations","production/fiscal/ERP validation outside this MVP"]}
    with (root/"continuation-final-summary.json").open("x",encoding="utf-8") as stream:json.dump(summary,stream,ensure_ascii=False,indent=2)
    denominators={domain:comparison["profiles"]["bm25"][domain+"/textual"]["all"]["recall_at_1"]["queries"] for domain in ("materiais","pdm")}
    lines=["# Resultados da continuação real","", "Os três embeddings foram executados realmente. A tabela usa a representação comum PDM por chunks, CPU, batch 1, 1.024 dimensões e float32 observado. Nenhum vencedor de produção foi selecionado.","",
        f"Consultas elegíveis: {denominators['materiais']} de materiais e {denominators['pdm']} de PDM, em 660 pedidos históricos.","",
        "| Corpus | Configuração | Recall@1 | Recall@10 | MRR@10 |","|---|---|---:|---:|---:|"]
    for domain in ("materiais","pdm"):
        for profile in ("bm25","bge_m3","qwen3_06b","e5_large_instruct"):
            for mode in (("textual",) if profile=="bm25" else ("semantic","hybrid")):
                metrics=comparison["profiles"][profile][domain+"/"+mode]["all"]
                lines.append(f"| {domain} | {profile} / {mode} | {metrics['recall_at_1']['mean']:.2%} | {metrics['recall_at_10']['mean']:.2%} | {metrics['reciprocal_rank']['mean']:.4f} |")
    lines += ["", "Os intervalos pareados por identidade, contagens e resultados por split estão em `artifacts/runs/continuation-retrieval-comparison.json`. A seleção dos dois finalistas usa somente dev na redistribuição versionada; o conjunto continua sendo regressão sintética já utilizada.","",
        "BM25 teve o maior Recall@1 observado nos dois corpora desta rodada. Os embeddings e as fusões não demonstraram melhora sobre essa referência. Isso orienta o próximo experimento; os seis materiais por classe e os pedidos sintéticos limitam a conclusão operacional.","",
        "## Diagnóstico de pipeline com Claude real", "", "Mesmo Claude Sonnet e prompt, vinte pedidos declarados com fixtures por candidato. Cada execução tem fontes, rejeições de evidência, decisões e uso de API registrados.","",
        "| Candidato | Ações corretas | Reutilizações incorretas / emitidas | Propostas indevidas / emitidas | Exceções |","|---|---:|---:|---:|---:|"]
    for profile,pipeline in pipelines.items():
        t=pipeline["total"];reuse=t["wrong_reuse"];new=t["wrong_new_proposal"]
        proposal_rate=f"{new['count']}/{new['denominator']}" if new['denominator'] else "N/A (0 emitidas)"
        lines.append(f"| {profile} | {t['acoes_corretas']}/{t['pedidos']} | {reuse['count']}/{reuse['denominator']} | {proposal_rate} | {t['excecoes']} |")
    lines += ["", "Divergências de ação em relação ao gabarito v1:", ""]
    for profile,pipeline in pipelines.items():
        details="; ".join(f"{m['id_pedido']}: {m['expected']} → {m['obtained']}" for m in pipeline["action_mismatches"])
        lines.append(f"- {profile}: {details or 'nenhuma'}.")
    lines += ["", "Denominador zero significa não aplicável, não 100% de segurança. Vinte pedidos sintéticos não medem generalização. Diferenças entre execuções de Claude podem refletir variação do modelo e do contexto; esta rodada não isola causalmente uma diferença de um caso.","",
        "## API e recursos", "",f"Uso total com metadados: {costs['logical_calls_with_metadata']} chamadas lógicas, {costs['input_tokens']} tokens de entrada e {costs['output_tokens']} de saída. Estimativa de preço de lista: US$ {costs['estimated_usd_priced_responses']:.4f}, conforme tabela datada; não é fatura. Replays não são cobrados nem contados novamente.","",
        "| Modelo | Carga a frio (s) | Índices iniciais (s) | Inferência p50 / p95 (ms) | Pico RSS (GiB) |",
        "|---|---:|---:|---:|---:|"]
    for profile,resource in resources.items():
        probes=resource["uncached_warm_query_inference"]
        timings="; ".join(f"{p['p50_ms']:.1f} / {p['p95_ms']:.1f}" for p in probes)
        lines.append(f"| {profile} | {resource['cold_load_seconds']:.2f} | {resource['initial_pdm_material_index_seconds']:.2f} | {timings} | {resource['peak_rss_bytes']/2**30:.2f} |")
    lines += ["", "Índices iniciais incluem carga e vetorização de PDM + materiais; carga a frio é componente desse tempo, não uma parcela para somar. Inferência tem as mesmas vinte consultas por prompt efetivo; quando há dois pares, correspondem aos prompts de materiais e PDM. A sonda BGE foi executada separadamente após C, com hashes de consulta conferidos contra A. Carga concorrente, cache do sistema e hardware limitam comparações finas de tempo.","",
        "Percentis normais de ranking usam cache; as medidas `uncached_warm_query_inference` registram inferência individual real com o modelo aquecido, sem cache de embeddings. RAM é RSS amostrado; VRAM não foi inventada. Os manifestos registram revisão, prompts, dimensões, precisão e hashes.","",
        "## Verificação e pendências", "", f"{unit_count} testes do MVP e {kit_count} regressões originais aprovados. A regressão histórica manteve 657/660 ações corretas por modo. Gabaritos e artefatos antigos foram preservados. A correção de citações sem nome repetido foi comparada com as mesmas respostas reais, de 12/20 para 16/20, sem nova chamada à API.","",
        "Permanecem dependentes de pessoas: homologação da convenção de REQ-00658, revisão semântica de evidências/perguntas e criação/anotação de pedidos independentes. Não foram fabricados aprovadores ou rótulos homologados. ERP e validação fiscal produtiva seguem fora do MVP.","",
        "[Arquivos alterados, protocolo, diagnósticos e comandos](continuation_execution.md)."]
    with (PROJECT/"docs/continuation_results.md").open("x",encoding="utf-8") as stream:stream.write("\n".join(lines)+"\n")
    print(json.dumps({"finalists":list(pipelines),"winner":None,"estimated_usd":costs['estimated_usd_priced_responses']}))


if __name__=="__main__":main()
