"""Fixed-context diagnostics and fixture-aware replay of a real API pilot."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from collections import Counter

PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT/"src"),str(PROJECT)]

from cadastro_rag.llm.recorded_provider import RecordedProvider
from cadastro_rag.pdm import load_catalog, get_class, normalize_value
from cadastro_rag.pipeline import Pipeline
from scripts.evaluate import apply_fixture, public_request


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir",type=Path,required=True)
    parser.add_argument("--annotations",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    rows=[json.loads(l) for l in (args.pilot_dir/"results.jsonl").read_text(encoding="utf-8").splitlines()]
    annotations={a["gold"]["id_pedido"]:a for a in map(json.loads,args.annotations.read_text(encoding="utf-8").splitlines())}
    data=PROJECT/"data"
    catalog=load_catalog()
    materials=[json.loads(l) for l in (data/"materials.jsonl").read_text(encoding="utf-8").splitlines()]
    fixtures=json.loads((data/"fixtures.json").read_text(encoding="utf-8"))
    stats=Counter();details=[]
    for observed in rows:
        annotation=annotations[observed["id_pedido"]]
        request,gold=annotation["request_metadata"],annotation["gold"]
        current,equivalences=apply_fixture(materials,fixtures.get(request.get("fixture_id",""),{}))
        rule_result=Pipeline(catalog,current,mode="textual",equivalencias=equivalences).process(public_request(request))
        raw=observed.get("classificacao",{}).get("interpretacao_llm")
        result=observed
        if raw:
            provider=RecordedProvider(raw,observed["llm_execution"])
            result=Pipeline(catalog,current,mode="textual",extractor="anthropic",llm=provider,equivalencias=equivalences).process(public_request(request))
            if result.get("llm_execution",{}).get("error"):
                raise ValueError("Replay must match the original complete context.")
            stats["matched_real_response_replays"]+=1
            stats["raw_class_agreement"]+=raw["id_pdm"]==gold.get("id_pdm_esperado")
            for fact in raw["fatos"]:
                if fact["status"]!="PRESENTE":
                    continue
                stats["model_emitted_facts"]+=1
                if raw["id_pdm"] not in {c["id_pdm"] for c in catalog["classes"]}:
                    continue
                cls=get_class(catalog,raw["id_pdm"])
                rule=next((r for r in cls["atributos"] if r["nome"]==fact["campo"]),None)
                value=normalize_value(rule,fact["valor_original"]) if rule and fact["valor_original"] is not None else None
                stats["model_facts_matching_v1_gold"]+= value is not None and gold["atributos_esperados"].get(fact["campo"])==value
        stats["requests"]+=1
        stats["rule_action_correct"]+=rule_result["acao"]==gold["acao_esperada"]
        stats["claude_guarded_action_correct"]+=result["acao"]==gold["acao_esperada"]
        stats["guarded_emitted_attributes"]+=len(result.get("atributos",{}))
        stats["guarded_attributes_matching_gold"]+=sum(gold["atributos_esperados"].get(k)==v for k,v in result.get("atributos",{}).items())
        stats["evidence_rejections"]+=sum(i.get("tipo") in ("ASSOCIACAO_NAO_VERIFICADA","EVIDENCIA_NAO_VERIFICADA") for i in result.get("issues",[]))
        details.append({"id_pedido":request["id_pedido"],"fixture":request.get("fixture_id"),"expected":gold,
                        "rules":rule_result,"recorded_claude_guarded":result,"original_clean_base_action":observed["acao"]})
    report={"scope":"development diagnostic on synthetic v1; frozen real BM25/PDM contexts, fixture-aware rule replay; no new API calls",
            "not_homologated":True,"counts":dict(stats),"new_api_calls":0,
            "fact_precision_against_v1_gold":stats["model_facts_matching_v1_gold"]/stats["model_emitted_facts"] if stats["model_emitted_facts"] else None,
            "fact_metric_note":"Counts ALL emitted PRESENTE facts, including extras; disagreement with v1 is not necessarily hallucination, especially in conflict/ambiguous cases.",
            "remaining":"Independent expert annotation and semantic question/evidence adjudication remain necessary."}
    (args.output_dir/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    (args.output_dir/"details.jsonl").write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in details),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False))


if __name__=="__main__":
    main()
