"""Separate candidate-set metric for annotated incomplete requests; no hidden intended identity."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT/"src"),str(PROJECT)]

from cadastro_rag.pdm import load_catalog,get_class,applicable,normalize_value
from scripts.evaluate import apply_fixture


def compatible_codes(cls, attrs, materials, noun="", qualifier=""):
    decisive=[r for r in cls["atributos"] if
        (r["nome"] in ("FABRICANTE","REFERENCIA FABRICANTE") if cls["id_pdm"] in ("PDM100","PDM110")
         else r["obrigatorio"] and applicable(cls,r,attrs,noun,qualifier) is not False)]
    result=[]
    for material in materials:
        if material["id_pdm"]!=cls["id_pdm"]:
            continue
        if noun and material.get("substantivo") and material["substantivo"]!=noun:
            continue
        if qualifier and material.get("qualificador") and material["qualificador"]!=qualifier:
            continue
        if any(r["nome"] in attrs and material["atributos"].get(r["nome"]) is not None and
               normalize_value(r,attrs[r["nome"]])!=normalize_value(r,material["atributos"][r["nome"]]) for r in decisive):
            continue
        result.append(material["codigo_material"])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,required=True)
    parser.add_argument("--data-dir",type=Path,default=PROJECT/"data")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    catalog=load_catalog(args.data_dir/"pdm_catalog.json")
    gold={g["id_pedido"]:g for g in map(json.loads,(args.data_dir/"expected.jsonl").read_text(encoding="utf-8").splitlines())}
    requests={r["id_pedido"]:r for r in map(json.loads,(args.data_dir/"requests.jsonl").read_text(encoding="utf-8").splitlines())}
    materials=[json.loads(l) for l in (args.data_dir/"materials.jsonl").read_text(encoding="utf-8").splitlines()]
    fixtures=json.loads((args.data_dir/"fixtures.json").read_text(encoding="utf-8"))
    cache={};sets={}
    for identifier,g in gold.items():
        if g["acao_esperada"]!="PENDENTE_INFORMACAO" or not g.get("id_pdm_esperado"):
            continue
        fixture=requests[identifier].get("fixture_id","")
        if fixture not in cache:cache[fixture]=apply_fixture(materials,fixtures.get(fixture,{}))[0]
        cls=get_class(catalog,g["id_pdm_esperado"])
        codes=compatible_codes(cls,g["atributos_esperados"],cache[fixture],g.get("substantivo_esperado",""),g.get("qualificador_esperado",""))
        if codes:sets[identifier]=codes
    summaries={}
    for directory in args.run_root.iterdir():
        path=directory/"rankings.jsonl"
        if not directory.is_dir() or not path.exists():continue
        rows=defaultdict(list)
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row=json.loads(line);identifier=row["metrics"]["id_pedido"]
                if row["domain"]!="materiais" or identifier not in sets:continue
                ranked=[h["id"] for h in row["hits"]]
                rows[row["mode"]].append({"id_pedido":identifier,"compatible":sets[identifier],
                    **{"hit_at_"+str(k):bool(set(ranked[:k])&set(sets[identifier])) for k in (1,5,10)}})
        summaries[directory.name]={mode:{"queries":len(values),"ambiguous_multiple_compatible":sum(len(v["compatible"])>1 for v in values),
            **{"hit_rate_at_"+str(k):sum(v["hit_at_"+str(k)] for v in values)/len(values) if values else None for k in (1,5,10)}} for mode,values in rows.items()}
    report={"scope":"evaluation-only use of frozen partial annotations; candidates are compatible, not confirmed identical or substitutable",
        "historical_gold_unchanged":True,"compatible_sets":sets,"profiles":summaries,
        "limitations":"Uses existing v1 partial annotations; human adjudication remains required. Ranking is reused because no inference input or corpus changed."}
    with args.output.open("x",encoding="utf-8") as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps({"eligible_incomplete_requests":len(sets),"multiple_compatible":sum(len(v)>1 for v in sets.values())}))


if __name__=="__main__":main()
