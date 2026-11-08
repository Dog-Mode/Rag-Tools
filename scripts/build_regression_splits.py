"""Versioned, grouped regression splits; never claims a new independent holdout."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import copy
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from scripts.evaluate import apply_fixture,public_request


def assign(groups: dict[str,Counter], seed: int=42) -> dict[str,str]:
    rng=random.Random(seed)
    total=Counter()
    for counts in groups.values():total.update(counts)
    ids=sorted(groups)
    rng.shuffle(ids)
    ids.sort(key=lambda key:-groups[key]["requests"])
    buckets=[Counter(),Counter()]
    assignments={}
    def loss(candidate):
        return sum(((candidate[k]-total[k]/2)/max(total[k],1))**2 for k in total)
    for identifier in ids:
        costs=[]
        for index in (0,1):
            candidate=buckets[index]+groups[identifier]
            costs.append(loss(candidate)+loss(buckets[1-index]))
        index=0 if costs[0]<costs[1] else 1 if costs[1]<costs[0] else rng.randrange(2)
        buckets[index].update(groups[identifier])
        assignments[identifier]=index
    # Deterministic local improvement preserves groups while reducing imbalance.
    for _ in range(10):
        improved=False
        for identifier in ids:
            old=assignments[identifier];new=1-old
            before=loss(buckets[0])+loss(buckets[1])
            a=buckets[old].copy();a.subtract(groups[identifier])
            b=buckets[new]+groups[identifier]
            if loss(a)+loss(b)<before-1e-12:
                buckets[old],buckets[new]=a,b
                assignments[identifier]=new;improved=True
        if not improved:break
    return {key: "dev" if index==0 else "test" for key,index in assignments.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=PROJECT/"data")
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    data=args.data_dir
    requests=[json.loads(l) for l in (data/"requests.jsonl").read_text(encoding="utf-8").splitlines()]
    expected={g["id_pedido"]:g for g in map(json.loads,(data/"expected.jsonl").read_text(encoding="utf-8").splitlines())}
    materials=[json.loads(l) for l in (data/"materials.jsonl").read_text(encoding="utf-8").splitlines()]
    fixtures=json.loads((data/"fixtures.json").read_text(encoding="utf-8"))
    corpus={}
    groups=defaultdict(Counter);features={}
    for request in requests:
        fixture=request.get("fixture_id","")
        if fixture not in corpus:
            current,_=apply_fixture(materials,fixtures.get(fixture,{}))
            corpus[fixture]={m["codigo_material"]:m for m in current}
        gold=expected[request["id_pedido"]]
        status="|".join(sorted({corpus[fixture][code]["status"] for code in gold["codigos_relevantes"]})) or "SEM_IDENTIDADE_DEFINIDA"
        cls=gold.get("id_pdm_esperado") or "SEM_CLASSE"
        values={"class":cls,"scenario":request["cenario"],"status":status}
        features[request["id_pedido"]]=values
        groups[gold["grupo_identidade"]].update(["requests"]+[key+":"+value for key,value in values.items()])
    assignments=assign(groups)
    copied=copy.deepcopy(requests)
    before=defaultdict(Counter);after=defaultdict(Counter)
    for old,new in zip(requests,copied):
        new["split"]=assignments[expected[old["id_pedido"]]["grupo_identidade"]]
        assert public_request(old)==public_request(new)
        for key,value in features[old["id_pedido"]].items():
            before[key+":"+value][old["split"]]+=1
            after[key+":"+value][new["split"]]+=1
    args.output_dir.mkdir(parents=True,exist_ok=False)
    for name in ("pdm_catalog.json","pdm_documents.jsonl","materials.jsonl","fixtures.json","expected.jsonl"):
        shutil.copyfile(data/name,args.output_dir/name)
    (args.output_dir/"requests.jsonl").write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in copied),encoding="utf-8")
    manifest={"version":"synthetic_v1_regression_splits_v2","seed":42,"purpose":"balanced regression metadata only; entire dataset already used, NOT an independent holdout",
              "group_assignments":assignments,"before":dict(before),"after":dict(after),
              "changed_inference_inputs":0,"gold_semantics_changed":False,
              "gold_sha256":hashlib.sha256((data/"expected.jsonl").read_bytes()).hexdigest(),
              "algorithm":"greedy normalized squared imbalance across class/scenario/status/request counts, identity groups indivisible, deterministic local improvement"}
    (args.output_dir/"split_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"requests":len(copied),"groups":len(groups),"split_counts":dict(Counter(r["split"] for r in copied)),"inference_changes":0}))


if __name__=="__main__":
    main()
