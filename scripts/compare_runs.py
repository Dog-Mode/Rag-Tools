"""Paired retrieval comparison, clustering intervals by source identity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT)]


def grouped_interval(rows, metric, iterations=1000):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["grupo_identidade"]].append(row[metric])
    if not buckets:
        return {"mean": None, "ci95": None, "groups": 0, "queries": 0}
    sums = np.array([sum(v) for v in buckets.values()])
    counts = np.array([len(v) for v in buckets.values()])
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(sums), size=(iterations, len(sums)))
    values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"mean": float(sums.sum()/counts.sum()), "ci95": [float(v) for v in np.percentile(values,[2.5,97.5])],
            "groups": len(sums), "queries": int(counts.sum()), "method": "identity-cluster bootstrap", "iterations": iterations, "seed": 42}


def compare(root: Path, split_manifest: Path | None = None):
    split_config = json.loads(split_manifest.read_text(encoding="utf-8")) if split_manifest else None
    rows, manifests = {}, {}
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not (directory/"manifest.json").exists():
            continue
        meta = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
        if meta["status"] != "completed":
            raise ValueError("Comparison needs completed runs; partial/failing runs cannot select finalists.")
        manifests[directory.name] = meta
        collected = defaultdict(list)
        with (directory/"rankings.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if split_config:
                    row["metrics"]["original_split"] = row["metrics"]["split"]
                    row["metrics"]["split"] = split_config["group_assignments"][row["metrics"]["grupo_identidade"]]
                collected[(row["domain"],row["mode"])].append(row["metrics"])
        rows[directory.name] = collected
    hashes = [m["dataset_sha256"] for m in manifests.values()]
    if not hashes or any(h != hashes[0] for h in hashes):
        raise ValueError("Datasets must be identical for paired comparison.")
    representations = {m["resolved_config"]["pdm_representation"] for m in manifests.values()}
    if len(representations) != 1:
        raise ValueError("Document representations differ.")
    for domain in ("pdm","materiais_base"):
        corpus_hashes={m["provenance"][domain]["corpus_sha256"] for m in manifests.values()}
        if len(corpus_hashes)!=1:
            raise ValueError("Indexed corpus contents differ.")
    neural=[m for name,m in manifests.items() if name!="bm25"]
    precisions={m["provenance"]["pdm"].get("precision_actual") for m in neural}
    if precisions!={"torch.float32"}:
        raise ValueError("This comparison protocol requires observed float32 in every neural run.")
    for m in neural:
        for domain in ("pdm","materiais_base"):
            p=m["provenance"][domain]
            if p["dimensions"]!=1024 or p["hybrid"]!={"method":"RRF","constant":60.0,"weights":{"semantic":1.0,"textual":1.0},"candidate_pool_size":50}:
                raise ValueError("Embedding dimensions or RRF protocol differ.")
    report = {"source_run": str(root), "representation": representations.pop(), "profiles": {}, "paired_vs_bm25": {},
              "split_version": split_config["version"] if split_config else "historical_v1",
              "split_manifest": str(split_manifest) if split_manifest else None,
              "observed_neural_precision":"torch.float32",
              "scope": "synthetic development/regression; no independent holdout or production winner", "winner": None}
    scores = {}
    for profile, groups in rows.items():
        report["profiles"][profile] = {}
        for (domain, mode), values in groups.items():
            key = domain+"/"+mode
            report["profiles"][profile][key] = {split: {metric: grouped_interval([r for r in values if split=="all" or r["split"]==split], metric)
                for metric in ("recall_at_1", "recall_at_10", "reciprocal_rank")} for split in ("all","dev","test")}
            base = {r["id_pedido"]:r for r in rows["bm25"][(domain,"textual")]}
            if set(base) != {r["id_pedido"] for r in values}:
                raise ValueError("Paired queries differ.")
            deltas=[{**r,"delta_recall_at_1":r["recall_at_1"]-base[r["id_pedido"]]["recall_at_1"]} for r in values]
            report["paired_vs_bm25"][profile+"/"+key]=grouped_interval(deltas,"delta_recall_at_1")
        if profile != "bm25":
            # Predeclared equal weighting of domains, dev only, hybrid R@1 then MRR.
            dev=[report["profiles"][profile][domain+"/hybrid"]["dev"] for domain in ("materiais","pdm")]
            scores[profile]=(sum(d["recall_at_1"]["mean"] for d in dev)/2,
                             sum(d["reciprocal_rank"]["mean"] for d in dev)/2)
    report["development_scores"] = scores
    report["provisional_finalists"] = sorted(scores,key=lambda p:(-scores[p][0],-scores[p][1],p))[:2]
    report["selection_rule"] = "dev only, equal-domain hybrid Recall@1; tie by hybrid MRR, then profile id; provisional for C, no winner"
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path)
    args=parser.parse_args()
    report=compare(args.run_root,args.split_manifest)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps({"finalists":report["provisional_finalists"],"winner":None}))


if __name__ == "__main__":
    main()
