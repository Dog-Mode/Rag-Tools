"""Measure real warm inference for the same first unique queries used in round A."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT)]

from cadastro_rag.experiments import load_experiment, manifest
from scripts.evaluate import read_jsonl, retrieval_query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.samples <= 100:
        parser.error("samples must be in [1, 100]")
    if args.output.exists():
        raise FileExistsError("A latency result already exists; select a new output.")
    resolved, options, pdm = load_experiment(args.config, args.profile, device="cpu", batch_size=1)
    provider = options["provider"]
    requests = read_jsonl(args.data_dir / "requests.jsonl")
    texts = list(dict.fromkeys(retrieval_query(r) for r in requests
                              if 0 < len(retrieval_query(r)) <= 50000))[:args.samples]
    prefixes = dict.fromkeys([options.get("query_prefix"), pdm.get("query_prefix", options.get("query_prefix"))])
    measurements = []
    for prefix in prefixes:
        provider.encode(texts, "query", prefix)
        measurements.append(provider.measure_query_latency(texts, prefix))
    import torch
    report = manifest(args.data_dir, resolved, args.output.stem)
    report.update(status="completed", execution_kind="real_local_neural",
                  scope="latency probe only; no quality rerun or LLM call",
                  provider=provider.describe(), torch_threads=torch.get_num_threads(),
                  uncached_warm_query_inference=measurements)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"profile": args.profile, "measurements": [
        {k: m[k] for k in ("count", "p50_ms", "p95_ms")} for m in measurements]}))


if __name__ == "__main__":
    main()
