"""Observed API token usage with a dated, parameterized list-price estimate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def estimate(meta: dict, prices: dict) -> float | None:
    rates=prices["models"].get(meta.get("model_returned"))
    usage=meta.get("usage",{})
    if not rates or not usage or usage.get("cache_creation_input_tokens",0):
        return None
    return (usage.get("input_tokens",0)*rates["input_per_million"]+
            usage.get("output_tokens",0)*rates["output_per_million"]+
            usage.get("cache_read_input_tokens",0)*rates["cache_read_per_million"])/1_000_000


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,required=True)
    parser.add_argument("--prices",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    prices=json.loads(args.prices.read_text(encoding="utf-8"))
    records={}
    for directory in args.run_root.glob("continuation-*"):
        if not directory.is_dir():
            continue
        for path in list(directory.rglob("results.jsonl"))+list(directory.rglob("decisions.jsonl")):
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    row=json.loads(line)
                    business=row.get("resultado",row)
                    meta=business.get("llm_execution",{})
                    if meta.get("execution_kind")!="real_api":
                        continue
                    key=meta.get("message_id") or meta.get("request_id") or str(path)+":"+str(business.get("id_pedido"))
                    records.setdefault(key,{"source":str(path),"metadata":meta,"estimated_usd":estimate(meta,prices)})
    report={"kind":"observed token usage; estimated list price, not invoice", "prices":prices,
            "logical_calls_with_metadata":len(records),
            "responses_with_message_id":sum(bool(r["metadata"].get("message_id")) for r in records.values()),
            "input_tokens":sum(r["metadata"].get("usage",{}).get("input_tokens",0) for r in records.values()),
            "output_tokens":sum(r["metadata"].get("usage",{}).get("output_tokens",0) for r in records.values()),
            "estimated_usd_priced_responses":sum(r["estimated_usd"] or 0 for r in records.values()),
            "unpriced_calls":sum(r["estimated_usd"] is None for r in records.values()),
            "calls":list(records.values()),"note":"Includes failed/truncated responses with usage; real response replay is excluded. SDK transport retries are not independently counted."}
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps({k:report[k] for k in ("logical_calls_with_metadata","input_tokens","output_tokens","estimated_usd_priced_responses","unpriced_calls")}))


if __name__=="__main__":
    main()
