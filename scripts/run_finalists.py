"""Run the two development finalists sequentially from a frozen source snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison",type=Path,required=True)
    parser.add_argument("--model",required=True)
    parser.add_argument("--env-file",type=Path,required=True)
    args=parser.parse_args()
    comparison=json.loads(args.comparison.read_text(encoding="utf-8"))
    profiles=comparison["provisional_finalists"]
    if len(profiles)!=2 or len(set(profiles))!=2:
        raise ValueError("Exactly two measured development finalists are required.")
    snapshot=PROJECT/"artifacts/runs/continuation-C-source"
    snapshot.mkdir(exist_ok=False)
    for name in ("src","scripts","config"):
        shutil.copytree(PROJECT/name,snapshot/name,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    shutil.copyfile(PROJECT/"pyproject.toml",snapshot/"pyproject.toml")
    hashes={str(p.relative_to(snapshot)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(snapshot.rglob("*")) if p.is_file()}
    (snapshot/"snapshot.json").write_text(json.dumps({"files":hashes,"comparison":str(args.comparison.resolve()),
        "finalists":profiles,"purpose":"fixed implementation during sequential real API/model runs"},indent=2),encoding="utf-8")
    for profile in profiles:
        command=[sys.executable,str(snapshot/"scripts/evaluate.py"),
            "--output-dir",str(PROJECT/"artifacts/runs"),"--run-id","continuation-C-"+profile,
            "--data-dir",str(PROJECT/"artifacts/runs/continuation-development-data"),
            "--config",str(snapshot/"config/continuation_float32/experiment_plan.json"),
            "--profile",profile,"--stage","C_end_to_end","--representation",comparison["representation"],
            "--extractor","anthropic","--claude-model",args.model,"--env-file",str(args.env_file.resolve()),
            "--device","cpu","--batch-size","1","--latency-samples","20","--pipeline-modes","hybrid"]
        log=PROJECT/("artifacts/runs/continuation-C-"+profile+".log")
        with log.open("x",encoding="utf-8") as stream:
            completed=subprocess.run(command,cwd=PROJECT,stdout=stream,stderr=subprocess.STDOUT)
        print(json.dumps({"profile":profile,"exit_code":completed.returncode,"log":str(log)}),flush=True)
        if completed.returncode:
            raise SystemExit(completed.returncode)


if __name__=="__main__":
    main()
