"""Explicit real-account discovery, then one synthetic smoke and a small pilot."""
import argparse
from datetime import datetime, timezone
import json
import os
import hashlib
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--model", default=os.getenv("CLAUDE_MODEL"))
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--pilot", type=int, default=20)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--requests-file", type=Path, help="Explicit development pilot JSONL; never indexed.")
    parser.add_argument("--skip-smoke", action="store_true", help="Use after a separately recorded successful smoke.")
    args = parser.parse_args()
    from cadastro_rag.environment import load_environment
    env_metadata = load_environment(args.env_file)
    args.model = args.model or os.getenv("CLAUDE_MODEL")
    if not 0 <= args.pilot <= 100:
        parser.error("pilot must be between zero and 100.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {"time": datetime.now(timezone.utc).isoformat(), "model_requested": args.model,
              "real_message_calls": 0, "status": "not_executed", "reason": None, "environment": env_metadata}
    try:
        if not os.getenv("ANTHROPIC_API_KEY"):
            report["reason"] = "ANTHROPIC_API_KEY absent from process; .env not loaded."
            return
        import anthropic
        client = anthropic.Anthropic(timeout=60, max_retries=2)
        models = list(client.models.list())
        report["available_models"] = [m.model_dump(mode="json") for m in models]
        if args.list_models:
            report["status"] = "models_listed_only"
            return
        if not args.model or args.model not in {m.id for m in models}:
            report["reason"] = "Choose CLAUDE_MODEL from the available account models first."
            return
        from cadastro_rag.pdm import load_catalog
        from cadastro_rag.pipeline import Pipeline
        from cadastro_rag.llm.anthropic_provider import AnthropicProvider
        data = PROJECT / "data"
        materials = [json.loads(line) for line in (data / "materials.jsonl").read_text(encoding="utf-8").splitlines()]
        pipeline = Pipeline(load_catalog(), materials, mode="textual", extractor="anthropic",
            llm=AnthropicProvider(args.model, max_output_tokens=args.max_output_tokens, timeout=args.timeout))
        requests = [] if args.skip_smoke else [json.loads((data / "example_request.json").read_text(encoding="utf-8"))]
        request_file = args.requests_file or data / "requests.jsonl"
        requests += [json.loads(line) for line in request_file.read_text(encoding="utf-8").splitlines()][:args.pilot]
        report["requests_sha256"] = hashlib.sha256(request_file.read_bytes()).hexdigest()
        report["smoke_in_this_run"] = not args.skip_smoke
        with (args.output_dir / "results.jsonl").open("x", encoding="utf-8") as out:
            for request in requests:
                result = pipeline.process(request)
                report["real_message_calls"] += int("llm_execution" in result)
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                if result["acao"] == "ERRO_EXECUCAO":
                    report["status"] = "failed"
                    return
        report["status"] = "executed_smoke_and_pilot"
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__)
    finally:
        (args.output_dir / "execution.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: report.get(k) for k in ("status", "model_requested", "real_message_calls", "reason", "error_type")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
