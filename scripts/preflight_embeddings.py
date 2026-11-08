"""Token lengths only: downloads tokenizers/configs, never embedding weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from cadastro_rag.experiments import manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, default=PROJECT / "handoff_claude_code/config/embedding_profiles.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--representation", choices=("full_document_v1", "pdm_chunks_chars_v1"), default="full_document_v1")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preflight output already exists.")
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    data = PROJECT / "data"
    from cadastro_rag.representation import pdm_representation
    pdm = [d["text"] for d in pdm_representation([json.loads(line) for line in
        (data / "pdm_documents.jsonl").read_text(encoding="utf-8").splitlines()], args.representation)]
    materials = [json.loads(line)["descricao_padronizada"] for line in (data / "materials.jsonl").read_text(encoding="utf-8").splitlines()]
    requests = [json.loads(line) for line in (data / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    queries = ["\n".join(str(r.get(k) or "") for k in ("texto", "anexo")) for r in requests]
    # Oversized requests are a pipeline-invalid group, not an embedding comparison.
    eligible = [q for q in queries if 0 < len(q) <= 50000]
    report = manifest(data, {"kind": "tokenizer_preflight", "profiles_file": str(args.profiles), "pdm_representation": args.representation}, "preflight")
    report.update(execution_kind="real_tokenizer_only_no_neural_inference", excluded_oversized_or_empty=len(queries)-len(eligible), profiles={})
    for profile in json.loads(args.profiles.read_text(encoding="utf-8"))["profiles"]:
        if not profile["enabled_in_initial_matrix"]:
            continue
        row = {"model": profile["model"], "revision": None, "status": "started"}
        try:
            if not args.allow_model_download:
                raise ValueError("Preflight requires explicit --allow-model-download to resolve revisions.")
            revision = HfApi().model_info(profile["model"], revision=profile["revision"]).sha
            row["revision"] = revision
            tokenizer = AutoTokenizer.from_pretrained(profile["model"], revision=revision, trust_remote_code=False)
            row["lengths"] = {}
            for corpus, docs in (("pdm", pdm), ("materials", materials)):
                for role, texts in (("document", docs), ("query", eligible)):
                    prefix = profile["document_prompt_override"] if role == "document" else profile["query_prefix_by_corpus"][corpus]
                    lengths = [len(ids) for ids in tokenizer([prefix + t for t in texts], truncation=False, padding=False)["input_ids"]]
                    limit = profile["documented_context_limit_tokens"]
                    row["lengths"][corpus + "/" + role] = {"lengths": lengths, "max": max(lengths), "limit_documented": limit,
                                                            "over_limit": sum(n > limit for n in lengths)}
            row["status"] = "overflow" if any(v["over_limit"] for v in row["lengths"].values()) else "passed"
        except Exception as exc:
            row.update(status="failed", error_type=type(exc).__name__)
        report["profiles"][profile["id"]] = row
        report["status"] = "in_progress" if len(report["profiles"]) < 3 else (
            "passed" if all(v["status"] == "passed" for v in report["profiles"].values()) else "blocked_for_comparison")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"profile": profile["id"], "status": row["status"]}), flush=True)


if __name__ == "__main__":
    main()
