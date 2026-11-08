"""Verify preserved inputs, frozen sources and absence of the local API key in outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from dotenv import dotenv_values

PROJECT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    kit = PROJECT / "handoff_claude_code"
    kit_changes = []
    kit_count = 0
    for line in (kit / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        kit_count += 1
        if sha256(kit / name) != digest:
            kit_changes.append(name)
    baseline = json.loads((PROJECT / "artifacts/runs/final-verification.json").read_text(encoding="utf-8"))
    dataset_changes = [name for name, digest in baseline["dataset_sha256"].items()
                       if sha256(PROJECT / "data" / name) != digest]
    history = PROJECT / "artifacts/history/v1-delivered"
    historical_files = [p for p in history.rglob("*") if p.is_file()]
    artifact_changes = [str(p.relative_to(history)) for p in historical_files
                        if sha256(p) != sha256(PROJECT / "artifacts" / p.relative_to(history))]
    snapshot_counts = {}
    snapshot_changes = []
    for snapshot in (PROJECT / "artifacts/runs").glob("continuation-*-source"):
        manifest = json.loads((snapshot / "snapshot.json").read_text(encoding="utf-8"))
        files = manifest.get("files", manifest.get("source_files"))
        if not isinstance(files, dict) or not files:
            raise ValueError("Unrecognized frozen-source manifest; verification stopped.")
        snapshot_counts[snapshot.name] = len(files)
        snapshot_changes.extend(str(snapshot / name) for name, digest in files.items()
                                if sha256(snapshot / name) != digest)
    secret = dotenv_values(args.env_file, interpolate=False).get("ANTHROPIC_API_KEY")
    if not secret:
        raise ValueError("An API key is required for the exact-secret output scan.")
    needles = [secret.encode(encoding) for encoding in ("utf-8", "utf-16-le", "utf-16-be")]
    scanned = 0
    secret_files = []
    for directory in ("src", "scripts", "tests", "config", "docs", "artifacts"):
        for path in (PROJECT / directory).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".json", ".jsonl", ".md", ".toml", ".log", ".txt"}:
                scanned += 1
                content = path.read_bytes()
                if any(needle in content for needle in needles):
                    secret_files.append(str(path.relative_to(PROJECT)))
    ignored = subprocess.run(["git", "check-ignore", "--quiet", str(args.env_file.resolve())],
                             cwd=PROJECT, capture_output=True).returncode == 0
    report = {"kit_files_verified": kit_count, "kit_changes": kit_changes,
              "dataset_files_verified": len(baseline["dataset_sha256"]), "dataset_changes": dataset_changes,
              "historical_artifacts_verified": len(historical_files), "historical_artifact_changes": artifact_changes,
              "snapshot_files_verified": snapshot_counts, "snapshot_changes": snapshot_changes,
              "files_scanned": scanned, "secret_occurrences": len(secret_files),
              "secret_file_names": secret_files, "env_ignored_by_git": ignored}
    report["passed"] = not any((kit_changes, dataset_changes, artifact_changes, snapshot_changes, secret_files)) and ignored
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=True))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
