"""Explicit consumer for the handoff's proposed profiles and experiment plan."""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import logging
import platform
from pathlib import Path
import subprocess
from threading import Event, Thread
from datetime import datetime, timezone

from .embeddings import EmbeddingProvider

logger = logging.getLogger(__name__)

DATASET_FILENAMES = frozenset({
    "coverage.json", "example_new_request.json", "example_request.json", "expected.jsonl",
    "fixtures.json", "materials.csv", "materials.jsonl", "pdm_catalog.json",
    "pdm_documents.jsonl", "pdm_source.json", "requests.jsonl",
})


class MemorySampler:
    """Observed process RSS sampled every 100 ms; not a hardware capacity estimate."""
    def __init__(self):
        self.stop_event = Event()
        self.peak = 0
        self.samples = 0
        self.thread = Thread(target=self._sample, daemon=True)

    def _sample(self):
        import psutil
        process = psutil.Process()
        while not self.stop_event.is_set():
            self.peak = max(self.peak, process.memory_info().rss)
            self.samples += 1
            self.stop_event.wait(0.1)

    def start(self):
        self.thread.start()

    def finish(self):
        self.stop_event.set()
        self.thread.join()
        return {"peak_rss_bytes_observed": self.peak, "sampling_interval_ms": 100, "samples": self.samples,
                "vram_bytes_observed": None, "vram_note": "Not sampled; CPU experiments do not allocate CUDA tensors."}


def load_experiment(config_file: Path, profile_id: str, *, allow_download=False,
                    device: str | None = None, batch_size: int | None = None) -> tuple[dict, dict, dict]:
    plan = json.loads(config_file.read_text(encoding="utf-8"))
    profiles_path = config_file.with_name("embedding_profiles.json")
    profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
    retrieval = plan["retrieval"]
    # Changing these controls defines a new experiment; reject unsupported ones
    # rather than claiming to have run the design specification unchanged.
    if (retrieval["ranking_k"] != 10 or retrieval["similarity"] != "exact_cosine" or
        retrieval["gold_class_filter"] or retrieval["identity_resolver_in_retrieval_metric"] or
        retrieval["exclude_blocked_or_obsolete"] or set(retrieval["corpora"]) != {"pdm", "materials"}):
        raise ValueError("Unsupported retrieval protocol; expected global k=10 cosine, both corpora and all statuses.")
    rrf = retrieval["rrf"]
    shared = {"rrf_k": rrf["constant"], "candidate_pool_size": rrf["candidate_pool_per_source"],
              "rrf_weights": rrf["weights"], "lazy": True}
    resolved = {"plan": copy.deepcopy(plan), "profile_id": profile_id,
                "config_sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
                "profiles_sha256": hashlib.sha256(profiles_path.read_bytes()).hexdigest(),
                "adaptations": ["A runs independently; B requires fixed-context reviewed data; C has no automatic finalist selection.",
                                "Profiles are consumed without modifying the original proposal files.",
                                "device/batch/overflow policies are effective runtime settings, not documented context limits."]}
    if profile_id in ("bm25", "lsa"):
        resolved["profile"] = {"backend": "lsa", "neural": False}
        return resolved, {"semantic_backend": "lsa", **shared}, {}
    profile = next((p for p in profiles["profiles"] if p["id"] == profile_id), None)
    if profile is None or profile["backend"] != "sentence_transformers":
        raise ValueError("Select bge_m3, qwen3_06b or e5_large_instruct; Voyage is not implemented.")
    if (not profile["normalize_l2"] or profile["trust_remote_code"] or
        profile["query_prompt_policy"] != "explicit_once" or
        profile["overflow_policy"] != "detect_and_report_failure_until_common_representation_is_defined"):
        raise ValueError("Unsupported profile policies; refusing to silently ignore configuration.")
    profile = copy.deepcopy(profile)
    if device:
        profile["device"] = device
    if batch_size is not None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        profile["batch_size_initial"] = batch_size
    provider = EmbeddingProvider(model=profile["model"], revision=profile["revision"],
        device=profile["device"], batch_size=profile["batch_size_initial"],
        local_files_only=not allow_download, embedding_dimensions=profile["embedding_dimensions"],
        max_length=profile.get("experiment_max_length"),
        precision=None if profile["precision"] == "record_actual_do_not_assume" else profile["precision"])
    options = {**shared, "semantic_backend": profile["backend"], "model": profile["model"],
               "revision": profile["revision"], "provider": provider,
               "embedding_dimensions": profile["embedding_dimensions"],
               "device": profile["device"], "batch_size": profile["batch_size_initial"],
               "local_files_only": not allow_download,
               "document_prefix": profile["document_prompt_override"],
               "query_prefix": profile["query_prefix_by_corpus"]["materials"]}
    pdm_options = {"query_prefix": profile["query_prefix_by_corpus"]["pdm"]}
    resolved.update(profile=profile, allow_model_download=allow_download)
    return resolved, options, pdm_options


def manifest(data_dir: Path, resolved: dict, run_id: str) -> dict:
    versions = {}
    for package in ("numpy", "scipy", "scikit-learn", "sentence-transformers", "transformers", "torch", "anthropic", "jsonschema"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            logger.debug("Optional package metadata unavailable: package=%s", package)
            versions[package] = None
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    sources = Path(__file__).resolve().parent
    scripts = sources.parents[1] / "scripts"
    return {"run_id": run_id, "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "source_sha256": {str(p.relative_to(sources)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(sources.rglob("*")) if p.suffix in (".py", ".json")},
            "script_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(scripts.glob("*.py"))},
            "dataset_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(data_dir.iterdir())
                               if p.name in DATASET_FILENAMES and p.is_file()},
            "versions": versions, "hardware": {"platform": platform.platform(), "python": platform.python_version(),
                                                "processor": platform.processor()},
            "resolved_config": resolved, "cost": None,
            "cost_note": "No API cost inferred; no dated price table supplied.", "status": "started"}
