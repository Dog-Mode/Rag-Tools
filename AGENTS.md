# Rag-Tools

## Owner
Yuri. This repository now hosts the validated Rag-Test MVP and its evaluation contracts.

## Responsibility
Local experimental PDM/material retrieval and a synthetic registration pipeline. BM25,
local neural embeddings and RRF retrieve candidates; deterministic rules verify evidence,
identity and material status. Native Anthropic interpretation remains a proposal checked
by code. No ERP writes or production master-data ownership. Integration with the owning
services and their published contracts remains pending.

## Stack
Python 3.12, uv, setuptools, NumPy, SciPy, scikit-learn, jsonschema, psutil,
python-dotenv; optional Anthropic SDK and Sentence Transformers on CPU.

## Commands
- Install: `uv sync --locked --extra claude`
- Neural installation: `uv sync --locked --extra claude --extra neural`
- Test: `uv run --no-sync python -m unittest discover -s tests -v`
- Acceptance: `uv run --no-sync python -m unittest discover -s handoff_claude_code/tests_to_add -v`
- CLI: `uv run --no-sync cadastro-rag --help`
- Local demo: `uv run --no-sync python run.py process --request-file data/example_request.json --mode textual`
- Claude: add `--extractor anthropic --env-file .env`; model and key come from the explicit local configuration.
- Evaluation: `uv run --no-sync python scripts/evaluate.py --pipeline-modes textual,semantic,hybrid`

## Conventions
Python defaults from the parent harness. Portuguese comments/docstrings and user messages;
English identifiers. Tests use stdlib unittest; no formatter/linter configured. Explicit exceptions
at the CLI boundary, no secrets or source contents in logs. No copying the prior worker experiment.
Preserve the imported MVP behavior during migration; unrelated style refactors are separate work.

## Contracts
Trusted local CLI only; no public HTTP contract or cross-service integration is claimed.
`handoff_claude_code/` contains the original proposed contracts, while `config/` contains
explicit experiment adaptations. See `docs/migration.md` and `docs/continuation_results.md`.

## Data
`data/` contains the preserved synthetic snapshot and gold labels locally; `artifacts/`
contains preserved historical results and new uniquely identified runs. Both are ignored
generated directories and are excluded from commits. Never regenerate gold labels to
improve metrics. SQLite is local simulation only. No runtime access to another service DB.
Local `.env` must be loaded explicitly and never committed. The original Rag-Test workspace
and the backup of the previous Rag-Tools implementation are retained locally under
`artifacts/archived-rag-test/`; the retired workspace no longer lives under `services/Rag-Test`.
