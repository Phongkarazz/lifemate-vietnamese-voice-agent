# ADR-0001: Modular 3-Layer Architecture, Core LOC Caps & CI Quality Gates

- **Date**: 2026-12-25 | **Status**: Accepted | **Project**: `lifemate-vietnamese-voice-agent` | **Stack**: Python (`src/` offline runtime + Streamlit workbench)

## Context
The repository serves two distinct targets from one clean codebase:
1. **Offline `< 6B` Docker Submission (`predict.py` + `src/` + `inference/`)** — must remain deterministic, offline-capable, and free of UI dependencies.
2. **Interactive Portfolio Workbench (`app.py` + `ui/` + `demo/`)** — deployed on Streamlit Cloud via `deploy-streamlit` (`requirements.txt` synced from `requirements-streamlit.txt`).

Prior to Phase 1–2, six core files (`demo/scenarios.py`, `src/agent.py`, `src/asr_fallback.py`, `src/guardrail.py`, `ui/styles.py`, `src/asr.py`) exceeded 450 LOC (up to 1,420 LOC), and no automated layer-boundary check or GitHub Actions CI existed.

## Decision
1. **Lightweight Modular 3-Layer Architecture (`ui -> demo -> src`)**:
   - `src/` is the decoupled core runtime and must NEVER import `demo`, `ui`, `training`, or `inference`.
   - `demo/` handles sandbox environments, Vietnamese NLP demo analysis, audit suites, and workbench orchestration; it must NEVER import `ui`, `training`, or `inference`.
   - `ui/` handles Streamlit rendering and styling (`ui/assets/theme.css`); it must NEVER import `training` or `inference`.
2. **Backward-Compatible Thin Facades**:
   - Split core god-files into single-responsibility modules (`<= 450 LOC`) while preserving thin re-export facades at `demo/scenarios.py`, `src/guardrail.py`, `src/agent.py`, `src/asr.py`, and `src/asr_fallback.py`.
   - Zero breaking changes to `predict.py`, `Dockerfile`, notebooks, or existing test imports.
3. **Automated Quality & Security Gates**:
   - Enforce `ruff check`, `lint-imports` (`.importlinter`), `scripts/check_core_gates.py` (AST layer check + `<= 450 LOC` cap on core layers), and `python3 -m unittest discover -s tests` in `.github/workflows/ci.yml`.
   - Install local `.githooks/` (`pre-commit`, `commit-msg`, `pre-push`) via `project-pro`.
   - Defer `training/`, `scripts/benchmarks/`, and `tests/test_schema_guardrails.py` splitting to Phase 3 so CI stays green immediately for Phase 1–2.

### Enabled Capabilities
- `solid-dry`
- `arch-lint`
- `testing-ci`
