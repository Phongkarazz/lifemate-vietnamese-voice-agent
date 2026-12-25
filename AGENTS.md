# lifemate-vietnamese-voice-agent — AI Agent Engineering & Security Contract

> Managed by `project-pro` (`.agents/project-profile.json`). Rules carry enforcement tags: `[type]`, `[lint]`, `[check]`, `[prose]`.

## 1. Architectural Profile
- **Product Category**: Offline Vietnamese Voice-to-Action Agent (`< 6B` SLM) + Interactive Streamlit Workbench (`web-app`)
- **Stack**: Python (`src/` core runtime, `demo/` sandbox & audit facade, `ui/` Streamlit workbench, `inference/` offline runners, `training/` SFT/GRPO scripts)
- **Architecture**: `lightweight` 3-layer modular (`ui -> demo -> src`; `inference -> src`; `training -> src`)
- **Enabled Capabilities**: `solid-dry`, `arch-lint`, `testing-ci`
- **Branch Contract**: `main` holds the full offline GPU `requirements.txt`; `deploy-streamlit` differs from `main` strictly by `requirements.txt` matching `requirements-streamlit.txt`.

## 2. Canonical Commands
- **Compile Check**: `python3 -m compileall app.py src demo ui`
- **Run All Tests**: `python3 -m unittest discover -s tests -v`
- **Run Single Test**: `python3 -m unittest tests/test_<name>.py`
- **Core Layer Gates (LOC <= 450 & Import Boundaries)**: `python3 scripts/check_core_gates.py`
- **Lint & Import Contracts (CI)**: `ruff check app.py src/ ui/ demo/ && lint-imports`
- **Local Workbench Smoke Test**: `streamlit run app.py --server.headless true`

## 3. Layer & Module Dependency Rules
- `[check]` **`src/` (Core Runtime)**: Must NEVER import `demo`, `ui`, `training`, or `inference`. Must stay offline-capable and `< 6B` Docker-submission compatible.
- `[check]` **`demo/` (Sandbox & Audit Layer)**: May import `src`; must NEVER import `ui`, `training`, or `inference`.
- `[check]` **`ui/` (Streamlit Presentation Layer)**: May import `demo` and `src`; must NEVER import `training` or `inference`.
- `[check]` **Facade Compatibility**: Keep thin re-export facades at `demo/scenarios.py`, `src/guardrail.py`, `src/agent.py`, `src/asr.py`, and `src/asr_fallback.py` so `predict.py`, Docker scripts, notebooks, and tests remain backward compatible.

## 4. Coding Standards Checklist
1. `[lint]` **File Split**: 1 primary responsibility per file (`> 300 LOC` WARN, `> 450 LOC` FAIL). Hard-enforced immediately on `app.py`, `src/`, `ui/`, and `demo/`. (`training/`, `scripts/benchmarks/`, and large legacy test files are scheduled for Phase 3.)
2. `[type]` **Purity & Modularity**: Keep CSS in `ui/assets/base.css` and `ui/assets/components.css`; isolate pure schema inspection, parsing, and stateful tracking.
3. `[lint]` **Security & Dataset Hygiene**: Zero hardcoded secrets; never commit competition datasets (raw splits, audio `.wav`, or submission `.jsonl` listed in `.gitignore`); never bypass Git hooks with `--no-verify`.
4. `[check]` **Verification**: Run `python3 scripts/check_core_gates.py` and `python3 -m unittest discover -s tests -v` before committing.

## 5. Scoped Rules & Docs (Read on Demand)
- Map & Lessons: [`.agents/CODEBASE_MAP.md`](./.agents/CODEBASE_MAP.md) | [`.agents/memory/lessons.md`](./.agents/memory/lessons.md)
- Rules: [`execution`](./.agents/rules/execution-harness.md) | [`security`](./.agents/rules/security-gate.md) | [`domain`](./.agents/rules/domain-layer.md) | [`data`](./.agents/rules/data-layer.md) | [`presentation`](./.agents/rules/presentation-layer.md) | [`category`](./.agents/rules/product-category.md)
- ADR: [`docs/architecture/ADR-0001-architecture.md`](./docs/architecture/ADR-0001-architecture.md)
- Product & Case Study: [`docs/PRODUCT_SPEC.md`](./docs/PRODUCT_SPEC.md) | [`docs/ARCHITECTURE_CASE_STUDY.md`](./docs/ARCHITECTURE_CASE_STUDY.md)
