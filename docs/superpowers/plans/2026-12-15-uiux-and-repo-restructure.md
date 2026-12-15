# LifeMate UI/UX Optimization, Vibe-Coding Purge & Repository Restructure Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the live Streamlit Workbench (`https://lifemate-vietnamese-voice-agent.streamlit.app/`) to WCAG-compliant Swiss-daylight polish, eliminate all remaining vibe-coding/internal-version terms across code, filenames, and docs, and restructure the GitHub repository (`Phongkarazz/lifemate-vietnamese-voice-agent`) from 28 cluttered root entries down to a clean, Docker-conformant layout.

**Architecture:** Split the 1,090-line `app.py` monolith into a thin entrypoint plus a modular `ui/` package (`styles.py`, `components.py`, `views.py`) backed by domain-clean `demo/scenarios.py`. Group standalone training and batch-inference scripts into `training/` and `inference/`, move loose root markdown docs into `docs/`, and keep Docker/ZAC contract files (`Dockerfile`, `predict.py`, `predict.sh`, `entrypoint.sh`, `start_jupyter.sh`, `predict_notebook.ipynb`, `saved_models/`) intact at repo root.

**Tech Stack:** Python 3.11+, Streamlit (`>=1.45.0`), Plotly (`>=5.18.0`), pandas, scikit-learn, unittest, Docker (`nvidia/cuda:13.2.0-devel-ubuntu22.04`).

**Spec:** [`product.specifics.md`](../../../product.specifics.md) (moved to `docs/PRODUCT_SPEC.md` in Task 3), Vương Quang Khải's product principles (`https://zalo.me/vi/founder`), and `ui-ux-pro-max` Minimalism & Swiss Style / WCAG 2.2 AA guidelines.

## Global Constraints

- Offline `< 6B` budget (`Qwen/Qwen3-4B` + `faster-whisper-large-v3-turbo-ct2` ≈ `4.8B`), `--network none`, `temperature = 0.0`, and zero competition data (`train/`, `public_test/`, `private_test/`, `.wav`, `.jsonl`) in git.
- Unified daylight tokens across `.streamlit/config.toml` and `ui/styles.py`: canvas `#FFFFFF`, subtle `#F8FAFC`, ink `#0F172A`, secondary ink `#475569`, muted `#64748B`, accent `#0068FF`. Zero inline raw hex literals in component markup.
- Accessibility floor: minimum `4.5:1` text contrast, visible `2px` `:focus-visible` rings, `cursor: pointer` on interactive controls, `>= 44px` touch targets with `>= 8px` gap on mobile (`< 640px`), `>= 12.5px` (`0.78rem`) minimum text size, `prefers-reduced-motion: reduce`, SVG icons (no decorative Unicode dots or emojis), and non-color-only chart encoding.
- Zero vibe-coding or internal draft labels in UI, filenames, public symbols, or docs: ban `Control Tower`, `chaos_matrix`, `Lá chắn V9`, `Bảo vệ V9`, `Phân tích trực tiếp V9`, `>v9.0<`, `v9_suite`, `v9_handling`, `v9col`, `v8_food_menu_dependency`, `V8 Guardrail`, `V9 Guardrail`, `guardrail_v9`, `(không tham số)`, `lm-delta`, `lm-rail-status`. Preserve historical `V6` / `V7` labels strictly where referencing competition leaderboard/training checkpoints.
- `main` branch must keep full GPU `requirements.txt` and pass `test_docker_submission.py`; `deploy-streamlit` branch must differ from `main` strictly by `requirements.txt` matching `requirements-streamlit.txt`.
- Clean conventional commit messages only (never write `"remove vibe-coding"` in git commit messages, because GitHub displays recent commit subjects directly on the repository front page).

## Review Focus

1. **Empty composer submit:** Clicking `Gửi lệnh` with blank or whitespace-only text must show a brief Vietnamese helper warning and preserve the current conversation state instead of silently failing or resetting.
2. **Streamlit Cloud hot-reload / cold-start:** Moving modules into `ui/` and renaming symbols in `demo/scenarios.py` must not cause stale import `KeyError`s or `ModuleNotFoundError` when `app.py` runs from `/mount/src/lifemate-vietnamese-voice-agent`.
3. **Color-blind chart & audit legibility:** In Tab 3 (`V7 SFT Loss Curve`), `Train Loss` and `Validation Loss` must be distinguishable via dash pattern and marker shape without color; in Tab 2, pass status must use an SVG checkmark icon plus text (`Đạt`), not a colored dot alone.
4. **Docker submission conformance after moving training scripts:** Moving `train_sft.py`, `train_grpo_rlvr.py`, `merge_whisper_lora.py`, and `evaluate.py` into `training/` must keep `Dockerfile` populating `/code/training_code/` and keep `scripts/prepare_saved_models.py` and `tests/test_docker_submission.py` passing.
5. **Broken relative links after repo restructure:** Every relative markdown link in `README.md` and `docs/*.md` (including `training/notebooks/Train_Qwen3_4B_ZAIC2026_V7_L4_Max.ipynb`, `docs/DOCKER_HANDOFF.md`, `scripts/benchmarks/benchmark_schema_guardrails.py`) must resolve to an existing tracked file.

---

### Task 1: Purge Vibe-Coding & Internal Version Labels (Backend, Benchmarks, Tests, Docs)

**Files:**
- Rename: `scripts/benchmarks/benchmark_v9_suite.py` -> `scripts/benchmarks/benchmark_schema_guardrails.py`
- Rename: `tests/test_v9_schema_guardrails.py` -> `tests/test_schema_guardrails.py`
- Rename: `tests/test_v7_portfolio_regressions.py` -> `tests/test_execution_regressions.py`
- Rename: `tests/test_streamlit_mvp.py` -> `tests/test_workbench_ui.py`
- Delete: `docs/V8_RESEARCH_ROADMAP.md`
- Modify: `demo/scenarios.py`
- Modify: `src/guardrail.py`
- Modify: `product.specifics.md` (moved to `docs/PRODUCT_SPEC.md` in Task 3)

**Interfaces:**
- Produces in `scripts/benchmarks/benchmark_schema_guardrails.py`:
  - `run_schema_benchmark_summary() -> dict[str, Any]`
  - `format_markdown_table(summary: dict[str, Any]) -> str` (heading: `### LifeMate Schema-First CPU Benchmark (100% Synthetic Suite)`, column header: `Schema-First`)
- Produces in `demo/scenarios.py`:
  - `SCENARIO_CATALOG` keys: `"fintech_bill_fallback"`, `"food_menu_dependency"`, `"spoken_id_read_before_write"`, `"conditional_weather_guard"`
  - `run_safety_audit_matrix() -> list[dict[str, Any]]` (replaces `run_fintech_chaos_matrix`, dict key `"Schema-First"` instead of `"V9 Guardrail"`)
  - `get_benchmark_comparison_rows() -> list[dict[str, Any]]` (replaces `get_v9_evolution_rows`)
  - `run_audit_suite_vi() -> dict[str, Any]` (row key `"handling"` instead of `"v9_handling"`)

- [ ] **Step 1: Write failing regression tests in `tests/test_workbench_ui.py` (after renaming)**

```python
def test_zero_vibe_coding_or_legacy_version_terms_in_backend_and_benchmark(self) -> None:
    from demo.scenarios import (
        SCENARIO_CATALOG,
        get_benchmark_comparison_rows,
        run_audit_suite_vi,
        run_safety_audit_matrix,
    )
    from scripts.benchmarks.benchmark_schema_guardrails import (
        format_markdown_table,
        run_schema_benchmark_summary,
    )

    self.assertIn("food_menu_dependency", SCENARIO_CATALOG)
    self.assertNotIn("v8_food_menu_dependency", SCENARIO_CATALOG)

    matrix = run_safety_audit_matrix()
    self.assertEqual(len(matrix), 7)
    self.assertTrue(all("Schema-First" in row and "V9 Guardrail" not in row for row in matrix))

    audit = run_audit_suite_vi()
    self.assertTrue(all("handling" in row and "v9_handling" not in row for row in audit["rows"]))

    rows = get_benchmark_comparison_rows()
    self.assertIn("Kiến trúc Schema-First", rows[0])

    md = format_markdown_table(run_schema_benchmark_summary())
    self.assertNotIn("V9", md)
    self.assertIn("Schema-First", md)

    scenarios_src = (ROOT / "demo" / "scenarios.py").read_text(encoding="utf-8")
    for banned in ("Control Tower", "chaos_matrix", "V8 Guardrail", "V9 Guardrail", "v9_handling"):
        self.assertNotIn(banned, scenarios_src)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_workbench_ui.py -v`
Expected: FAIL with `ModuleNotFoundError` / `ImportError` for renamed benchmark and scenario symbols.

- [ ] **Step 3: Rename files and clean symbols across `scripts/`, `demo/`, `src/`, `tests/`, `docs/`**

1. `git mv scripts/benchmarks/benchmark_v9_suite.py scripts/benchmarks/benchmark_schema_guardrails.py`
   - Rename `run_v9_benchmark_summary` -> `run_schema_benchmark_summary`, update docstring/heading/column headers to `Schema-First` (removing `V9`), and change test utterance `"Kiểm thử an toàn V9"` -> `"Kiểm thử an toàn Schema-First"`.
2. `git mv tests/test_v9_schema_guardrails.py tests/test_schema_guardrails.py`, `git mv tests/test_v7_portfolio_regressions.py tests/test_execution_regressions.py`, `git mv tests/test_streamlit_mvp.py tests/test_workbench_ui.py`.
   - Update imports in `tests/test_schema_guardrails.py` (`from scripts.benchmarks.benchmark_schema_guardrails import format_markdown_table, run_schema_benchmark_summary`) and rename class `TestV9SchemaGuardrails` -> `TestSchemaGuardrails`, `TestV7PortfolioRegressions` -> `TestExecutionRegressions`, `TestStreamlitMVPBackend` -> `TestWorkbenchUI`.
3. Update `demo/scenarios.py`:
   - Replace module docstring (`LifeMate Control Tower` -> `LifeMate Workbench`).
   - Rename scenario key `v8_food_menu_dependency` -> `food_menu_dependency`, strip `"V8 Dependency Gate"`, `"V8 Guardrail"`, `"V7 Anti-Hallucination"` titles/tags to domain-descriptive names (`"Menu Read Prerequisite"`, `"Execution Guard"`, `"Read-Before-Write"`).
   - Rename `run_fintech_chaos_matrix` -> `run_safety_audit_matrix` (key `"Schema-First"`), `get_v9_evolution_rows` -> `get_benchmark_comparison_rows`, and `"v9_handling"` -> `"handling"`.
4. Update `src/guardrail.py` docstrings (lines 1 and 473): replace `(V9 Schema-First)` with `(Schema-First)`.
5. Delete `docs/V8_RESEARCH_ROADMAP.md` (`git rm docs/V8_RESEARCH_ROADMAP.md`).
6. Clean `product.specifics.md`: replace `"vibe-coding" copy` and `V9 slogans` with neutral product terms (`promotional slogans, version pills, or internal draft tags`) and update benchmark path reference to `scripts/benchmarks/benchmark_schema_guardrails.py`.
7. Update `app.py` temporarily for the renamed imports (`get_benchmark_comparison_rows`, `food_menu_dependency`, `row["handling"]`) so the test suite stays green at the end of Task 1.

- [ ] **Step 4: Run full test suite and benchmark to verify pass**

Run: `python3 -m unittest discover -s tests -v && python3 scripts/benchmarks/benchmark_schema_guardrails.py`
Expected: All 55+ tests PASS (`OK`, 1 skipped PyTorch test) and benchmark table prints with zero `V9` occurrences.

- [ ] **Step 5: Commit**

```bash
git add -A scripts/benchmarks/ tests/ demo/scenarios.py src/guardrail.py docs/ product.specifics.md app.py
git commit -m "refactor(naming): standardize schema-first module, benchmark, and scenario identifiers"
```

---

### Task 2: Modularize `app.py` into `ui/` & Implement `ui-ux-pro-max` Polish

**Files:**
- Create: `ui/__init__.py`
- Create: `ui/styles.py`
- Create: `ui/components.py`
- Create: `ui/views.py`
- Modify: `app.py` (reduce to `< 90`-line entrypoint)
- Modify: `.streamlit/config.toml`
- Modify: `requirements-streamlit.txt`
- Test: `tests/test_workbench_ui.py`

**Interfaces:**
- Consumes from `demo/scenarios.py`: `SCENARIO_CATALOG`, `SCORE_PROGRESSION`, `V7_LOSS_CURVE`, `V6_BEST_VAL_LOSS`, `L4_PEAK_CHUNKED_VRAM_GIB`, `L4_TOTAL_VRAM_GIB`, `PRIVATE_BENCHMARK_METRICS`, `get_architecture_layers_vi`, `get_benchmark_comparison_rows`, `run_audit_suite_vi`, `run_workbench_turn`.
- Produces in `ui/styles.py`: `inject_design_system() -> None`
- Produces in `ui/components.py`:
  - `render_top_bar(case_study_url: str, github_url: str) -> str`
  - `render_chat_panel(turn_res: dict[str, Any]) -> str`
  - `render_state_card(state_rows: list[dict[str, str]]) -> str`
  - `render_execution_rail(steps: list[dict[str, Any]]) -> str`
  - `render_audit_table(rows: list[dict[str, Any]]) -> str`
  - `render_benchmark_table(rows: list[dict[str, Any]]) -> str`
  - `render_architecture_table(layers: list[dict[str, str]], case_study_url: str) -> str`
  - `build_public_progression_chart() -> go.Figure`
  - `build_loss_convergence_chart() -> go.Figure`
- Produces in `ui/views.py`:
  - `init_workbench_state() -> None`
  - `render_experience_tab() -> None`
  - `render_safety_audit_tab() -> None`
  - `render_telemetry_tab() -> None`

- [ ] **Step 1: Write failing tests in `tests/test_workbench_ui.py` for modular `ui/` & `ui-ux-pro-max` requirements**

```python
def test_modular_ui_accessibility_and_zero_raw_hex_in_components(self) -> None:
    from ui.components import (
        build_loss_convergence_chart,
        build_public_progression_chart,
        render_audit_table,
    )
    from ui.styles import DESIGN_SYSTEM_CSS

    # Entrypoint stays lean
    app_lines = (ROOT / "app.py").read_text(encoding="utf-8").splitlines()
    self.assertLessEqual(len(app_lines), 90)

    # CSS tokens & WCAG / mobile ergonomic rules
    for required in (
        "--bg-subtle: #F8FAFC",
        "cursor: pointer",
        "scroll-padding-top",
        "min-height: 44px",
        "prefers-reduced-motion",
        ":focus-visible",
        "overflow-x: auto",
        ".lm-col-highlight",
    ):
        self.assertIn(required, DESIGN_SYSTEM_CSS)
    self.assertNotIn(".v9col", DESIGN_SYSTEM_CSS)

    # SVG checkmark instead of Unicode bullet in audit table
    audit_html = render_audit_table(
        [{"title": "Test", "code_ref": "Guard", "risk": "R", "handling": "H", "safe": True}]
    )
    self.assertIn("<svg", audit_html)
    self.assertNotIn("●", audit_html)

    # Non-color-only chart encoding + locked zoom
    loss_fig = build_loss_convergence_chart()
    self.assertEqual(loss_fig.data[0].line.dash, "dash")
    self.assertEqual(loss_fig.data[0].marker.symbol, "circle-open")
    self.assertEqual(loss_fig.data[1].marker.symbol, "circle")
    self.assertTrue(loss_fig.layout.xaxis.fixedrange)
    self.assertTrue(loss_fig.layout.yaxis.fixedrange)

    prog_fig = build_public_progression_chart()
    self.assertTrue(prog_fig.layout.xaxis.fixedrange)

    # Zero deprecated use_container_width in app.py or ui/views.py
    for p in (ROOT / "app.py", ROOT / "ui" / "views.py"):
        src = p.read_text(encoding="utf-8")
        self.assertNotIn("use_container_width", src)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_workbench_ui.py::TestWorkbenchUI::test_modular_ui_accessibility_and_zero_raw_hex_in_components -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ui'`.

- [ ] **Step 3: Implement `ui/styles.py`, `ui/components.py`, `ui/views.py`, thin `app.py`, and update `requirements-streamlit.txt`**

1. Create `ui/__init__.py` (empty package marker).
2. Create `ui/styles.py`:
   - Define `DESIGN_SYSTEM_CSS` with complete semantic CSS custom properties (`--bg-canvas: #FFFFFF`, `--bg-subtle: #F8FAFC`, `--bg-highlight: #F5F9FF`, `--bg-err-surface: #FFF8F8`, `--ink: #0F172A`, `--ink-2: #475569`, `--ink-3: #64748B`, `--accent: #0068FF`, `--accent-hover: #0056D6`, `--accent-soft: #EFF6FF`, `--accent-border: #93C5FD`, `--ok: #059669`, `--ok-soft: #ECFDF5`, `--warn: #D97706`, `--warn-ink: #B45309`, `--warn-soft: #FFFBEB`, `--err: #DC2626`, `--err-soft: #FEF2F2`).
   - Add `html { scroll-padding-top: 24px; }`, `cursor: pointer` on interactive controls/links/tabs, `:focus-visible` (`2px solid var(--accent)`, `outline-offset: 2px`), body chat font `0.94rem` (`line-height: 1.55`), minimum label size `0.78rem`, `150ms cubic-bezier(0.16, 1, 0.3, 1)` subtle entrance motion, `@media (prefers-reduced-motion: reduce)`, `.lm-col-highlight` (replacing `.v9col`), `.lm-composer-help`, `.lm-composer-empty-warn`, and `@media (max-width: 640px)` touch targets (`min-height: 44px`, `gap: 8px`) + horizontal scroll affordance on `.lm-table-wrap`.
3. Create `ui/components.py`:
   - Implement all pure HTML/SVG component builders using semantic CSS classes (zero inline `style="color:#..."` raw hex literals).
   - Replace `● Đạt` with a `12×12` inline `<svg aria-hidden="true">` checkmark icon inside `.lm-status-pill`.
   - Add descriptive `aria-label` attributes on top-bar external links (`Case Study`, `GitHub`).
   - Implement `build_public_progression_chart()` and `build_loss_convergence_chart()` with `fixedrange=True`, Vietnamese `hovertemplate`, and non-color-only encoding (`Train Loss`: `dash="dash"`, `symbol="circle-open"`; `Validation Loss`: solid line, `symbol="circle"`).
4. Create `ui/views.py`:
   - Implement `init_workbench_state()`, `_apply_preset_chip(sid)`, `_submit_composer()` (sets `st.session_state["composer_empty_notice"] = True` when user clicks `Gửi lệnh` on empty input while preserving the active conversation), and the 3 tab views using `width="stretch"` (zero `use_container_width`).
   - Add concise helper text under the composer: `"Hỗ trợ số tiền bằng chữ (hai triệu rưỡi) và mốc giờ tương đối (sáu rưỡi ngày mai)."`
5. Rewrite `app.py` (`<= 90` lines): page config, `importlib.reload` safety guard for hot-reloads, `inject_design_system()`, `init_workbench_state()`, top bar, and the 3 `st.tabs` dispatching to `ui.views`.
6. Update `requirements-streamlit.txt` floor to `streamlit>=1.45.0` (supporting `width="stretch"`).

- [ ] **Step 4: Run unit tests to verify pass**

Run: `python3 -m py_compile app.py ui/styles.py ui/components.py ui/views.py demo/scenarios.py && python3 -m unittest discover -s tests -v`
Expected: PASS (0 errors).

- [ ] **Step 5: Commit**

```bash
git add app.py ui/ .streamlit/config.toml requirements-streamlit.txt tests/test_workbench_ui.py
git commit -m "refactor(ui): modularize workbench into ui package and apply accessibility polish"
```

---

### Task 3: Restructure Repository Tree & Preserve Docker Conformance

**Files:**
- Move: `train_sft.py`, `train_grpo_rlvr.py`, `merge_whisper_lora.py`, `evaluate.py`, `training_code/README.md` -> `training/`
- Move: `run_infer.py`, `run_infer_batched.py`, `run_infer_best_of_n.py` -> `inference/`
- Restore & Move: `notebooks/Train_Qwen3_4B_ZAIC2026_L4_Max.ipynb`, `notebooks/Train_Qwen3_4B_ZAIC2026_V7_L4_Max.ipynb`, `notebooks/V7_Infer_Colab.ipynb` -> `training/notebooks/`
- Move: `HANDOFF_DOCKER.md` -> `docs/DOCKER_HANDOFF.md`
- Move: `product.specifics.md` -> `docs/PRODUCT_SPEC.md`
- Delete empty placeholder dirs: `submissions/.gitkeep`, `training_code/` (after moving `README.md`), `notebooks/` (after moving restored notebooks)
- Modify: `Dockerfile`, `scripts/prepare_saved_models.py`, `scripts/benchmarks/benchmark_training_performance.py`, `tests/test_training_and_scripts.py`, `tests/test_docker_submission.py`

**Interfaces:**
- `Dockerfile` copies `training/` into `/code/training_code/` inside the image (satisfying ZAC Docker container contract while keeping repo root clean).
- `training/train_sft.py`, `training/train_grpo_rlvr.py`, `training/merge_whisper_lora.py`, `training/evaluate.py` remain directly importable and runnable from repo root via `PYTHONPATH=.` or `sys.path` insertion.

- [ ] **Step 1: Update conformance tests in `tests/test_docker_submission.py` and `tests/test_training_and_scripts.py` for the new layout**

- In `tests/test_docker_submission.py`:
  - Update `HANDOFF_DOCKER.md` assertion -> `self.assertTrue((ROOT / "docs" / "DOCKER_HANDOFF.md").is_file())`.
  - Assert `(ROOT / "training" / "train_sft.py").is_file()`, `(ROOT / "inference" / "run_infer.py").is_file()`, and `(ROOT / "docs" / "PRODUCT_SPEC.md").is_file()`.
- In `tests/test_training_and_scripts.py`:
  - Update `ROOT / "train_sft.py"` -> `ROOT / "training" / "train_sft.py"` and `ROOT / "train_grpo_rlvr.py"` -> `ROOT / "training" / "train_grpo_rlvr.py"`.

- [ ] **Step 2: Run conformance tests to confirm they fail before moving files**

Run: `python3 -m unittest tests/test_docker_submission.py tests/test_training_and_scripts.py -v`
Expected: FAIL (`FileNotFoundError` / `AssertionError` for `training/` and `docs/DOCKER_HANDOFF.md`).

- [ ] **Step 3: Perform `git mv` restructuring and update all path references**

1. Create `training/notebooks/` and `inference/`, restore the 3 notebooks from `HEAD` (`git checkout HEAD -- notebooks/`), then `git mv` them into `training/notebooks/`.
2. `git mv train_sft.py train_grpo_rlvr.py merge_whisper_lora.py evaluate.py training/` and `git mv training_code/README.md training/README.md`.
3. `git mv run_infer.py run_infer_batched.py run_infer_best_of_n.py inference/`.
4. `git mv HANDOFF_DOCKER.md docs/DOCKER_HANDOFF.md` and `mv product.specifics.md docs/PRODUCT_SPEC.md`.
5. `git rm submissions/.gitkeep`.
6. Update `Dockerfile` line 34–36:
   ```dockerfile
   RUN mkdir -p /code/training_code && \
       cp /code/training/*.py /code/training/README.md /code/training_code/ && \
       cp -r /code/configs /code/scripts /code/src /code/training_code/ && \
   ```
7. Update `scripts/prepare_saved_models.py` (`str(ROOT / "training" / "merge_whisper_lora.py")`) and `scripts/benchmarks/benchmark_training_performance.py` (`from training.train_sft import ...` with `training/__init__.py` or `sys.path` insertion).
8. Ensure moved scripts inside `training/` and `inference/` add `Path(__file__).resolve().parents[1]` to `sys.path` so `from src...` imports work whether invoked as `python3 training/train_sft.py` or `python3 -m training.train_sft`.

- [ ] **Step 4: Run full test suite to verify pass**

Run: `python3 -m unittest discover -s tests -v`
Expected: All tests PASS (`OK`, 1 skipped PyTorch test).

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "chore(structure): organize training, inference, and docs directories cleanly"
```

---

### Task 4: Sync `README.md`, `docs/ARCHITECTURE_CASE_STUDY.md`, `docs/DOCKER_HANDOFF.md`, and `docs/PRODUCT_SPEC.md`

**Files:**
- Modify: `README.md`
- Modify: `docs/ARCHITECTURE_CASE_STUDY.md`
- Modify: `docs/DOCKER_HANDOFF.md`
- Modify: `docs/PRODUCT_SPEC.md`
- Modify: `training/README.md`
- Test: `tests/test_workbench_ui.py`

**Interfaces:**
- Zero broken relative markdown links in `README.md` and `docs/*.md`.
- Zero occurrences of banned terms (`Control Tower`, `chaos_matrix`, `benchmark_v9_suite`, `V8_RESEARCH_ROADMAP`, `vibe-coding`, `V9`) in public docs.

- [ ] **Step 1: Add a failing markdown link & hygiene test in `tests/test_workbench_ui.py`**

```python
def test_docs_links_resolve_and_have_zero_vibe_terms(self) -> None:
    import re

    doc_files = [
        ROOT / "README.md",
        ROOT / "docs" / "ARCHITECTURE_CASE_STUDY.md",
        ROOT / "docs" / "DOCKER_HANDOFF.md",
        ROOT / "docs" / "PRODUCT_SPEC.md",
    ]
    link_re = re.compile(r"\[[^\]]+\]\(([^)#]+)\)")
    for doc in doc_files:
        text = doc.read_text(encoding="utf-8")
        for banned in ("benchmark_v9_suite", "V8_RESEARCH_ROADMAP", "Control Tower", "vibe-coding"):
            self.assertNotIn(banned, text, f"Found '{banned}' in {doc.name}")
        for target in link_re.findall(text):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (doc.parent / target).resolve()
            self.assertTrue(resolved.exists(), f"Broken link '{target}' in {doc.name}")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_workbench_ui.py::TestWorkbenchUI::test_docs_links_resolve_and_have_zero_vibe_terms -v`
Expected: FAIL on outdated `benchmark_v9_suite.py`, `notebooks/...`, and `HANDOFF_DOCKER.md` links.

- [ ] **Step 3: Update all documentation paths, architecture trees, and commands**

- Update `README.md`: new Repository Structure tree (reflecting `ui/`, `training/`, `inference/`, `docs/`), update links to `training/train_sft.py`, `training/notebooks/Train_Qwen3_4B_ZAIC2026_V7_L4_Max.ipynb`, `scripts/benchmarks/benchmark_schema_guardrails.py`, `docs/DOCKER_HANDOFF.md`, `docs/PRODUCT_SPEC.md`, `training/README.md`, and `.streamlit/config.toml` color comment (`#FFFFFF / #F8FAFC / #0068FF`).
- Update `docs/ARCHITECTURE_CASE_STUDY.md`, `docs/DOCKER_HANDOFF.md`, `docs/PRODUCT_SPEC.md`, and `training/README.md` with the exact relocated paths.

- [ ] **Step 4: Run test to verify pass**

Run: `python3 -m unittest discover -s tests -v`
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add README.md docs/ training/README.md tests/test_workbench_ui.py
git commit -m "docs: sync README and architecture guides with modular repository layout"
```

---

### Task 5: Multi-Breakpoint Visual QA (`375px`, `768px`, `1024px`, `1440px`) & Refresh Screenshots

**Files:**
- Modify: `assets/screenshots/01_assistant.png`
- Modify: `assets/screenshots/02_sandbox.png`
- Modify: `assets/screenshots/03_safety.png`
- Modify: `assets/screenshots/04_architecture.png`

**Interfaces:**
- Live local Streamlit server on `http://localhost:8506` checked by browser subagent across all 4 breakpoints.

- [ ] **Step 1: Start local Streamlit server and verify zero deprecation warnings in logs**

Run daemon: `python3 -m streamlit run app.py --server.port 8506 --server.headless true`
Expected: Server listens on `8506` with zero `use_container_width` deprecation warnings.

- [ ] **Step 2: Execute Browser Visual QA across 4 viewports**

1. **Desktop `1440×900` & `1280×800`:**
   - Tab 1 (Guard ON): active soft-blue chip, clean composer + helper text, empty-submit gentle warning test, 2-column state card, `Đổi nguồn tiền:` inline lead. Capture `01_assistant.png`.
   - Tab 1 (Guard OFF): red receipt + `Thất bại:` highlight. Capture `02_sandbox.png`.
   - Custom Vietnamese input (`Đặt 1 tô phở tái nạm giá 65000 lúc sáu rưỡi ngày mai`): routes to `Giao đồ ăn`, `65.000 đ`, `06:30`, deselects chips, clears input, `Chi tiết kỹ thuật` shows `execution_guard_enabled`.
   - Tab 2: `7 / 7 kịch bản đạt an toàn`, SVG checkmark icons (zero `●`), `8px` `Chạy lại kiểm thử` button. Capture `03_safety.png`.
   - Tab 3: dashed `Train Loss` vs solid `Validation Loss`, locked zoom, benchmark table referencing `benchmark_schema_guardrails.py`. Capture `04_architecture.png`.
2. **Tablet `768×1024` & Mobile `375×812`:**
   - Zero horizontal body overflow, `>= 44px` button touch targets on mobile, smooth horizontal scroll inside `.lm-table-wrap`.

- [ ] **Step 3: Inspect captured screenshots via `read_file` and copy the 4 Desktop captures into `assets/screenshots/`**

- [ ] **Step 4: Run final automated gate & global keyword audit**

Run:
```bash
python3 -m unittest discover -s tests -v && \
python3 scripts/benchmarks/benchmark_schema_guardrails.py && \
python3 examples/offline_agent_demo.py && \
! grep -rnE "(Control Tower|chaos_matrix|vibe-coding|Lá chắn V9|Bảo vệ V9|guardrail_v9|benchmark_v9_suite)" README.md app.py ui/ demo/ docs/ src/
```
Expected: All commands exit `0` (zero matches in keyword audit).

- [ ] **Step 5: Commit**

```bash
git add assets/screenshots/01_assistant.png assets/screenshots/02_sandbox.png assets/screenshots/03_safety.png assets/screenshots/04_architecture.png
git commit -m "docs(assets): refresh workbench screenshots after UI polish"
```

---

### Task 6: Sync `deploy-streamlit` Branch & Verify Live Deployment

**Files:**
- Branch: `main` -> `deploy-streamlit` (`requirements.txt` synced with `requirements-streamlit.txt`)

- [ ] **Step 1: Push `main` and sync `deploy-streamlit`**

```bash
git push origin main
git checkout deploy-streamlit
git merge main -m "chore(deploy): sync modular workbench UI and clean repository layout"
cp requirements-streamlit.txt requirements.txt
git diff --quiet requirements.txt || git commit -am "chore(deploy): keep lightweight requirements.txt for Streamlit Cloud"
git push origin deploy-streamlit
git checkout main
```

- [ ] **Step 2: Verify branch delta & live site**

Run: `git diff --stat main..deploy-streamlit`
Expected: Only `requirements.txt` differs between `main` and `deploy-streamlit`.

Verify live URL `https://lifemate-vietnamese-voice-agent.streamlit.app/` renders cleanly after Streamlit Cloud finishes deploying (zero `KeyError`, zero `ModuleNotFoundError`, updated screenshots/copy match local).
