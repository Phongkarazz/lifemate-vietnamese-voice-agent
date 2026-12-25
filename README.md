# LifeMate — Vietnamese Voice-to-Action Agent

[![CI](https://github.com/Phongkarazz/lifemate-vietnamese-voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Phongkarazz/lifemate-vietnamese-voice-agent/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-0068FF)](https://lifemate-vietnamese-voice-agent.streamlit.app/)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![Offline <6B](https://img.shields.io/badge/Offline-%3C6B%20SLM-059669)

End-to-end offline Vietnamese **Voice-to-Action AI Agent** (`~4.8B` total parameters) built for the **Zalo AI Challenge 2026 (LifeMate Track)**. Refactored post-competition into a modular 3-layer **Schema-First** architecture (`ui -> demo -> src`) with zero-shot app scaling, 24-turn context compaction, and deterministic transaction safety.

[Live Workbench](https://lifemate-vietnamese-voice-agent.streamlit.app/) · [Architecture Case Study](docs/ARCHITECTURE_CASE_STUDY.md) · [ADR-0001](docs/architecture/ADR-0001-architecture.md) · [Product Spec](docs/PRODUCT_SPEC.md) · [Docker Handoff](docs/DOCKER_HANDOFF.md)

---

## Interactive Workbench

The split-pane **LifeMate Workbench** executes real `src/` runtime modules offline on CPU — pairing a natural Vietnamese command pane with a live execution rail and state inspector.

![LifeMate Workbench — Split-pane safe execution view](assets/screenshots/01_assistant.png)

<details>
<summary>More screenshots: unguarded failure replay, safety audit console &amp; telemetry</summary>

| Unguarded Failure Replay (guardrail disabled) | Safety Audit Console (7/7 adversarial checks) |
|---|---|
| ![Unguarded failure replay](assets/screenshots/02_sandbox.png) | ![Safety audit console](assets/screenshots/03_safety.png) |

| Engineering Telemetry &amp; CPU Benchmark |
|---|
| ![Engineering telemetry and benchmark](assets/screenshots/04_architecture.png) |

</details>

> **Data & IP Compliance:** Competition datasets, audio `.wav` files, and submission `.jsonl` outputs are excluded from this repository. All demos, benchmarks, and tests run on synthetic scenarios.

---

## Evaluation & Benchmarks

### Competition Results (Offline `< 6B` Container)

- **Parameter Budget:** `Qwen/Qwen3-4B` (`~4.0B`) + `faster-whisper-large-v3-turbo-ct2` (`~0.8B`) = **`~4.8B` parameters** (`< 6B` total, `< 5B` LLM).
- **Runtime SLA:** `<= 16,384` context tokens · `<= 30s / sample` · deterministic offline decoding (`temperature = 0`, `--network none`).
- **Public Leaderboard Progression:** `25.80` → `34.40` → `44.20` → `49.30` → **`49.60` (Final)**.
- **Private Evaluation Recovery (`26.40` → `36.05`, `+9.65` pts):** Auditing the initial `26.40` blind run caught a silent fallback loading base Whisper weights instead of the fine-tuned Vietnamese checkpoint, compounded by shared cache/resume collisions. Isolating caches and validating deterministic `state_hash` replays recovered **`+9.65` points**.

### Reproducible CPU Benchmark (Synthetic Suite)

Run `python3 scripts/benchmarks/benchmark_schema_guardrails.py` locally with zero GPU or external API dependencies:

| Metric | Raw LLM | Competition Rules | Schema-First |
|---|---:|---:|---:|
| Unsafe Write Interception (10 adversarial cases) | 0.0% | 20.0% | **100.0%** |
| History Entity False-Positive Block Rate (5 follow-ups) | 0.0% (no guard) | 100.0% | **0.0%** |
| 24-Turn History Prompt Savings (chars) | 0.0% (104,906) | 0.0% (104,906) | **-74.0% (27,268)** |
| 24-Turn Entity ID Retention | — | — | **100.0%** (48/48) |
| Zero-Shot Unseen App Hotword Coverage (6 apps) | 0.0% | 0.0% | **100.0%** |
| Elliptic Follow-Up Top-1 Routing (5 dialogues) | 20.0% | 20.0% | **100.0%** |
| Guardrail Pre-Execution CPU Latency (p50 / p95 over 500 calls) | 0 ms | — | **0.012 ms / 0.013 ms** |

---

## Architecture

Enforced via [`.importlinter`](.importlinter) and [`scripts/check_core_gates.py`](scripts/check_core_gates.py): `ui -> demo -> src`, with `src/` completely decoupled from UI, training, and inference runners. See [ADR-0001](docs/architecture/ADR-0001-architecture.md) and the [Architecture Case Study](docs/ARCHITECTURE_CASE_STUDY.md) for design rationale and memory profiling.

```mermaid
flowchart LR
    A["Vietnamese Audio (.wav)"] --> B["ASR Engine<br/>Whisper Turbo CT2 + Hotwords"]
    B --> C["Context Preprocessor<br/>Safe Alignment & Normalizer"]
    C --> D["History-Aware Router<br/>TF-IDF + 24-Turn Compactor"]
    D --> E["Qwen3-4B + LoRA (r=128)<br/>ReAct &lt;think&gt; + &lt;tool_call&gt;"]
    E --> F["Schema-First Guardrails<br/>StateTracker + ActionTriage + HybridEngine"]
    F -->|Precheck Failed| E
    F -->|Verified Call| G["ToolEnv Sandbox<br/>State Hash & Tool Calls"]
```

- **9,216-Token Fine-Tuning on 24GB L4 ([`training/train_sft.py`](training/train_sft.py)):** `ChunkedLossTrainer` computes `lm_head` + cross-entropy in 256-token active assistant chunks, cutting CE logits memory from `5.30 GiB` to `0.15 GiB` (`14.02 / 22.03 GiB` peak VRAM, `val_loss = 0.019530`).
- **Schema-First Guardrails ([`src/guardrail.py`](src/guardrail.py), [`src/state_tracker.py`](src/state_tracker.py), [`src/schema_inspector.py`](src/schema_inspector.py)):** Enforces `x-ref` primary/foreign-key isolation, singular/plural collection matching (`0%` history false positives), `x-one-of`, temporal/capacity bounds, and prerequisite read tools before writes.
- **Zero-Shot Scaling & 24-Turn Compaction ([`src/asr_text.py`](src/asr_text.py), [`src/router.py`](src/router.py), [`src/prompt_builder.py`](src/prompt_builder.py)):** Extracts catalog hotwords dynamically, boosts recent apps (`+0.12` / `+0.06`) for elliptic follow-ups, and compresses older `tool_results` by `-74.0%` while preserving `100%` of entity IDs.
- **Deterministic Financial Safety ([`src/hybrid_engine.py`](src/hybrid_engine.py), [`src/number_parser.py`](src/number_parser.py), [`Dockerfile`](Dockerfile)):** Verifies `ewallet` vs `bank` balances prior to payment, parses compound Vietnamese monetary amounts, and runs reproducibly inside `--network none` CUDA containers.

---

## Repository Layout

```text
├── app.py                        # Thin Streamlit entrypoint (< 90 LOC)
├── ui/                           # Presentation layer: components, views, CSS loader & ui/assets/
│   └── assets/                   # base.css & components.css design tokens
├── demo/                         # Sandbox & audit layer: catalog, sandbox, nlp_vi, audit_suite, workbench
├── src/                          # Decoupled core runtime (facades + modular submodules)
├── inference/                    # Deterministic single, batched, and best-of-N rollout runners
├── training/                     # SFT (ChunkedLossTrainer), GRPO-RLVR, Whisper merge & L4 notebooks
├── scripts/
│   ├── check_core_gates.py       # Pure-stdlib core LOC (<= 450) & AST import-boundary gate
│   ├── benchmarks/               # Reproducible CPU, ASR reliability & training benchmarks
│   └── prepare_saved_models.py   # LoRA merge & offline model packaging utilities
├── configs/                      # SFT & GRPO/RLVR hyperparameter configurations
├── examples/                     # Standalone zero-dependency offline CLI demo
├── tests/                        # Unit, Docker conformance & UI regression suites
├── docs/                         # Case study, product spec, Docker handoff & ADRs
│   └── architecture/ADR-0001-architecture.md
├── .github/workflows/ci.yml      # Automated Ruff, core gates, import-linter & unittest CI
├── .importlinter                 # 3-layer dependency boundary contracts
├── pyproject.toml                # Project metadata & Ruff lint configuration
├── AGENTS.md                     # Repository engineering & security contract
└── Dockerfile & predict.py       # Offline Docker submission entrypoint
```

---

## Quickstart & Verification

Core runtime, routing, guardrail, benchmark, and Docker conformance tests require only the Python standard library (`torch`, `vllm`, and `scikit-learn` are optional for GPU training or full model inference).

```bash
# 1. Run core quality & architecture gates (<= 450 LOC + import boundaries)
python3 scripts/check_core_gates.py

# 2. Run the unit & regression test suite
python3 -m unittest discover -s tests -v

# 3. Run the reproducible CPU benchmark
python3 scripts/benchmarks/benchmark_schema_guardrails.py

# 4. Run the standalone CLI demo
python3 examples/offline_agent_demo.py

# 5. Launch the interactive Streamlit Workbench locally
pip install -r requirements-streamlit.txt
streamlit run app.py
```

**Deployment & Training Guides:**
- **Streamlit Cloud:** Deploy branch **`deploy-streamlit`** with entrypoint `app.py` (differs from `main` strictly by `requirements.txt` matching `requirements-streamlit.txt`).
- **GPU Training & Offline Docker:** See [`docs/DOCKER_HANDOFF.md`](docs/DOCKER_HANDOFF.md) and [`training/README.md`](training/README.md).

---

## Team & Attribution

Built in a 4-member team for the **Zalo AI Challenge 2026 (LifeMate Track)** (origin repository: `sun0810pi/zalo-challenge`).

- **Team Lead:** End-to-end competition pipeline and training dataset curation.
- **ASR Teammate:** Vietnamese Whisper fine-tuning and acoustic output auditing.
- **Hà Sỹ Phong:** Owned **Qwen3-4B SFT fine-tuning** (`ChunkedLossTrainer`, 9,216-token L4 training), co-led **pipeline and inference debugging** (private evaluation ASR checkpoint and cache recovery), and independently built the post-competition **Schema-First runtime**, **reproducible CPU benchmark suite**, **modular 3-layer refactor + CI gates**, and **interactive Streamlit workbench**.
