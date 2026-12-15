# LifeMate — Product Specifics & Design Philosophy

**Product:** LifeMate — Offline Vietnamese Voice-to-Action Agent (`< 6B` SLM)
**Live Workbench:** https://lifemate-vietnamese-voice-agent.streamlit.app/
**Repository:** https://github.com/Phongkarazz/lifemate-vietnamese-voice-agent
**Design Philosophy Reference:** Vương Quang Khải — *Chia sẻ suy nghĩ về sản phẩm và người làm sản phẩm* (https://zalo.me/vi/founder)

---

## 1. DESIGN PHILOSOPHY

Grounded in Vương Quang Khải's core product principles (3 mandatory values: *Hữu ích · Thẩm mỹ · Trực quan*; chosen identity: *Tối giản*; contextual pillars: *Đơn giản · Tin cậy · Riêng tư*; and Product Owner discipline: *Người dùng số 0 · Lựa chọn đánh đổi · Chú ý chi tiết*) and mapped directly onto LifeMate's offline `< 6B` architecture:

- **Useful & Practical (*Hữu ích* — Anti-"Solution Looking for a Problem"):** Every control, guardrail, and UI state must directly help users complete or verify real Vietnamese voice actions (bill payments, food delivery, grocery, reminders) under strict offline constraints (`< 6B`, `--network none`). Reject AI FOMO and "creativity for creativity's sake" (*the 8-wheel car*): zero decorative badges, version pills, or promotional slogans.
- **Aesthetic & Harmonious (*Thẩm mỹ* — Crafted Restraint over Soulless Metric-Chasing):** Calm, editorial light canvas (`#FFFFFF` / `#F8FAFC`), restrained `#0068FF` accent, crisp `Inter` + `JetBrains Mono` typography, hairline borders, and generous whitespace. Strip framework chrome (Streamlit toolbar, header/footer, Plotly modebar, redundant status pills) so the workbench reads like a finished product rather than a prototype.
- **Intuitive — Zero Learning Curve (*Trực quan* — Escaping the Curse of Knowledge):** Pass the first-time non-technical user test (*"Slide to unlock"*). Natural Vietnamese conversation and clear action receipts stay front-and-center on the left (`Trải nghiệm`); technical internals (`state_hash`, raw JSON, Top-K routing) live behind progressive disclosure (`Chi tiết kỹ thuật`). Separate audiences across 3 focused views—mirroring Zalo's *Consumer vs. Business* split: `Trải nghiệm` (end-user + live trace), `Kiểm thử an toàn` (7/7 plain-Vietnamese safety audit), and `Kỹ thuật & Đánh giá` (training curves & CPU benchmarks).
- **Purposeful Minimalism & Explicit Trade-Offs (*Tối giản* & *Lựa chọn đánh đổi*):** *"Everything should be made as simple as possible, but not simpler."* Make conscious trade-offs rather than chasing every good value at once:
  - **Simplicity over Feature Sprawl (*Đơn giản*):** 3 focused tabs, 2-column key-value state cards, and minimal vertical execution rails—willingly cutting already-built UI elements when they add noise.
  - **Reliability over Flashy Autonomy (*Tin cậy* & *Người dùng số 0* Ethical Test):** Apply *"Would I trust this agent with my own bank account?"*—deterministic `PureSchemaStateTracker` + `HybridProgramAidedEngine` gates (`~0.012 ms` CPU p50) block hallucinated IDs, foreign-key mixups, and false confirmation SMS on failed payments.
  - **Privacy & Hardware Constraint as an Advantage (*Riêng tư* & Cooking with Ingredients in Hand):** Run 100% offline (`Qwen/Qwen3-4B` + `faster-whisper-large-v3-turbo-ct2` ≈ `4.8B`, `--network none`, `temperature = 0.0`) and train zero-truncation `9,216`-token SFT on a single `24GB NVIDIA L4` via `ChunkedLossTrainer` (`14.02 / 22.03 GiB` peak VRAM) instead of relying on cloud APIs or multi-GPU clusters.
- **Attention to Detail (*Chú ý chi tiết* — Quality Moat over Feature Parity):** Differentiate through relentless refinement of real-world edge cases: spoken Vietnamese half-hours (`"sáu rưỡi ngày mai"` → live `UTC+7` `06:30`), preventing numeral-to-weekday false positives (`"bốn trăm năm mươi nghìn"`), 24-turn compaction (`-74.0%` prompt length while retaining `100%` of Entity IDs), zero-shot catalog ASR hotwords, isolated inference caches to prevent silent checkpoint fallbacks (`26.40 → 36.05` Private recovery), and hot-reload-safe UI rendering.

---

## 2. ARCHITECTURE & TECH STACK ALIGNMENT

| Layer | Core Modules & Stack | Product Role |
|---|---|---|
| **Offline Speech & LLM Core (`< 6B`)** | `Qwen/Qwen3-4B` (~4.0B) + `faster-whisper-large-v3-turbo-ct2` (~0.8B), `vLLM`, `Docker` (`nvidia/cuda:13.2.0`, `HF_HUB_OFFLINE=1`, `--network none`) | Deterministic offline Vietnamese speech-to-action execution (`temperature = 0.0`, `<= 16,384` context). |
| **Memory-Efficient Training (`1× L4 24GB`)** | `PyTorch`, `Transformers`, `PEFT` (`LoRA r=128, alpha=256`, `bf16`), `bitsandbytes` (`paged_adamw_8bit`), `ChunkedLossTrainer` (`training/train_sft.py`) | Zero-truncation `9,216`-token SFT cutting CE logits peak VRAM `5.30 → 0.15 GiB` (`14.02 GiB` total peak VRAM; val loss `0.020576 → 0.019530`; Public `49.60`). |
| **Schema-First Deterministic Runtime (`src/`)** | `src/guardrail.py` (`PureSchemaStateTracker`), `src/hybrid_engine.py`, `src/router.py` (`SemanticToolRouter`), `src/prompt_builder.py`, `src/asr.py`, `src/datetime_engine.py`, `src/number_parser.py` | Domain-agnostic pre-execution safety (`100%` unsafe-write block, `0%` history false positives on CPU suite), `24`-turn compaction (`-74.0%` chars, `100%` ID retention), and zero-shot ASR hotwords. |
| **Interactive Workbench (`app.py`, `ui/`, `demo/scenarios.py`)** | `Streamlit` (`>=1.45.0`), `Plotly` (`>=5.18.0`), `pandas`, `scikit-learn` (`requirements-streamlit.txt`) | Lightweight CPU-only web experience exposing real `src/` execution safety, live Vietnamese parsing, and reproducible benchmarks (`scripts/benchmarks/benchmark_schema_guardrails.py`). |

---

## 3. PRODUCT GUARDRAILS (WHAT WE EXPLICITLY SAY "NO" TO)

- **No Cloud Dependency or Network Leaks:** Inference runtime must remain strictly offline (`--network none`), and competition datasets (`train/`, `public_test/`, `private_test/`, `.wav`, `.jsonl`) are strictly excluded from the repository.
- **No Unverified Write Execution:** Never mutate financial, booking, or commerce state using unverified spoken IDs, cross-app leaked IDs, or foreign keys mistaken for primary IDs.
- **No Unnecessary UI Chrome:** Do not reintroduce version pills, English dev jargon (`SOFT_NOOP`, `done=False`), internal draft tags, redundant inline badges, or unguarded `@st.cache_data` keys that break hot-reloads.
- **No Blind Metric-Driven Patchwork:** Follow Vương Quang Khải's warning against *"đẽo cày giữa đường"*—use metrics (`49.60` Public, `36.05` Private, CPU benchmark suite) to expose problems and verify fixes, while keeping product design coherent around Simplicity, Reliability, and Privacy.
