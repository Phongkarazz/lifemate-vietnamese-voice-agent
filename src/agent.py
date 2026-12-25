"""Deterministic ReAct Tool-Calling Agent facade for offline <6B deployment."""
from __future__ import annotations

import os
from typing import Any

# Required for vLLM V1 on Linux/Colab to prevent "Cannot re-initialize CUDA in forked subprocess"
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from .action_triage import ActionTriageBarrier
from .entity_normalizer import EntityNormalizer
from .hybrid_engine import HybridProgramAidedEngine
from .llm_backend import (
    _THINK_CLOSE_PLACEHOLDER,
    _THINK_OPEN_PLACEHOLDER,
    _VLLM_LORA_RANK_BUCKETS,
    LLMBackend,
    _resolve_max_lora_rank,
    _supports_native_bf16,
    fix_all_seeds,
    render_chatml_preserving_think,
)
from .preprocessor_a import ContextLanguagePreprocessorA
from .react_loop import (
    ReActSessionState,
    _append_tool_feedback_and_maybe_finish,
    step_react_state,
)
from .router import SemanticToolRouter


def build_preprocessor(mode: str = "safe", sim_threshold: float = 0.80) -> Any:
    """Create standardized language preprocessor (`safe`, `a`, or `b`) shared across all runners."""
    if mode == "b":
        from .preprocessor_b import ContextLanguagePreprocessorB

        return ContextLanguagePreprocessorB(model_name="Qwen/Qwen2.5-0.5B-Instruct")
    if mode == "safe":
        from .asr_fallback import SafeContextPreprocessor

        safe_prep = SafeContextPreprocessor(sim_threshold=sim_threshold)

        class _SafePreprocessorAdapter:
            def preprocess(self, raw_asr_text: str, sample: dict[str, Any]) -> str:
                cleaned, _ = safe_prep.preprocess_with_evidence(raw_asr_text, sample)
                return cleaned

        return _SafePreprocessorAdapter()
    return ContextLanguagePreprocessorA()


class LifeMateAgent:
    """ReAct agent with single-tool execution per step, pure schema-driven state guardrail,
    and switchable solutions 2, 3, and 4.
    """

    def __init__(
        self,
        llm: LLMBackend,
        catalog_tools_map: dict[str, dict[str, Any]],
        max_steps: int = 8,
        preprocessor: Any | None = None,
        router: SemanticToolRouter | None = None,
        catalog_apps_map: dict[str, dict[str, Any]] | None = None,
        enable_fuzzy_normalizer: bool = True,
        enable_hybrid_engine: bool = True,
        enable_action_triage: bool = True,
        max_apps: int | None = None,
    ):
        self.llm = llm
        self.catalog_tools_map = catalog_tools_map
        self.max_steps = max_steps
        self.preprocessor = preprocessor or ContextLanguagePreprocessorA()
        self.router = router or SemanticToolRouter(top_k_recommended=4)
        self.catalog_apps_map = catalog_apps_map

        self.enable_fuzzy_normalizer = enable_fuzzy_normalizer
        self.enable_hybrid_engine = enable_hybrid_engine
        self.enable_action_triage = enable_action_triage
        self.max_apps = max_apps

        self.entity_normalizer = EntityNormalizer(enabled=enable_fuzzy_normalizer)
        self.hybrid_engine = HybridProgramAidedEngine(enabled=enable_hybrid_engine)
        self.action_triage = ActionTriageBarrier(enabled=enable_action_triage)

    def run_sample(
        self,
        env: Any,
        sample: dict[str, Any],
        final_user_text: str,
        history_transcripts: dict[str, str] | None = None,
        temperature: float = 0.0,
    ) -> tuple[list[dict[str, Any]], str]:
        """Run the agent on a single `ToolEnv` instance and return `(tool_calls, state_hash)`."""
        cleaned_user_text = self.preprocessor.preprocess(final_user_text, sample)
        cleaned_hist_transcripts = {
            k: self.preprocessor.preprocess(v, sample) for k, v in (history_transcripts or {}).items()
        }

        if cleaned_hist_transcripts and sample.get("history"):
            for turn in sample["history"]:
                aud = turn.get("audio", "")
                if aud in cleaned_hist_transcripts and cleaned_hist_transcripts[aud]:
                    turn["audio_text"] = cleaned_hist_transcripts[aud]

        state = ReActSessionState(
            sample=sample,
            env=env,
            cleaned_user_text=cleaned_user_text,
            cleaned_hist_transcripts=cleaned_hist_transcripts,
            catalog_tools_map=self.catalog_tools_map,
            catalog_apps_map=self.catalog_apps_map,
            router=self.router,
            max_steps=self.max_steps,
            enable_fuzzy_normalizer=self.enable_fuzzy_normalizer,
            enable_hybrid_engine=self.enable_hybrid_engine,
            enable_action_triage=self.enable_action_triage,
            max_apps=self.max_apps,
        )

        while not state.finished:
            reply = self.llm.generate(state.messages, temperature=temperature)
            step_react_state(state, reply)

        return state.tool_calls, state.state_hash


__all__ = [
    "LLMBackend",
    "LifeMateAgent",
    "ReActSessionState",
    "_THINK_CLOSE_PLACEHOLDER",
    "_THINK_OPEN_PLACEHOLDER",
    "_VLLM_LORA_RANK_BUCKETS",
    "_append_tool_feedback_and_maybe_finish",
    "_resolve_max_lora_rank",
    "_supports_native_bf16",
    "build_preprocessor",
    "fix_all_seeds",
    "render_chatml_preserving_think",
    "step_react_state",
]
