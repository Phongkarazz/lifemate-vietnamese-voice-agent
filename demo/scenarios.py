"""Backward-compatible facade re-exporting LifeMate Workbench demo modules."""
from __future__ import annotations

from demo.audit_suite import (
    get_architecture_layers_vi,
    get_benchmark_comparison_rows,
    run_audit_suite_vi,
    run_safety_audit_matrix,
)
from demo.catalog import (
    FULL_CATALOG_APPS,
    L4_PEAK_CHUNKED_VRAM_GIB,
    L4_TOTAL_VRAM_GIB,
    PRIVATE_BENCHMARK_METRICS,
    SCORE_PROGRESSION,
    V6_BEST_VAL_LOSS,
    V7_LOSS_CURVE,
    get_catalog_tools_map,
)
from demo.nlp_vi import (
    _fmt_iso_vi,
    _fmt_vnd_vi,
    _now_vn_iso,
    _parse_proposed_call,
    _preset_state_rows_vi,
    _step_to_vi,
    analyze_vietnamese_utterance,
)
from demo.sandbox import (
    SCENARIO_CATALOG,
    InteractiveSandboxEnv,
    run_sandbox_scenario,
)
from demo.workbench import (
    _build_preset_reply,
    run_workbench_turn,
)

__all__ = [
    "FULL_CATALOG_APPS",
    "L4_PEAK_CHUNKED_VRAM_GIB",
    "L4_TOTAL_VRAM_GIB",
    "PRIVATE_BENCHMARK_METRICS",
    "SCENARIO_CATALOG",
    "SCORE_PROGRESSION",
    "V6_BEST_VAL_LOSS",
    "V7_LOSS_CURVE",
    "InteractiveSandboxEnv",
    "_build_preset_reply",
    "_fmt_iso_vi",
    "_fmt_vnd_vi",
    "_now_vn_iso",
    "_parse_proposed_call",
    "_preset_state_rows_vi",
    "_step_to_vi",
    "analyze_vietnamese_utterance",
    "get_architecture_layers_vi",
    "get_benchmark_comparison_rows",
    "get_catalog_tools_map",
    "run_audit_suite_vi",
    "run_safety_audit_matrix",
    "run_sandbox_scenario",
    "run_workbench_turn",
]
