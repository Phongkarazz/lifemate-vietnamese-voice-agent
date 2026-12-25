"""LifeMate Workbench — Offline Vietnamese Voice-to-Action Agent & Execution Safety Console.

Thin Streamlit entrypoint dispatching to modular `ui/` components and real `src/` runtime checks.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import demo.audit_suite as _audit_suite_mod  # noqa: E402
import demo.catalog as _catalog_mod  # noqa: E402
import demo.nlp_vi as _nlp_vi_mod  # noqa: E402
import demo.sandbox as _sandbox_mod  # noqa: E402
import demo.scenarios as _scenarios_mod  # noqa: E402
import demo.workbench as _workbench_mod  # noqa: E402
import ui.components as _components_mod  # noqa: E402
import ui.styles as _styles_mod  # noqa: E402
import ui.views as _views_mod  # noqa: E402

for _mod in (
    _catalog_mod,
    _sandbox_mod,
    _nlp_vi_mod,
    _audit_suite_mod,
    _workbench_mod,
    _scenarios_mod,
    _styles_mod,
    _components_mod,
    _views_mod,
):
    importlib.reload(_mod)

from ui.components import render_top_bar  # noqa: E402
from ui.styles import inject_design_system  # noqa: E402
from ui.views import (  # noqa: E402
    CASE_STUDY_URL,
    GITHUB_REPO_URL,
    init_workbench_state,
    render_experience_tab,
    render_safety_audit_tab,
    render_telemetry_tab,
)

st.set_page_config(
    page_title="LifeMate — Trợ lý tác vụ tiếng Việt ngoại tuyến",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_design_system()
init_workbench_state()

st.markdown(render_top_bar(CASE_STUDY_URL, GITHUB_REPO_URL), unsafe_allow_html=True)

tab_exp, tab_audit, tab_tech = st.tabs(
    ["Trải nghiệm", "Kiểm thử an toàn", "Kỹ thuật & Đánh giá"]
)

with tab_exp:
    render_experience_tab()

with tab_audit:
    render_safety_audit_tab()

with tab_tech:
    render_telemetry_tab()
