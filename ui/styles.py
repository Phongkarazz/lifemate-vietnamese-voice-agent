"""Design tokens, Swiss-daylight stylesheet loader, WCAG 2.2 AA focus states, and mobile rules."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_CSS_FILES = ("base.css", "components.css")
_COMBINED_CSS = "\n".join(
    (_ASSETS_DIR / name).read_text(encoding="utf-8") for name in _CSS_FILES
)
DESIGN_SYSTEM_CSS = f"<style>\n{_COMBINED_CSS}</style>\n"


def inject_design_system() -> None:
    """Inject the unified Swiss-daylight design system stylesheet."""
    st.markdown(DESIGN_SYSTEM_CSS, unsafe_allow_html=True)
