"""Design tokens, Swiss-daylight stylesheet, WCAG 2.2 AA focus states, and mobile rules."""
from __future__ import annotations

import streamlit as st

DESIGN_SYSTEM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-canvas: #FFFFFF;
    --bg-subtle: #F8FAFC;
    --bg-hover: #F1F5F9;
    --bg-highlight: #F5F9FF;
    --bg-err-surface: #FFF8F8;
    --border: #E6E8EC;
    --border-strong: #CBD5E1;
    --ink: #0F172A;
    --ink-code: #334155;
    --ink-2: #475569;
    --ink-3: #64748B;
    --accent: #0068FF;
    --accent-hover: #0056D6;
    --accent-soft: #EFF6FF;
    --accent-soft-hover: #DBEAFE;
    --accent-border: #93C5FD;
    --ok: #059669;
    --ok-soft: #ECFDF5;
    --warn: #D97706;
    --warn-ink: #B45309;
    --warn-soft: #FFFBEB;
    --err: #DC2626;
    --err-soft: #FEF2F2;
    --motion-ease: cubic-bezier(0.16, 1, 0.3, 1);
}

html {
    scroll-padding-top: 24px;
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background-color: var(--bg-canvas);
    color: var(--ink);
}

code, pre, .mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

/* Strip default Streamlit chrome */
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
.stDeployButton,
#MainMenu,
footer,
header[data-testid="stHeader"] {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
}

/* Hide unformatted slider thumb popups & form Enter hint overlap */
[data-testid="stThumbValue"],
[data-testid="stSliderThumbValue"],
[data-testid="stTickBarMin"],
[data-testid="stTickBarMax"],
[data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"],
[data-testid="InputInstructions"] {
    display: none !important;
}

.block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 1120px;
    margin: 0 auto;
    padding: 1.05rem 2rem 2.2rem 2rem !important;
}

/* Minimal 52px Top Bar */
.lm-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding-bottom: 14px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--border);
}
.lm-brand-wrap {
    display: flex;
    align-items: center;
    gap: 11px;
}
.lm-brand-name {
    font-size: 1.08rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
    display: inline-flex;
    align-items: center;
}
.lm-brand-sub {
    font-size: 0.81rem;
    color: var(--ink-3);
    margin-top: 1px;
}
.lm-top-links {
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 0.82rem;
    white-space: nowrap;
}
.lm-top-links a {
    color: var(--ink-2);
    text-decoration: none;
    font-weight: 500;
    padding: 6px 11px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--bg-canvas);
    cursor: pointer;
    touch-action: manipulation;
    transition: border-color 0.15s var(--motion-ease), color 0.15s var(--motion-ease), background-color 0.15s var(--motion-ease);
}
.lm-top-links a:hover {
    color: var(--accent);
    border-color: var(--accent);
    background: var(--bg-subtle);
}

/* Crisp Horizontal Navigation Tabs */
[data-baseweb="tab-list"] {
    gap: 24px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 20px;
}
[data-baseweb="tab"] {
    padding: 8px 2px 10px 2px !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: var(--ink-2) !important;
    background: transparent !important;
    cursor: pointer !important;
    touch-action: manipulation;
}
[aria-selected="true"][data-baseweb="tab"] {
    color: var(--accent) !important;
    font-weight: 600 !important;
}

/* Pointer & WCAG 2.2 AA Focus Indicators */
[data-testid="stExpander"] summary,
[data-baseweb="checkbox"] {
    cursor: pointer;
    touch-action: manipulation;
}
.lm-top-links a:focus-visible,
[data-baseweb="tab"]:focus-visible,
div[data-testid="stButton"] button:focus-visible,
div[data-testid="stFormSubmitButton"] button:focus-visible,
div[data-testid="stForm"] input:focus-visible,
[data-testid="stExpander"] summary:focus-visible {
    outline: 2px solid var(--accent) !important;
    outline-offset: 2px !important;
}

@keyframes lmFadeIn {
    from { opacity: 0.78; transform: translateY(3px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Buttons & Composer Form Polish */
div[data-testid="stButton"] button {
    border-radius: 999px;
    border: 1px solid var(--border);
    background-color: var(--bg-canvas);
    color: var(--ink-2);
    font-size: 0.80rem;
    font-weight: 500;
    padding: 0.36rem 0.65rem;
    white-space: nowrap !important;
    min-height: 36px;
    cursor: pointer;
    touch-action: manipulation;
    transition: border-color 0.15s var(--motion-ease), background-color 0.15s var(--motion-ease), color 0.15s var(--motion-ease);
}
div[data-testid="stButton"] button:hover {
    border-color: var(--border-strong);
    background-color: var(--bg-subtle);
    color: var(--ink);
}
div[data-testid="stButton"] button[kind="primary"],
div[data-testid="stButton"] button[data-testid="baseButton-primary"],
div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
    background-color: var(--accent-soft) !important;
    border-color: var(--accent-border) !important;
    color: var(--accent) !important;
    font-weight: 600 !important;
}
div[data-testid="stButton"] button[kind="primary"]:hover,
div[data-testid="stButton"] button[data-testid="baseButton-primary"]:hover,
div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {
    background-color: var(--accent-soft-hover) !important;
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}
.st-key-rerun_audit button {
    border-radius: 8px !important;
}
div[data-testid="stForm"] {
    border: none !important;
    padding: 0 !important;
    margin-top: 10px;
}
div[data-testid="stForm"] [data-baseweb="input"],
div[data-testid="stForm"] [data-baseweb="base-input"] {
    background-color: var(--bg-canvas) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 8px !important;
    min-height: 40px !important;
    transition: border-color 0.15s var(--motion-ease), box-shadow 0.15s var(--motion-ease);
}
div[data-testid="stForm"] [data-baseweb="input"]:focus-within,
div[data-testid="stForm"] [data-baseweb="base-input"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(0, 104, 255, 0.14) !important;
}
div[data-testid="stFormSubmitButton"] button {
    border-radius: 8px !important;
    background-color: var(--accent) !important;
    border: 1px solid var(--accent) !important;
    color: var(--bg-canvas) !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    height: 40px;
    cursor: pointer;
    touch-action: manipulation;
    transition: background-color 0.15s var(--motion-ease), border-color 0.15s var(--motion-ease);
}
div[data-testid="stFormSubmitButton"] button:hover {
    background-color: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
}

.lm-composer-help {
    font-size: 0.78rem;
    color: var(--ink-3);
    margin-top: 6px;
    line-height: 1.45;
}
.lm-composer-empty-warn {
    font-size: 0.79rem;
    color: var(--warn-ink);
    background: var(--warn-soft);
    border: 1px solid var(--border);
    border-left: 3px solid var(--warn);
    border-radius: 6px;
    padding: 6px 10px;
    margin-top: 6px;
    line-height: 1.4;
}

/* Left Column: Product Conversation Box */
.lm-chat-box {
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--bg-canvas);
    padding: 18px 18px 16px 18px;
    margin-top: 8px;
    animation: lmFadeIn 0.15s var(--motion-ease);
}
.lm-msg-user-wrap {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 16px;
}
.lm-msg-user {
    max-width: 88%;
    background: var(--accent-soft);
    color: var(--ink);
    border: 1px solid var(--accent-soft-hover);
    border-radius: 12px 12px 3px 12px;
    padding: 10px 14px;
    font-size: 0.94rem;
    line-height: 1.55;
    overflow-wrap: anywhere;
}
.lm-msg-bot-head {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
}
.lm-bot-dot {
    width: 20px;
    height: 20px;
    border-radius: 6px;
    background: var(--accent);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: var(--bg-canvas);
    font-size: 0.78rem;
    font-weight: 700;
}
.lm-bot-name {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--ink);
}
.lm-bot-mode {
    font-size: 0.78rem;
    color: var(--ink-3);
}
.lm-msg-bot-text {
    font-size: 0.94rem;
    color: var(--ink);
    line-height: 1.55;
    margin-bottom: 12px;
    padding-left: 28px;
}

/* Inline Action Receipt Card */
.lm-receipt {
    margin-left: 28px;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--bg-subtle);
    padding: 11px 14px;
}
.lm-receipt-ok { border-left: 3px solid var(--ok); }
.lm-receipt-warn { border-left: 3px solid var(--warn); }
.lm-receipt-err { border-left: 3px solid var(--err); background: var(--bg-err-surface); }
.lm-rc-badge {
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 3px;
}
.rc-ok { color: var(--ok); }
.rc-warn { color: var(--warn-ink); }
.rc-err { color: var(--err); }
.lm-rc-title {
    font-size: 0.90rem;
    font-weight: 600;
    color: var(--ink);
}
.lm-rc-sub {
    font-size: 0.80rem;
    color: var(--ink-2);
    margin-top: 2px;
}

/* Right Column: Live Execution Inspector */
.lm-insp-panel {
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--bg-subtle);
    padding: 11px 14px;
    margin-bottom: 10px;
    animation: lmFadeIn 0.15s var(--motion-ease);
}
.lm-guard-hint {
    font-size: 0.78rem;
    color: var(--ink-3);
    margin: -4px 0 10px 0;
    line-height: 1.45;
}
.lm-sim-label {
    font-size: 0.80rem;
    color: var(--ink-2);
    margin: 4px 0 -4px 0;
}
.lm-sim-strong {
    color: var(--ink);
    font-weight: 600;
}
.lm-insp-subhead {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: var(--ink-3);
    margin-bottom: 6px;
}
.lm-insp-subhead-rail {
    margin-left: 2px;
}
.lm-kv-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 6px 0;
    border-bottom: 1px solid var(--border);
    font-size: 0.84rem;
}
.lm-kv-row:last-child { border-bottom: none; padding-bottom: 2px; }
.lm-kv-k { color: var(--ink-2); }
.lm-kv-v {
    font-weight: 600;
    color: var(--ink);
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}

/* Vertical Hairline Execution Rail */
.lm-rail {
    position: relative;
    padding-left: 20px;
    margin: 4px 0 12px 6px;
}
.lm-rail::before {
    content: "";
    position: absolute;
    left: 4px;
    top: 6px;
    bottom: 10px;
    width: 1.5px;
    background: var(--border-strong);
}
.lm-rail-item {
    position: relative;
    padding-bottom: 10px;
}
.lm-rail-item:last-child { padding-bottom: 2px; }
.lm-rail-dot {
    position: absolute;
    left: -20px;
    top: 5px;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    border: 2px solid var(--bg-canvas);
    box-shadow: 0 0 0 1px var(--border-strong);
}
.dot-ok { background: var(--ok); }
.dot-warn { background: var(--warn); }
.dot-err { background: var(--err); }
.lm-rail-head {
    display: flex;
    align-items: baseline;
    gap: 8px;
}
.lm-rail-tool {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.81rem;
    font-weight: 600;
    color: var(--ink);
    overflow-wrap: anywhere;
}
.lm-arg-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: 5px;
}
.lm-arg {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--ink-2);
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 6px;
    white-space: nowrap;
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
}
.lm-rail-note {
    font-size: 0.80rem;
    color: var(--ink-2);
    margin-top: 4px;
    line-height: 1.45;
}
.lm-rail-lead-warn {
    color: var(--warn-ink);
    font-weight: 600;
}
.lm-rail-lead-err {
    color: var(--err);
    font-weight: 600;
}

/* Custom Hairline Tables (Audit Console & Engineering Benchmarks) */
.lm-table-wrap {
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
    background: var(--bg-canvas);
    margin: 10px 0 16px 0;
}
table.lm-table {
    width: 100%;
    min-width: 560px;
    border-collapse: collapse;
    font-size: 0.84rem;
}
table.lm-table th {
    background: var(--bg-subtle);
    color: var(--ink-3);
    font-size: 0.78rem;
    font-weight: 600;
    text-align: left;
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
}
table.lm-table td {
    padding: 11px 14px;
    border-bottom: 1px solid var(--border);
    color: var(--ink);
    vertical-align: top;
    line-height: 1.45;
}
table.lm-table tr:last-child td { border-bottom: none; }
table.lm-table th.num, table.lm-table td.num {
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
table.lm-table th.lm-col-highlight, table.lm-table td.lm-col-highlight {
    background: var(--bg-highlight);
    color: var(--ink);
    font-weight: 600;
}
.lm-cell-secondary { color: var(--ink-2); }
.lm-cell-muted { color: var(--ink-3); }
.lm-cell-nowrap-strong { font-weight: 600; white-space: nowrap; }
.lm-cell-code {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--ink-code);
}
.lm-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--ok);
    background: var(--ok-soft);
    padding: 3px 9px;
    border-radius: 999px;
    white-space: nowrap;
}
.lm-status-pill-fail {
    color: var(--err);
    background: var(--err-soft);
}
.lm-code-sub {
    display: block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--ink-3);
    margin-top: 3px;
}

/* Typographic Editorial Metrics Strip (Tab 3) */
.lm-ed-bar {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
    padding: 14px 0;
    margin: 4px 0 18px 0;
}
.lm-ed-item {
    padding: 0 18px;
    border-right: 1px solid var(--border);
}
.lm-ed-item:first-child { padding-left: 2px; }
.lm-ed-item:last-child { border-right: none; }
.lm-ed-k {
    font-size: 0.78rem;
    color: var(--ink-3);
    font-weight: 500;
}
.lm-ed-v {
    font-size: 1.32rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
    margin: 2px 0;
}
.lm-ed-sub {
    font-size: 0.78rem;
    color: var(--ink-2);
}

.lm-summary-bar {
    font-size: 0.86rem;
    color: var(--ink-2);
    padding-top: 6px;
}
.lm-summary-bar strong { color: var(--ink); }

.lm-sec-head {
    font-size: 0.94rem;
    font-weight: 600;
    color: var(--ink);
    margin: 8px 0 4px 0;
}
.lm-sec-head-tight {
    margin-top: 2px;
}
.lm-caption {
    font-size: 0.78rem;
    color: var(--ink-3);
    margin-top: -6px;
    margin-bottom: 14px;
}
.lm-link-inline {
    color: var(--accent);
    text-decoration: none;
    font-weight: 500;
    cursor: pointer;
}
.lm-link-inline:hover {
    text-decoration: underline;
}

@media (max-width: 860px) {
    .lm-ed-bar { grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 12px; }
    .lm-ed-item:nth-child(2n) { border-right: none; }
}
@media (max-width: 640px) {
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding: 0.85rem 1rem 1.8rem 1rem !important;
    }
    .lm-topbar {
        flex-wrap: wrap;
        gap: 10px;
    }
    .lm-top-links {
        gap: 8px;
    }
    .lm-top-links a {
        min-height: 44px;
        display: inline-flex;
        align-items: center;
        padding: 0 12px;
    }
    div[data-testid="stButton"] button,
    div[data-testid="stFormSubmitButton"] button,
    div[data-testid="stForm"] [data-baseweb="input"],
    div[data-testid="stForm"] [data-baseweb="base-input"] {
        min-height: 44px !important;
        height: auto !important;
    }
    .lm-msg-user,
    .lm-msg-bot-text {
        font-size: 1rem;
    }
}
@media (prefers-reduced-motion: reduce) {
    .lm-chat-box,
    .lm-insp-panel {
        animation: none !important;
    }
    * {
        transition-duration: 0.01ms !important;
    }
}
</style>
"""


def inject_design_system() -> None:
    """Inject the unified Swiss-daylight design system stylesheet."""
    st.markdown(DESIGN_SYSTEM_CSS, unsafe_allow_html=True)
