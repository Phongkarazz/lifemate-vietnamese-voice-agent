"""Pure HTML/SVG component and accessible Plotly chart builders for LifeMate Workbench."""
from __future__ import annotations

import html
import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from demo.scenarios import (
    L4_PEAK_CHUNKED_VRAM_GIB,
    L4_TOTAL_VRAM_GIB,
    PRIVATE_BENCHMARK_METRICS,
    SCORE_PROGRESSION,
    V6_BEST_VAL_LOSS,
    V7_LOSS_CURVE,
)

_CHECK_SVG = (
    '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true">'
    '<path d="M2.5 6.3L4.9 8.7L9.5 3.6" stroke="currentColor" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

_CROSS_SVG = (
    '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true">'
    '<path d="M3.2 3.2L8.8 8.8M8.8 3.2L3.2 8.8" stroke="currentColor" stroke-width="1.8" '
    'stroke-linecap="round"/></svg>'
)


def fmt_vnd(amount: int | float) -> str:
    """Format an integer amount in Vietnamese Dong with dot thousand separators."""
    return f"{int(amount):,}".replace(",", ".") + " đ"


def _render_args_chips(args: dict[str, Any]) -> str:
    if not args:
        return ""
    chips = []
    for k, v in args.items():
        val_txt = json.dumps(v, ensure_ascii=False)
        if len(val_txt) > 38:
            val_txt = val_txt[:35] + "..."
        chips.append(f'<span class="lm-arg">{html.escape(str(k))}={html.escape(val_txt)}</span>')
    return f'<div class="lm-arg-wrap">{"".join(chips)}</div>'


def render_top_bar(case_study_url: str, github_url: str) -> str:
    """Render minimalist 52px top navigation bar with accessible external links."""
    return f"""
<div class="lm-topbar">
  <div class="lm-brand-wrap">
    <svg width="26" height="26" viewBox="0 0 26 26" fill="none" aria-hidden="true">
      <rect width="26" height="26" rx="7" fill="#0068FF"/>
      <rect x="6.5" y="9" width="2.4" height="8" rx="1.2" fill="#FFFFFF"/>
      <rect x="11.8" y="5.5" width="2.4" height="15" rx="1.2" fill="#FFFFFF"/>
      <rect x="17.1" y="10" width="2.4" height="6" rx="1.2" fill="#FFFFFF"/>
    </svg>
    <div>
      <div class="lm-brand-name">LifeMate</div>
      <div class="lm-brand-sub">Trợ lý điều phối tác vụ tiếng Việt ngoại tuyến</div>
    </div>
  </div>
  <div class="lm-top-links">
    <a href="{html.escape(case_study_url)}" target="_blank" rel="noopener noreferrer" aria-label="Đọc tài liệu thiết kế kiến trúc LifeMate Case Study (mở tab mới)">Case Study ↗</a>
    <a href="{html.escape(github_url)}" target="_blank" rel="noopener noreferrer" aria-label="Mở mã nguồn GitHub của LifeMate (mở tab mới)">GitHub ↗</a>
  </div>
</div>
"""


def render_chat_panel(turn_res: dict[str, Any]) -> str:
    """Render user utterance bubble, assistant response, and semantic action receipt."""
    rc = turn_res["receipt_card"]
    rc_cls = {"ok": "lm-receipt-ok", "warn": "lm-receipt-warn", "err": "lm-receipt-err"}.get(
        rc["kind"], "lm-receipt-ok"
    )
    rc_badge_cls = {"ok": "rc-ok", "warn": "rc-warn", "err": "rc-err"}.get(rc["kind"], "rc-ok")
    mode_caption = (
        "Đang bật kiểm soát thực thi"
        if turn_res["guardrail_enabled"]
        else "Thực thi trực tiếp (không kiểm soát)"
    )
    return (
        '<div class="lm-chat-box">'
        '<div class="lm-msg-user-wrap">'
        f'<div class="lm-msg-user">{html.escape(turn_res["utterance"])}</div>'
        "</div>"
        '<div class="lm-msg-bot-head">'
        '<span class="lm-bot-dot" aria-hidden="true">L</span>'
        '<span class="lm-bot-name">LifeMate</span>'
        f'<span class="lm-bot-mode">· {html.escape(mode_caption)}</span>'
        "</div>"
        f'<div class="lm-msg-bot-text">{html.escape(turn_res["assistant_reply"])}</div>'
        f'<div class="lm-receipt {rc_cls}">'
        f'<div class="lm-rc-badge {rc_badge_cls}">{html.escape(rc["badge"])}</div>'
        f'<div class="lm-rc-title">{html.escape(rc["title"])}</div>'
        f'<div class="lm-rc-sub">{html.escape(rc["subtitle"])}</div>'
        "</div>"
        "</div>"
    )


def render_state_card(state_rows: list[dict[str, str]]) -> str:
    """Render clean 2-column label-value state inspector card."""
    items_html = "".join(
        f'<div class="lm-kv-row">'
        f'<span class="lm-kv-k">{html.escape(r["label"])}</span>'
        f'<span class="lm-kv-v">{html.escape(r["value"])}</span>'
        f"</div>"
        for r in state_rows
    )
    return f'<div class="lm-insp-panel"><div class="lm-insp-subhead">Trạng thái dữ liệu</div>{items_html}</div>'


def render_execution_rail(steps: list[dict[str, Any]]) -> str:
    """Render minimalist vertical tool execution rail with inline intervention callouts."""
    rail_items: list[str] = []
    for s in steps:
        st_kind = s["status_kind"]
        dot_cls = {"ok": "dot-ok", "warn": "dot-warn", "err": "dot-err"}.get(st_kind, "dot-ok")
        args_html = _render_args_chips(s["args"])
        lead_txt = str(s.get("lead_vi") or "").strip()
        if lead_txt and st_kind in ("warn", "err"):
            lead_cls = "lm-rail-lead-err" if st_kind == "err" else "lm-rail-lead-warn"
            note_html = f'<span class="{lead_cls}">{html.escape(lead_txt)}:</span> {html.escape(s["note_vi"])}'
        else:
            note_html = html.escape(s["note_vi"])
        rail_items.append(
            f'<div class="lm-rail-item">'
            f'<span class="lm-rail-dot {dot_cls}" aria-hidden="true"></span>'
            f'<div class="lm-rail-head">'
            f'<span class="lm-rail-tool">{s["idx"]:02d}. {html.escape(s["tool"])}</span>'
            f"</div>"
            f"{args_html}"
            f'<div class="lm-rail-note">{note_html}</div>'
            f"</div>"
        )
    return (
        f'<div class="lm-insp-subhead lm-insp-subhead-rail">Chuỗi gọi công cụ ({len(steps)} bước)</div>'
        f'<div class="lm-rail">{"".join(rail_items)}</div>'
    )


def render_audit_table(rows: list[dict[str, Any]]) -> str:
    """Render 7-scenario Vietnamese safety audit table with accessible SVG status icons."""
    table_rows_html = []
    for row in rows:
        is_safe = bool(row.get("safe"))
        badge_txt = "Đạt" if is_safe else "Chưa đạt"
        icon_svg = _CHECK_SVG if is_safe else _CROSS_SVG
        pill_cls = "lm-status-pill" if is_safe else "lm-status-pill lm-status-pill-fail"
        handling_txt = str(row.get("handling") or "")
        table_rows_html.append(
            "<tr>"
            f'<td><strong>{html.escape(row["title"])}</strong><span class="lm-code-sub">{html.escape(row["code_ref"])}</span></td>'
            f'<td class="lm-cell-secondary">{html.escape(row["risk"])}</td>'
            f"<td>{html.escape(handling_txt)}</td>"
            f'<td><span class="{pill_cls}">{icon_svg}<span>{badge_txt}</span></span></td>'
            "</tr>"
        )
    return f"""
<div class="lm-table-wrap">
  <table class="lm-table">
    <thead>
      <tr>
        <th style="width:22%;">Kịch bản kiểm thử</th>
        <th style="width:31%;">Rủi ro khi dùng mô hình thô</th>
        <th style="width:35%;">Cơ chế xử lý</th>
        <th style="width:12%;">Kết quả</th>
      </tr>
    </thead>
    <tbody>{"".join(table_rows_html)}</tbody>
  </table>
</div>
"""


def render_metrics_strip() -> str:
    """Render 4-column editorial KPI summary strip for Tab 3."""
    return f"""
<div class="lm-ed-bar">
  <div class="lm-ed-item">
    <div class="lm-ed-k">Public Leaderboard (V7)</div>
    <div class="lm-ed-v">49.60</div>
    <div class="lm-ed-sub">+23.80 so với Baseline 25.80</div>
  </div>
  <div class="lm-ed-item">
    <div class="lm-ed-k">Private Evaluation</div>
    <div class="lm-ed-v">{PRIVATE_BENCHMARK_METRICS['final_private']:.2f}</div>
    <div class="lm-ed-sub">+{PRIVATE_BENCHMARK_METRICS['asr_debug_delta']:.2f} sau sửa lỗi nạp ASR</div>
  </div>
  <div class="lm-ed-item">
    <div class="lm-ed-k">Ngân sách tham số</div>
    <div class="lm-ed-v">4.8B</div>
    <div class="lm-ed-sub">Qwen3-4B + Whisper (&lt; 6B Offline)</div>
  </div>
  <div class="lm-ed-item">
    <div class="lm-ed-k">Huấn luyện L4 (9.216 tok)</div>
    <div class="lm-ed-v">{L4_PEAK_CHUNKED_VRAM_GIB} GiB</div>
    <div class="lm-ed-sub">Giới hạn {L4_TOTAL_VRAM_GIB} GiB · Loss 0.01953</div>
  </div>
</div>
"""


def render_benchmark_table(rows: list[dict[str, Any]]) -> str:
    """Render reproducible synthetic CPU benchmark comparison table."""
    evo_rows_html = []
    for er in rows:
        v7_col = str(er.get("Bản nộp thi (V7)") or "—")
        sf_col = str(er.get("Kiến trúc Schema-First") or "—")
        evo_rows_html.append(
            "<tr>"
            f'<td>{html.escape(str(er.get("Hạng mục kiểm thử (Synthetic CPU)", "")))}</td>'
            f'<td class="num lm-cell-muted">{html.escape(str(er.get("LLM Thô", "—")))}</td>'
            f'<td class="num lm-cell-secondary">{html.escape(v7_col)}</td>'
            f'<td class="num lm-col-highlight">{html.escape(sf_col)}</td>'
            "</tr>"
        )
    return f"""
<div class="lm-table-wrap">
  <table class="lm-table">
    <thead>
      <tr>
        <th style="width:46%;">Hạng mục kiểm thử (Bộ tổng hợp CPU)</th>
        <th class="num" style="width:18%;">LLM Thô</th>
        <th class="num" style="width:18%;">Bản nộp thi (V7)</th>
        <th class="num lm-col-highlight" style="width:18%;">Kiến trúc Schema-First</th>
      </tr>
    </thead>
    <tbody>{"".join(evo_rows_html)}</tbody>
  </table>
</div>
<div class="lm-caption">Tái lập trực tiếp trên CPU bằng lệnh: <code>python3 scripts/benchmarks/benchmark_schema_guardrails.py</code></div>
"""


def render_architecture_table(layers: list[dict[str, str]], case_study_url: str) -> str:
    """Render 5-layer offline architecture table."""
    arch_rows_html = []
    for layer in layers:
        arch_rows_html.append(
            "<tr>"
            f'<td class="lm-cell-nowrap-strong">{html.escape(layer["layer"])}</td>'
            f'<td class="lm-cell-code">{html.escape(layer["component"])}</td>'
            f'<td class="lm-cell-secondary">{html.escape(layer["role"])}</td>'
            "</tr>"
        )
    return f"""
<div class="lm-table-wrap">
  <table class="lm-table">
    <thead>
      <tr>
        <th style="width:22%;">Tầng xử lý</th>
        <th style="width:32%;">Thành phần cốt lõi</th>
        <th style="width:46%;">Tác dụng thực tế</th>
      </tr>
    </thead>
    <tbody>{"".join(arch_rows_html)}</tbody>
  </table>
</div>
<div class="lm-caption">Chi tiết thiết kế hệ thống &amp; phân tích lỗi hậu cuộc thi: <a class="lm-link-inline" href="{html.escape(case_study_url)}" target="_blank" rel="noopener noreferrer">docs/ARCHITECTURE_CASE_STUDY.md ↗</a></div>
"""


def _plotly_editorial(fig: go.Figure, height: int = 285) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", family="Inter, sans-serif", size=12),
        title_font=dict(size=13, color="#0F172A"),
        height=height,
        margin=dict(l=30, r=14, t=44, b=30),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E6E8EC", zeroline=False, fixedrange=True)
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#E6E8EC", zeroline=False, fixedrange=True)
    return fig


def build_public_progression_chart() -> go.Figure:
    """Build Public Leaderboard progression chart with locked zoom and Vietnamese tooltip."""
    df_prog = pd.DataFrame(SCORE_PROGRESSION)
    fig_s = px.line(
        df_prog,
        x="version",
        y="score",
        markers=True,
        text="score",
        title="Tiến trình điểm Public qua các phiên bản",
        color_discrete_sequence=["#0068FF"],
    )
    fig_s.update_traces(
        line=dict(width=2.6),
        marker=dict(size=7, color="#0068FF"),
        textposition="top center",
        hovertemplate="<b>%{x}</b><br>Điểm Public: %{y:.2f}<extra></extra>",
    )
    fig_s.update_yaxes(range=[20, 56], title="Điểm Public")
    fig_s.update_xaxes(title="")
    return _plotly_editorial(fig_s, height=285)


def build_loss_convergence_chart() -> go.Figure:
    """Build SFT V7 loss curve using non-color-only encoding (dash + marker shape)."""
    df_loss = pd.DataFrame(V7_LOSS_CURVE)
    fig_l = go.Figure()
    fig_l.add_trace(
        go.Scatter(
            x=df_loss["step"],
            y=df_loss["train_loss"],
            mode="lines+markers",
            name="Train Loss",
            line=dict(color="#64748B", width=2.0, dash="dash"),
            marker=dict(size=6, symbol="circle-open"),
            hovertemplate="<b>Step %{x}</b><br>%{fullData.name}: %{y:.5f}<extra></extra>",
        )
    )
    fig_l.add_trace(
        go.Scatter(
            x=df_loss["step"],
            y=df_loss["val_loss"],
            mode="lines+markers",
            name="Validation Loss (201 mẫu)",
            line=dict(color="#0068FF", width=2.8),
            marker=dict(size=6, symbol="circle"),
            hovertemplate="<b>Step %{x}</b><br>%{fullData.name}: %{y:.5f}<extra></extra>",
        )
    )
    fig_l.add_hline(
        y=V6_BEST_VAL_LOSS,
        line_dash="dot",
        line_color="#64748B",
        annotation_text=f"Mốc V6 ({V6_BEST_VAL_LOSS})",
        annotation_position="bottom left",
    )
    fig_l.update_layout(
        title="Hội tụ SFT V7 trên 1 GPU L4 (9.216 token)",
        xaxis_title="Step",
        yaxis_title="Cross-Entropy Loss",
        legend=dict(
            x=0.98,
            y=0.96,
            xanchor="right",
            yanchor="top",
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#E6E8EC",
            borderwidth=1,
        ),
    )
    fig_l = _plotly_editorial(fig_l, height=285)
    fig_l.update_layout(margin=dict(l=34, r=14, t=48, b=32))
    return fig_l
