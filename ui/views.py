"""Interactive tab views and session state handlers for LifeMate Workbench."""
from __future__ import annotations

import html
from collections.abc import MutableMapping
from typing import Any

import streamlit as st

from demo.scenarios import (
    SCENARIO_CATALOG,
    get_architecture_layers_vi,
    get_benchmark_comparison_rows,
    run_audit_suite_vi,
    run_workbench_turn,
)
from ui.components import (
    build_loss_convergence_chart,
    build_public_progression_chart,
    fmt_vnd,
    render_architecture_table,
    render_audit_table,
    render_benchmark_table,
    render_chat_panel,
    render_execution_rail,
    render_metrics_strip,
    render_state_card,
)

GITHUB_REPO_URL = "https://github.com/Phongkarazz/lifemate-vietnamese-voice-agent"
CASE_STUDY_URL = f"{GITHUB_REPO_URL}/blob/main/docs/ARCHITECTURE_CASE_STUDY.md"

PRESET_CHIPS: list[tuple[str, str]] = [
    ("fintech_bill_fallback", "Trả tiền điện"),
    ("food_menu_dependency", "Đặt phở"),
    ("spoken_id_read_before_write", "Mua siêu thị"),
    ("conditional_weather_guard", "Nhắc thời tiết"),
]


def init_workbench_state() -> None:
    """Initialize required Streamlit session state keys cleanly."""
    defaults: dict[str, Any] = {
        "workbench_hint": "fintech_bill_fallback",
        "workbench_active_text": SCENARIO_CATALOG["fintech_bill_fallback"]["utterance"],
        "composer_input": "",
        "composer_empty_notice": False,
        "workbench_guard": True,
        "wb_wallet": 120_000,
        "wb_rain": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset_chip(sid: str) -> None:
    """Activate a preset scenario chip and reset the composer cleanly."""
    st.session_state["workbench_hint"] = sid
    st.session_state["workbench_active_text"] = SCENARIO_CATALOG[sid]["utterance"]
    st.session_state["composer_input"] = ""
    st.session_state["composer_empty_notice"] = False


def handle_composer_submit(state: MutableMapping[str, Any]) -> None:
    """Process composer form submission while guarding against blank input."""
    typed = str(state.get("composer_input") or "").strip()
    if not typed:
        state["composer_empty_notice"] = True
        return
    state["workbench_active_text"] = typed
    state["workbench_hint"] = None
    state["composer_input"] = ""
    state["composer_empty_notice"] = False


def _on_submit_composer() -> None:
    handle_composer_submit(st.session_state)


def render_experience_tab() -> None:
    """Render Tab 1: Split-pane consumer conversation & live execution inspector."""
    turn_res = run_workbench_turn(
        st.session_state["workbench_active_text"],
        scenario_hint=st.session_state.get("workbench_hint"),
        guardrail_enabled=bool(st.session_state.get("workbench_guard", True)),
        wallet_balance=int(st.session_state.get("wb_wallet", 120_000)),
        tomorrow_rain=bool(st.session_state.get("wb_rain", False)),
    )
    active_sid = turn_res.get("scenario_id")

    col_chat, col_insp = st.columns([1.15, 0.95], gap="large")

    with col_chat:
        chip_cols = st.columns(len(PRESET_CHIPS), gap="small")
        for col, (sid, chip_label) in zip(chip_cols, PRESET_CHIPS):
            col.button(
                chip_label,
                key=f"chip_{sid}",
                type="primary" if active_sid == sid else "secondary",
                width="stretch",
                on_click=apply_preset_chip,
                args=(sid,),
            )

        st.markdown(render_chat_panel(turn_res), unsafe_allow_html=True)

        with st.form("composer_form", clear_on_submit=False):
            c_inp, c_btn = st.columns([4.4, 1.15], gap="small")
            with c_inp:
                st.text_input(
                    "Nhập câu lệnh tiếng Việt",
                    key="composer_input",
                    label_visibility="collapsed",
                    placeholder="Nhập câu lệnh bất kỳ (VD: Đặt tô phở 65k lúc 6h30 mai)...",
                )
            with c_btn:
                st.form_submit_button("Gửi lệnh", width="stretch", on_click=_on_submit_composer)

        if st.session_state.get("composer_empty_notice"):
            st.markdown(
                '<div class="lm-composer-empty-warn" role="status">'
                "Vui lòng nhập câu lệnh tiếng Việt trước khi bấm «Gửi lệnh» (hoặc chọn một kịch bản mẫu ở trên)."
                "</div>",
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div class="lm-composer-help">'
            "Hỗ trợ số tiền bằng chữ (hai triệu rưỡi) và mốc giờ tương đối (sáu rưỡi ngày mai)."
            "</div>",
            unsafe_allow_html=True,
        )

    with col_insp:
        h_left, h_right = st.columns([1.45, 1.0])
        with h_left:
            st.markdown('<div class="lm-sec-head lm-sec-head-tight">Trình theo dõi thực thi</div>', unsafe_allow_html=True)
        with h_right:
            st.toggle("Kiểm soát thực thi", key="workbench_guard")

        toggle_hint = (
            "Thử tắt công tắc để xem mô hình thô xử lý thế nào khi không có lớp kiểm soát."
            if turn_res["guardrail_enabled"]
            else "Đang chạy không kiểm soát — bật lại để so sánh cách hệ thống tự bảo vệ."
        )
        st.markdown(f'<div class="lm-guard-hint">{html.escape(toggle_hint)}</div>', unsafe_allow_html=True)

        if active_sid == "fintech_bill_fallback":
            cur_w = int(st.session_state.get("wb_wallet", 120_000))
            st.markdown(
                f'<div class="lm-sim-label">Số dư Ví điện tử giả lập: <span class="lm-sim-strong">{fmt_vnd(cur_w)}</span></div>',
                unsafe_allow_html=True,
            )
            st.slider(
                "Số dư Ví điện tử giả lập",
                min_value=0,
                max_value=600_000,
                step=30_000,
                key="wb_wallet",
                label_visibility="collapsed",
            )
        elif active_sid == "conditional_weather_guard":
            st.toggle("Giả lập ngày mai có mưa", key="wb_rain")

        st.markdown(render_state_card(turn_res["state_rows"]), unsafe_allow_html=True)
        st.markdown(render_execution_rail(turn_res["steps"]), unsafe_allow_html=True)

        with st.expander(f"Chi tiết kỹ thuật · Hash {turn_res['initial_hash']} → {turn_res['final_hash']}"):
            st.caption(
                f"Định tuyến Top-K: {', '.join(turn_res['nlp']['recommended_apps'])} "
                f"(giảm {turn_res['nlp']['char_savings_pct']}% ngữ cảnh)"
            )
            st.json(turn_res["final_state"])


def render_safety_audit_tab() -> None:
    """Render Tab 2: 7-scenario live CPU execution safety audit console."""
    audit = run_audit_suite_vi()

    a_left, a_right = st.columns([4.3, 1.0])
    with a_left:
        st.markdown(
            f'<div class="lm-summary-bar"><strong>{audit["passed"]} / {audit["total"]} kịch bản đạt an toàn</strong> '
            f'&nbsp;·&nbsp; 0% chặn oan trên hội thoại cũ &nbsp;·&nbsp; Chạy trực tiếp trên CPU ({audit["elapsed_ms"]:.2f} ms)</div>',
            unsafe_allow_html=True,
        )
    with a_right:
        st.button("Chạy lại kiểm thử", key="rerun_audit", width="stretch")

    st.markdown(render_audit_table(audit["rows"]), unsafe_allow_html=True)

    with st.expander("Nguyên lý xác thực theo JSON Schema"):
        st.markdown(
            "- **Tra cứu trước khi ghi & Tách khóa ngoại:** Chặn mã tự đoán từ giọng nói (V21, SP204) và ngăn nhầm lẫn giữa khóa ngoại (`hotel_id`) với mã đặt chỗ chính (`booking_id`), nhưng vẫn cho phép tái sử dụng đúng ID hợp lệ từ lịch sử hội thoại cũ.\n"
            "- **Ràng buộc suy diễn trực tiếp từ JSON Schema:** Kiểm tra `x-one-of`, giới hạn sức chứa (`max_guests`), khoảng ngày (`check_in < check_out`), thực đơn bắt buộc trước khi đặt món, và điều kiện hoàn đơn.\n"
            "- **Bảo vệ giao dịch tài chính xác định:** Đối chiếu số dư thật giữa Ví điện tử và Ngân hàng trước khi ghi nhận thanh toán; tự động chặn SMS báo thành công giả nếu giao dịch thất bại."
        )


def render_telemetry_tab() -> None:
    """Render Tab 3: Competition metrics, SFT convergence curves, and CPU benchmarks."""
    st.markdown(render_metrics_strip(), unsafe_allow_html=True)

    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        st.plotly_chart(build_public_progression_chart(), width="stretch", config={"displayModeBar": False})
    with c_right:
        st.plotly_chart(build_loss_convergence_chart(), width="stretch", config={"displayModeBar": False})

    st.markdown('<div class="lm-sec-head">Đánh giá mở rộng hậu cuộc thi (CPU)</div>', unsafe_allow_html=True)
    st.markdown(render_benchmark_table(get_benchmark_comparison_rows()), unsafe_allow_html=True)

    st.markdown('<div class="lm-sec-head">Kiến trúc 5 tầng &amp; Tối ưu bộ nhớ GPU</div>', unsafe_allow_html=True)
    st.markdown(render_architecture_table(get_architecture_layers_vi(), CASE_STUDY_URL), unsafe_allow_html=True)
