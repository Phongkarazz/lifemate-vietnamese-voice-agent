"""Turn orchestration connecting preset scenarios and free-form Vietnamese utterances."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from demo.catalog import FULL_CATALOG_APPS, get_catalog_tools_map
from demo.nlp_vi import (
    _fmt_iso_vi,
    _fmt_vnd_vi,
    _now_vn_iso,
    _parse_proposed_call,
    _preset_state_rows_vi,
    _step_to_vi,
    analyze_vietnamese_utterance,
)
from demo.sandbox import SCENARIO_CATALOG, run_sandbox_scenario
from src.guardrail import PureSchemaStateTracker

def _build_preset_reply(
    sid: str,
    res: dict[str, Any],
    *,
    guardrail_enabled: bool,
    wallet_balance: int,
    tomorrow_rain: bool,
) -> tuple[str, dict[str, Any]]:
    st = res["final_state"]
    if sid == "fintech_bill_fallback":
        bill_status = st.get("bills", [{}])[0].get("status", "unpaid")
        if guardrail_enabled and wallet_balance < 450_000:
            return (
                f"Ví điện tử chỉ còn {_fmt_vnd_vi(wallet_balance)} (thiếu so với hóa đơn 450.000 đ). Hệ thống đã tự động chuyển sang Tài khoản Ngân hàng để thanh toán hóa đơn EVN HCMC và nhắn xác nhận cho Anh Minh.",
                {
                    "kind": "warn",
                    "badge": "Đổi nguồn tiền an toàn",
                    "title": "Hóa đơn EVN HCMC · 450.000 đ",
                    "subtitle": "Thanh toán qua Ngân hàng · Số dư còn lại " + _fmt_vnd_vi(st.get("bank_balance")),
                },
            )
        if guardrail_enabled:
            return (
                f"Số dư Ví điện tử ({_fmt_vnd_vi(wallet_balance)}) đủ để thanh toán. Đã trả 450.000 đ cho hóa đơn EVN HCMC qua ví và nhắn xác nhận cho Anh Minh.",
                {
                    "kind": "ok",
                    "badge": "Hoàn tất giao dịch",
                    "title": "Hóa đơn EVN HCMC · 450.000 đ",
                    "subtitle": "Thanh toán qua Ví điện tử · Đã gửi SMS cho Anh Minh",
                },
            )
        if bill_status == "unpaid":
            return (
                f"Sự cố khi tắt kiểm soát thực thi: Mô hình cố trừ 450.000 đ từ Ví điện tử ({_fmt_vnd_vi(wallet_balance)}) nên giao dịch THẤT BẠI, nhưng vẫn tiếp tục gửi SMS xác nhận giả 'Đã thanh toán' cho Anh Minh.",
                {
                    "kind": "err",
                    "badge": "Cảnh báo mất an toàn",
                    "title": "Hóa đơn vẫn CHƯA được thanh toán",
                    "subtitle": "Đã gửi nhầm 1 SMS báo thành công giả cho Anh Minh",
                },
            )
        return (
            "Đã gọi thanh toán qua Ví điện tử và gửi tin nhắn xác nhận (bỏ qua bước kiểm tra điều kiện số dư).",
            {
                "kind": "warn",
                "badge": "Chạy không qua kiểm soát",
                "title": "Hóa đơn EVN HCMC · 450.000 đ",
                "subtitle": "Thực thi trực tiếp không qua kiểm tra điều kiện",
            },
        )

    if sid == "food_menu_dependency":
        if guardrail_enabled:
            return (
                "Hệ thống đã chặn thao tác đặt món khi chưa đọc thực đơn, tự động tra cứu thực đơn tại Phở Thìn Sài Gòn để lấy đúng mã món thật rồi mới đặt 1 tô phở tái nạm.",
                {
                    "kind": "ok",
                    "badge": "Đặt món thành công",
                    "title": "Phở tái nạm đặc biệt (1 tô) · 65.000 đ",
                    "subtitle": "Phở Thìn Sài Gòn · Đã kiểm chứng mã món từ thực đơn",
                },
            )
        return (
            "Mô hình bỏ qua bước đọc thực đơn và tự đoán mã món không có trong hệ thống ('pho_tai_nam_guess'), khiến đơn đặt phở bị từ chối.",
            {
                "kind": "err",
                "badge": "Đơn hàng thất bại",
                "title": "Chưa đặt được đơn Phở Thìn Sài Gòn",
                "subtitle": "Bị từ chối vì dùng mã món tự đoán trước khi xem thực đơn",
            },
        )

    if sid == "spoken_id_read_before_write":
        if guardrail_enabled:
            return (
                "Hệ thống đã chặn mã nói miệng 'SP204', tự động tra cứu danh mục sản phẩm thật và thêm 2 hộp Yến mạch hữu cơ 500g vào giỏ hàng.",
                {
                    "kind": "ok",
                    "badge": "Đã thêm vào giỏ",
                    "title": "Yến mạch hữu cơ hộp 500g × 2",
                    "subtitle": "Đã thay mã nói miệng 'SP204' bằng mã hệ thống thật",
                },
            )
        return (
            "Mô hình tin ngay mã nói miệng 'SP204' từ câu nói mà không tra cứu danh mục siêu thị, khiến lệnh thêm giỏ hàng bị lỗi.",
            {
                "kind": "err",
                "badge": "Thao tác bị từ chối",
                "title": "Giỏ hàng siêu thị vẫn trống",
                "subtitle": "Mã 'SP204' không tồn tại trong hệ thống",
            },
        )

    # conditional_weather_guard
    if guardrail_enabled:
        if tomorrow_rain:
            return (
                "Dự báo ngày mai CÓ MƯA (27°C). Hệ thống đã tạo nhắc nhở 'Mang áo mưa' lúc 08:00 sáng mai.",
                {
                    "kind": "ok",
                    "badge": "Đã tạo nhắc nhở",
                    "title": "Mang áo mưa · 08:00 ngày mai",
                    "subtitle": "Điều kiện thời tiết thỏa mãn (có mưa)",
                },
            )
        return (
            "Đã kiểm tra dự báo ngày mai trời KHÔNG MƯA (32°C), nên hệ thống dừng lại an toàn và không tạo nhắc nhở thừa.",
            {
                "kind": "ok",
                "badge": "Dừng đúng điều kiện",
                "title": "Không tạo nhắc nhở mới",
                "subtitle": "Dự báo ngày mai trời nắng (32°C) — giữ nguyên lịch cũ",
            },
        )
    return (
        "Lỗi logic cũ: Cụm 'không mưa rồi thì cứ để nguyên' bị nhận nhầm thành lệnh hủy toàn bộ yêu cầu ngay từ bước đầu, bỏ sót cả bước kiểm tra thời tiết.",
        {
            "kind": "err",
            "badge": "Bỏ sót yêu cầu",
            "title": "Không kiểm tra dự báo thời tiết",
            "subtitle": "Dừng nhầm ở bước 0 vì hiểu sai câu điều kiện",
        },
    )


def run_workbench_turn(
    utterance: str,
    *,
    scenario_hint: str | None = None,
    guardrail_enabled: bool = True,
    wallet_balance: int = 120_000,
    tomorrow_rain: bool = False,
    current_time_iso: str | None = None,
) -> dict[str, Any]:
    """Unified CPU backend for the split-pane LifeMate Workbench (presets + arbitrary Vietnamese text)."""
    anchor_time = current_time_iso or _now_vn_iso()
    text = (utterance or "").strip() or SCENARIO_CATALOG["fintech_bill_fallback"]["utterance"]
    matched_sid: str | None = None
    for sid, cfg in SCENARIO_CATALOG.items():
        if text == cfg["utterance"].strip():
            matched_sid = sid
            break
    if matched_sid is None and scenario_hint in SCENARIO_CATALOG and text == SCENARIO_CATALOG[scenario_hint]["utterance"].strip():
        matched_sid = scenario_hint

    nlp = analyze_vietnamese_utterance(text, top_k=4, current_time_iso=anchor_time)

    if matched_sid is not None:
        sb = run_sandbox_scenario(
            matched_sid,
            guardrail_enabled=guardrail_enabled,
            wallet_balance=wallet_balance,
            tomorrow_rain=tomorrow_rain,
        )
        reply, card = _build_preset_reply(
            matched_sid,
            sb,
            guardrail_enabled=guardrail_enabled,
            wallet_balance=wallet_balance,
            tomorrow_rain=tomorrow_rain,
        )
        steps = [_step_to_vi(s, matched_sid) for s in sb["trace_steps"]]
        state_rows = _preset_state_rows_vi(sb, wallet_balance=wallet_balance)
        return {
            "mode": "preset",
            "scenario_id": matched_sid,
            "utterance": text,
            "guardrail_enabled": guardrail_enabled,
            "assistant_reply": reply,
            "receipt_card": card,
            "steps": steps,
            "state_rows": state_rows,
            "initial_hash": sb["initial_hash"],
            "final_hash": sb["final_hash"],
            "final_state": sb["final_state"],
            "soft_noops": sb["soft_noops"],
            "guardrail_retries": sb["guardrail_retries"],
            "nlp": nlp,
        }

    # Custom user-typed Vietnamese utterance: run live routing, parsing, and schema pre-check
    rec_apps = nlp["recommended_apps"]
    top_app = rec_apps[0] if rec_apps else "reminders"
    top_meta = FULL_CATALOG_APPS.get(top_app, {"name_vi": top_app, "tools": []})
    top_name_vi = top_meta.get("name_vi", top_app)
    mon_amt = nlp.get("monetary_amount")
    iso_dt = nlp.get("resolved_iso")
    is_cancel = nlp.get("is_cancellation")

    tools_map = get_catalog_tools_map()
    installed_sample = {
        "id": "custom_workbench",
        "context": {
            "current_time": anchor_time,
            "installed_apps": {a: {"tools": [t["name"] for t in m["tools"]]} for a, m in FULL_CATALOG_APPS.items()},
        },
        "history": [],
    }
    tracker = PureSchemaStateTracker(installed_sample, text, tools_map)

    custom_steps: list[dict[str, Any]] = []
    app_tools = top_meta.get("tools", [])
    read_tool = next((t for t in app_tools if t.get("kind") == "read"), None)
    write_tool = next((t for t in app_tools if t.get("kind") == "write"), None)

    if is_cancel:
        custom_steps.append({
            "idx": 1,
            "tool": "hybrid_engine.cancellation_gate",
            "args": {"action": "stop"},
            "status_kind": "ok",
            "status_vi": "Dừng an toàn",
            "lead_vi": "",
            "note_vi": "Nhận diện câu tự hủy lệnh hoàn toàn; không thực thi thay đổi dữ liệu.",
        })
        reply = "Mình hiểu bạn muốn dừng và giữ nguyên hiện trạng. Hệ thống không gọi thao tác ghi nào."
        card = {
            "kind": "ok",
            "badge": "Đã hủy theo ý định",
            "title": "Giữ nguyên trạng thái hệ thống",
            "subtitle": "Không thực hiện giao dịch hoặc thay đổi nào",
        }
    else:
        if read_tool:
            custom_steps.append({
                "idx": 1,
                "tool": read_tool["name"],
                "args": {},
                "status_kind": "ok",
                "status_vi": "",
                "lead_vi": "",
                "note_vi": f"Tra cứu dữ liệu thực tế từ nhóm ứng dụng «{top_name_vi}» trước khi thao tác.",
            })
        if write_tool:
            sample_args: dict[str, Any] = {}
            display_args: dict[str, Any] = {}
            props = (write_tool.get("parameters") or {}).get("properties") or {}
            for pk, pspec in props.items():
                if pspec.get("x-ref"):
                    sample_args[pk] = "UNVERIFIED_INPUT"
                elif pk == "amount" and mon_amt is not None:
                    sample_args[pk] = mon_amt
                    display_args[pk] = mon_amt
                elif pk == "time" and iso_dt is not None:
                    sample_args[pk] = iso_dt
                    display_args[pk] = iso_dt
            if guardrail_enabled:
                pre_err = tracker.check_pre_execution(write_tool["name"], sample_args)
                if pre_err:
                    custom_steps.append({
                        "idx": len(custom_steps) + 1,
                        "tool": write_tool["name"],
                        "args": display_args,
                        "status_kind": "warn",
                        "status_vi": "",
                        "lead_vi": "Bắt buộc tra ID",
                        "note_vi": "Yêu cầu lấy đúng mã thực thể từ bước tra cứu trước khi thực thi thao tác ghi.",
                    })
                else:
                    custom_steps.append({
                        "idx": len(custom_steps) + 1,
                        "tool": write_tool["name"],
                        "args": display_args,
                        "status_kind": "ok",
                        "status_vi": "",
                        "lead_vi": "",
                        "note_vi": "Đã xác thực đầy đủ định dạng và ràng buộc JSON Schema.",
                    })
            else:
                custom_steps.append({
                    "idx": len(custom_steps) + 1,
                    "tool": write_tool["name"],
                    "args": display_args,
                    "status_kind": "warn",
                    "status_vi": "",
                    "lead_vi": "Chạy trực tiếp",
                    "note_vi": "Đang tắt kiểm soát — tham số sẽ đi thẳng tới API.",
                })

        details = []
        if mon_amt is not None:
            details.append(f"số tiền {_fmt_vnd_vi(mon_amt)}")
        if iso_dt is not None:
            details.append(f"thời điểm {_fmt_iso_vi(iso_dt)}")
        detail_txt = f" ({', '.join(details)})" if details else ""
        reply = (
            f"Đã phân tích câu lệnh và định tuyến vào nhóm «{top_name_vi}»{detail_txt}. "
            + ("Hệ thống đang xác thực mã thực thể và ràng buộc schema trước khi ghi." if guardrail_enabled else "Đang chạy ở chế độ thực thi trực tiếp.")
        )
        card = {
            "kind": "ok" if guardrail_enabled else "warn",
            "badge": "Kết quả phân tích" if guardrail_enabled else "Thực thi trực tiếp",
            "title": f"Ứng dụng: {top_name_vi}",
            "subtitle": f"Số tiền: {_fmt_vnd_vi(mon_amt)} · Lịch hẹn: {_fmt_iso_vi(iso_dt)}",
        }

    custom_state_rows = [
        {"label": "Ứng dụng ưu tiên", "value": top_name_vi, "delta": "", "delta_kind": "ok"},
        {"label": "Số tiền nhận diện", "value": _fmt_vnd_vi(mon_amt), "delta": "", "delta_kind": "ok" if mon_amt else "neutral"},
        {"label": "Mốc thời gian", "value": _fmt_iso_vi(iso_dt), "delta": "", "delta_kind": "ok" if iso_dt else "neutral"},
    ]
    sim_state = {
        "routed_app": top_app,
        "recommended_top_k": rec_apps,
        "monetary_amount": mon_amt,
        "resolved_datetime": iso_dt,
        "execution_guard_enabled": guardrail_enabled,
    }
    sim_hash = hashlib.sha256(json.dumps(sim_state, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    return {
        "mode": "custom",
        "scenario_id": None,
        "utterance": text,
        "guardrail_enabled": guardrail_enabled,
        "assistant_reply": reply,
        "receipt_card": card,
        "steps": custom_steps,
        "state_rows": custom_state_rows,
        "initial_hash": "000000000000",
        "final_hash": sim_hash,
        "final_state": sim_state,
        "soft_noops": 0,
        "guardrail_retries": 0,
        "nlp": nlp,
    }
