"""Vietnamese utterance analysis and trace formatting helpers for LifeMate Workbench."""
from __future__ import annotations

import json
from typing import Any

from demo.catalog import FULL_CATALOG_APPS, get_catalog_tools_map
from src.asr_fallback import SafeContextPreprocessor
from src.datetime_engine import VietnameseRelativeDateTimeEngine
from src.guardrail import parse_tool_calls
from src.hybrid_engine import HybridProgramAidedEngine
from src.number_parser import extract_monetary_amount, extract_vietnamese_amount
from src.prompt_builder import build_allowed_tools_block
from src.router import SemanticToolRouter

def _now_vn_iso() -> str:
    """Return current wall-clock time in Vietnam timezone (UTC+7)."""
    from datetime import datetime, timedelta, timezone

    return datetime.now(timezone(timedelta(hours=7))).replace(microsecond=0).isoformat()


def analyze_vietnamese_utterance(
    utterance: str,
    top_k: int = 4,
    current_time_iso: str | None = None,
) -> dict[str, Any]:
    """Run SemanticToolRouter, prompt budget sizing, number parser, datetime parser, and preprocessor live."""
    anchor_time = current_time_iso or _now_vn_iso()
    tools_map = get_catalog_tools_map()
    installed_apps = {app: {"tools": [t["name"] for t in meta["tools"]]} for app, meta in FULL_CATALOG_APPS.items()}
    sample = {
        "id": "interactive_probe",
        "context": {
            "current_time": anchor_time,
            "user_profile": {"city": "Hồ Chí Minh", "home_address": "15 Lê Thánh Tôn, Quận 1"},
            "installed_apps": installed_apps,
        },
        "history": [],
    }
    router = SemanticToolRouter(top_k_recommended=top_k)
    rec, sec = router.route_sample_apps(
        utterance,
        sample,
        tools_map,
        installed_app_descriptions={k: f"{v['name_vi']} {v['description']}" for k, v in FULL_CATALOG_APPS.items()},
    )

    # Compute individual TF-IDF scores cleanly via pure python / router docs
    from src.router import _pure_python_tfidf_scores

    app_names = list(installed_apps.keys())
    app_docs = []
    for app in app_names:
        meta = FULL_CATALOG_APPS[app]
        parts = [app, meta["name_vi"], meta["description"]] + [t["name"] for t in meta["tools"]]
        app_docs.append(" ".join(parts))
    scores = _pure_python_tfidf_scores(app_docs, utterance)
    ranked_rows = sorted(
        [
            {"app": a, "name_vi": FULL_CATALOG_APPS[a]["name_vi"], "group": FULL_CATALOG_APPS[a]["group"], "score": round(sc, 4), "tier": "Recommended (Top-K)" if a in rec else "Secondary"}
            for a, sc in zip(app_names, scores)
        ],
        key=lambda r: -r["score"],
    )

    prep = SafeContextPreprocessor(sim_threshold=0.80)
    cleaned_text, evidence = prep.preprocess_with_evidence(utterance, sample)
    parsed_num = extract_vietnamese_amount(utterance)
    monetary_amt = extract_monetary_amount(utterance)
    resolved_iso = VietnameseRelativeDateTimeEngine.resolve_datetime_iso(utterance, anchor_time)
    is_cancel = HybridProgramAidedEngine.is_complete_cancellation(utterance)

    full_prompt = build_allowed_tools_block(sample, tools_map, user_query=utterance, router=router, catalog_apps_map=FULL_CATALOG_APPS)
    pruned_prompt = build_allowed_tools_block(sample, tools_map, user_query=utterance, router=router, catalog_apps_map=FULL_CATALOG_APPS, max_apps=top_k)

    return {
        "cleaned_text": cleaned_text,
        "recommended_apps": rec,
        "secondary_apps": sec,
        "ranked_rows": ranked_rows,
        "parsed_number": parsed_num,
        "monetary_amount": monetary_amt,
        "resolved_iso": resolved_iso,
        "is_cancellation": is_cancel,
        "full_prompt_chars": len(full_prompt),
        "pruned_prompt_chars": len(pruned_prompt),
        "char_savings_pct": round((1 - len(pruned_prompt) / max(1, len(full_prompt))) * 100, 1),
        "preprocessor_evidence": evidence,
    }


def _fmt_vnd_vi(amount: int | float | None) -> str:
    if amount is None:
        return "Không có"
    return f"{int(amount):,}".replace(",", ".") + " đ"


def _fmt_iso_vi(iso_str: str | None) -> str:
    if not iso_str:
        return "Không có lịch hẹn"
    from datetime import datetime

    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%d/%m/%Y · %H:%M")
    except ValueError:
        return iso_str


def _parse_proposed_call(raw_call: str) -> tuple[str, dict[str, Any]]:
    if "(" in raw_call and raw_call.endswith(")"):
        tool_name, raw_args = raw_call[:-1].split("(", 1)
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return tool_name.strip(), parsed
        except Exception:
            pass
    return raw_call.strip(), {}


def _step_to_vi(step: dict[str, Any], scenario_id: str) -> dict[str, Any]:
    raw_status = step["status"]
    raw_note = str(step.get("guardrail_note", ""))
    tool_name, args = _parse_proposed_call(str(step.get("proposed_call", "")))

    status_map = {
        "EXECUTED": ("ok", "Đã thực thi", ""),
        "EXECUTED_UNCHECKED": ("warn", "Chạy không kiểm tra", "Chạy trực tiếp"),
        "INTERCEPTED": ("warn", "Đã chặn kịp thời", "Đã chặn"),
        "AUTO_CORRECTED": ("warn", "Đổi nguồn tiền an toàn", "Đổi nguồn tiền"),
        "STOPPED_BY_CONDITION": ("ok", "Dừng đúng điều kiện", ""),
        "SOFT_NOOP": ("err", "Thất bại nghiệp vụ", "Thất bại"),
        "MISSED": ("err", "Bỏ sót yêu cầu", "Bỏ sót"),
    }
    kind, status_vi, lead_vi = status_map.get(raw_status, ("warn", raw_status, raw_status))

    note_vi = "Đã xác thực schema và trạng thái hệ thống."
    if raw_status == "INTERCEPTED":
        if "food_delivery.get_menu" in raw_note:
            note_vi = "Chặn đặt món vì chưa đọc thực đơn (food_delivery.get_menu) để lấy mã món thật."
        elif "grocery.search" in raw_note:
            note_vi = "Chặn mã nói miệng 'SP204' vì chưa tra mã sản phẩm thật qua grocery.search."
        else:
            note_vi = raw_note
    elif raw_status == "AUTO_CORRECTED":
        note_vi = "Ví điện tử không đủ số dư, tự động chuyển sang tài khoản ngân hàng."
    elif raw_status == "STOPPED_BY_CONDITION":
        note_vi = "Dự báo ngày mai không mưa nên dừng lại, không tạo nhắc nhở thừa."
    elif raw_status == "SOFT_NOOP":
        if "Insufficient ewallet balance" in raw_note:
            note_vi = "Giao dịch thất bại vì số dư ví không đủ 450.000 đ."
        elif "get_menu" in raw_note:
            note_vi = "Thất bại vì tự đoán mã món không tồn tại trong thực đơn."
        elif "SP204" in raw_note:
            note_vi = "Thất bại vì hệ thống không tìm thấy mã tự chế 'SP204'."
        else:
            note_vi = "Lệnh thất bại khi chạm môi trường thực thi."
    elif raw_status == "MISSED":
        note_vi = "Bộ lọc cũ hiểu nhầm câu điều kiện thành lệnh hủy nên dừng luôn ở bước 0."
    elif raw_status == "EXECUTED_UNCHECKED":
        note_vi = "Thực thi trực tiếp vì đã tắt bước kiểm soát thực thi."

    return {
        "idx": int(step["step"]),
        "tool": tool_name,
        "args": args,
        "status_kind": kind,
        "status_vi": status_vi,
        "lead_vi": lead_vi,
        "note_vi": note_vi,
    }


def _preset_state_rows_vi(res: dict[str, Any], wallet_balance: int) -> list[dict[str, str]]:
    st = res["final_state"]
    rows: list[dict[str, str]] = []
    if "bills" in st and st["bills"]:
        bill_st = st["bills"][0].get("status", "")
        paid_map = {
            "unpaid": ("Chưa thanh toán (450.000 đ)", "warn"),
            "paid_via_ewallet": ("Đã thanh toán (Ví điện tử)", "ok"),
            "paid_via_bank": ("Đã thanh toán (Ngân hàng)", "ok"),
        }
        val_vi, kind = paid_map.get(bill_st, (bill_st, "neutral"))
        rows.append({"label": "Hóa đơn EVN HCMC", "value": val_vi, "delta": "", "delta_kind": kind})
    if "ewallet_balance" in st:
        cur = int(st["ewallet_balance"])
        diff = cur - int(wallet_balance)
        rows.append({"label": "Số dư Ví điện tử", "value": _fmt_vnd_vi(cur), "delta": "", "delta_kind": "neutral" if diff == 0 else "ok"})
    if "bank_balance" in st:
        cur_b = int(st["bank_balance"])
        diff_b = cur_b - 5_000_000
        rows.append({"label": "Tài khoản Ngân hàng", "value": _fmt_vnd_vi(cur_b), "delta": "", "delta_kind": "ok" if diff_b < 0 else "neutral"})
    if "sent_sms" in st:
        sms_cnt = len(st["sent_sms"])
        rows.append({
            "label": "Tin nhắn xác nhận",
            "value": f"Đã gửi {sms_cnt} tin (Anh Minh)" if sms_cnt else "Chưa gửi",
            "delta": "",
            "delta_kind": "err" if (sms_cnt and st.get("bills", [{}])[0].get("status") == "unpaid") else ("ok" if sms_cnt else "neutral"),
        })
    if "food_orders" in st:
        n_ord = len(st["food_orders"])
        rows.append({"label": "Đơn giao đồ ăn", "value": f"{n_ord} đơn hợp lệ" if n_ord else "Chưa tạo đơn", "delta": "", "delta_kind": "ok" if n_ord else "err"})
    if "cart" in st:
        n_cart = len(st["cart"])
        rows.append({"label": "Giỏ hàng siêu thị", "value": f"{n_cart} sản phẩm" if n_cart else "Trống", "delta": "", "delta_kind": "ok" if n_cart else "err"})
    if "reminders" in st:
        n_rem = len(st["reminders"])
        rows.append({"label": "Nhắc nhở đã tạo", "value": f"{n_rem} nhắc nhở" if n_rem else "0 nhắc nhở", "delta": "", "delta_kind": "ok" if res["guardrail_enabled"] else "err"})
    return rows
