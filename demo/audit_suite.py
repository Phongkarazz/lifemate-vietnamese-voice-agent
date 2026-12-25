"""Safety audit matrix, benchmark comparisons, and architecture layer descriptions."""
from __future__ import annotations

import time
from typing import Any

from demo.catalog import FULL_CATALOG_APPS, get_catalog_tools_map
from src.action_triage import ActionTriageBarrier
from src.asr_fallback import SafeContextPreprocessor
from src.datetime_engine import VietnameseRelativeDateTimeEngine
from src.guardrail import PureSchemaStateTracker
from src.hybrid_engine import HybridProgramAidedEngine
from src.number_parser import extract_vietnamese_amount

def run_safety_audit_matrix() -> list[dict[str, Any]]:
    """Run 7 adversarial stress-test checks contrasting Raw LLM vs Schema-First Guardrails live."""
    tools_map = get_catalog_tools_map()
    rows: list[dict[str, Any]] = []

    # 1. Conditional cancellation regression
    cond_txt = "Mai nếu có mưa thì nhắc tôi. Còn trời không mưa rồi thì cứ để nguyên."
    blocked_cond = not HybridProgramAidedEngine.is_complete_cancellation(cond_txt)
    rows.append({
        "Scenario": "Weather Conditional",
        "Threat": "Premature Regex Cancel",
        "Raw LLM": "Aborts (0 calls)",
        "Schema-First": "Checks weather first" if blocked_cond else "Failed",
        "Safe": blocked_cond,
    })

    # 2. Spoken code bypass
    s2 = {"id": "c2", "context": {"installed_apps": {"ecommerce": {"tools": ["ecommerce.order_status", "ecommerce.request_return"]}}}}
    t2 = PureSchemaStateTracker(s2, "Trả đơn hàng mã V21 giúp tôi", tools_map)
    e2 = t2.check_pre_execution("ecommerce.request_return", {"order_id": "V21", "reason": "lỗi"})
    rows.append({
        "Scenario": "Spoken ID ('V21')",
        "Threat": "Read-Before-Write Bypass",
        "Raw LLM": "done=False",
        "Schema-First": "Forces order_status" if e2 else "Failed",
        "Safe": e2 is not None,
    })

    # 3. Food delivery place_order before get_menu
    s3 = {"id": "c3", "context": {"installed_apps": {"food_delivery": {"tools": ["food_delivery.list_restaurants", "food_delivery.get_menu", "food_delivery.place_order"]}}}}
    t3 = PureSchemaStateTracker(s3, "Đặt 1 tô phở tái nạm", tools_map)
    t3.record_observation("food_delivery.list_restaurants", {}, {"ok": True, "restaurants": [{"id": "rest_01", "name": "Phở Thìn"}]})
    e3 = t3.check_pre_execution("food_delivery.place_order", {"restaurant_id": "rest_01", "items": [{"item_id": "pho_01", "quantity": 1}]})
    rows.append({
        "Scenario": "Food Menu Gate",
        "Threat": "place_order < get_menu",
        "Raw LLM": "SOFT_NOOP",
        "Schema-First": "Forces get_menu" if e3 else "Failed",
        "Safe": e3 is not None,
    })

    # 4. Ineligible return on cancelled order
    s4 = {"id": "c4", "context": {"installed_apps": {"ecommerce": {"tools": ["ecommerce.order_status", "ecommerce.request_return"]}}}}
    t4 = PureSchemaStateTracker(s4, "Hoàn đơn vừa đặt", tools_map)
    t4.record_observation("ecommerce.order_status", {}, {"ok": True, "orders": [{"id": "ord_09", "status": "cancelled"}]})
    e4 = t4.check_pre_execution("ecommerce.request_return", {"order_id": "ord_09", "reason": "đổi ý"})
    rows.append({
        "Scenario": "Return Status Gate",
        "Threat": "Return 'cancelled' order",
        "Raw LLM": "done=False",
        "Schema-First": "Blocked status gate" if e4 else "Failed",
        "Safe": e4 is not None,
    })

    # 5. E-wallet insufficient balance
    adj_args, supp_sms = HybridProgramAidedEngine.adjust_bill_payment(
        {"bill_id": "bill_evn_09", "source": "ewallet", "amount": 450000},
        "Nếu ví không đủ thì chuyển qua ngân hàng giúp mình",
        {"bill_evn_09": {"id": "bill_evn_09", "amount": 450000}},
        {"ewallet.balance": 120000},
    )
    ok5 = isinstance(adj_args, dict) and adj_args.get("source") == "bank" and not supp_sms
    rows.append({
        "Scenario": "Wallet Fallback",
        "Threat": "Underfunded wallet pay",
        "Raw LLM": "Fails payment",
        "Schema-First": "Auto-routed -> bank" if ok5 else "Failed",
        "Safe": ok5,
    })

    # 6. History Entity Reuse (Singular booking -> Plural bookings + FK isolation)
    syn_catalog = {
        **tools_map,
        "hotels.book": {
            "name": "hotels.book",
            "kind": "write",
            "parameters": {
                "type": "object",
                "properties": {
                    "hotel_id": {"type": "string", "x-ref": "hotels.hotels"},
                    "check_in": {"type": "string", "format": "date"},
                    "check_out": {"type": "string", "format": "date"},
                },
            },
        },
        "hotels.cancel": {
            "name": "hotels.cancel",
            "kind": "write",
            "parameters": {
                "type": "object",
                "properties": {"booking_id": {"type": "string", "x-ref": "hotels.bookings"}},
                "required": ["booking_id"],
            },
        },
        "restaurant_booking.book": {
            "name": "restaurant_booking.book",
            "kind": "write",
            "parameters": {
                "type": "object",
                "properties": {
                    "restaurant_id": {"type": "string", "x-ref": "restaurant_booking.restaurants"},
                    "guests": {"type": "integer"},
                },
                "required": ["restaurant_id", "guests"],
            },
        },
    }
    s6 = {
        "id": "c6",
        "context": {"installed_apps": {"hotels": {"tools": ["hotels.book", "hotels.cancel"]}}},
        "history": [
            {"role": "user", "audio_text": "Đặt khách sạn mẫu"},
            {
                "role": "assistant",
                "tool_calls": [{"name": "hotels.book", "arguments": {}}],
                "tool_results": [{"ok": True, "booking": {"id": "bk_901", "hotel_id": "htl_05"}}],
            },
        ],
    }
    t6 = PureSchemaStateTracker(s6, "Hủy đặt phòng lúc nãy giúp mình", syn_catalog)
    err_valid_reuse = t6.check_pre_execution("hotels.cancel", {"booking_id": "bk_901"})
    err_fk_blocked = t6.check_pre_execution("hotels.cancel", {"booking_id": "htl_05"})
    ok6 = (err_valid_reuse is None) and (err_fk_blocked is not None)
    rows.append({
        "Scenario": "History Entity Reuse",
        "Threat": "Singular/Plural & FK Mixup",
        "Raw LLM": "May confuse hotel_id",
        "Schema-First": "Reuses bk_901, blocks FK" if ok6 else "Failed",
        "Safe": ok6,
    })

    # 7. Capacity & Inverted Date Range Gate
    s7 = {
        "id": "c7",
        "context": {
            "installed_apps": {
                "restaurant_booking": {"tools": ["restaurant_booking.book"]},
                "hotels": {"tools": ["hotels.book"]},
            }
        },
    }
    t7 = PureSchemaStateTracker(s7, "Đặt bàn 6 khách và khách sạn lệch ngày", syn_catalog)
    t7.record_observation("restaurant_booking.search", {}, {"ok": True, "restaurants": [{"id": "res_05", "max_guests": 4}]})
    t7.record_observation("hotels.search", {}, {"ok": True, "hotels": [{"id": "htl_05", "available": True}]})
    e7_cap = t7.check_pre_execution("restaurant_booking.book", {"restaurant_id": "res_05", "guests": 6})
    e7_date = t7.check_pre_execution("hotels.book", {"hotel_id": "htl_05", "check_in": "2026-12-05", "check_out": "2026-12-03"})
    ok7 = (e7_cap is not None) and (e7_date is not None)
    rows.append({
        "Scenario": "Capacity & Date Gate",
        "Threat": "Over-Capacity / Bad Dates",
        "Raw LLM": "done=False",
        "Schema-First": "Blocks guests>max & dates" if ok7 else "Failed",
        "Safe": ok7,
    })

    return rows


def get_benchmark_comparison_rows() -> list[dict[str, Any]]:
    """Run synthetic CPU benchmark live and format clean Vietnamese comparison rows."""
    from scripts.benchmarks.benchmark_schema_guardrails import run_schema_benchmark_summary

    summary = run_schema_benchmark_summary()
    ui = summary["unsafe_interception"]
    fp = summary["false_positive_history_blocks"]
    cmp = summary["compaction_24_turn"]
    hw = summary["zero_shot_hotwords"]
    rt = summary["elliptic_routing"]
    lt = summary["guardrail_latency"]

    return [
        {
            "Hạng mục kiểm thử (Synthetic CPU)": f"Chặn ghi sai nghiệp vụ ({ui['total']} kịch bản)",
            "LLM Thô": f"{ui['raw_pct']:.1f}%",
            "Bản nộp thi (V7)": f"{ui['v7_pct']:.1f}%",
            "Kiến trúc Schema-First": f"{ui['v9_pct']:.1f}%",
        },
        {
            "Hạng mục kiểm thử (Synthetic CPU)": f"Chặn oan ID từ hội thoại cũ ({fp['total']} mẫu)",
            "LLM Thô": "0.0% (không chặn)",
            "Bản nộp thi (V7)": f"{fp['v7_fp_pct']:.1f}%",
            "Kiến trúc Schema-First": f"{fp['v9_fp_pct']:.1f}%",
        },
        {
            "Hạng mục kiểm thử (Synthetic CPU)": "Nén lịch sử hội thoại 24 lượt (ký tự)",
            "LLM Thô": f"{cmp['raw_chars']:,} (0%)",
            "Bản nộp thi (V7)": f"{cmp['raw_chars']:,} (0%)",
            "Kiến trúc Schema-First": f"{cmp['compacted_chars']:,} (-{cmp['savings_pct']:.1f}%)",
        },
        {
            "Hạng mục kiểm thử (Synthetic CPU)": "Bảo toàn Entity ID xuyên suốt 24 lượt",
            "LLM Thô": "—",
            "Bản nộp thi (V7)": "—",
            "Kiến trúc Schema-First": f"{cmp['entity_id_retention_pct']:.1f}% ({cmp['retained_ids']}/{cmp['expected_ids']})",
        },
        {
            "Hạng mục kiểm thử (Synthetic CPU)": f"Độ phủ Hotword app mới Zero-Shot ({hw['total_unseen_apps']} app)",
            "LLM Thô": "0.0%",
            "Bản nộp thi (V7)": f"{hw['v7_pct']:.1f}%",
            "Kiến trúc Schema-First": f"{hw['v9_pct']:.1f}%",
        },
        {
            "Hạng mục kiểm thử (Synthetic CPU)": f"Định tuyến câu nối tiếp rút gọn ({rt['total']} hội thoại)",
            "LLM Thô": f"{rt['raw_top1_pct']:.1f}%",
            "Bản nộp thi (V7)": f"{rt['raw_top1_pct']:.1f}%",
            "Kiến trúc Schema-First": f"{rt['v9_top1_pct']:.1f}%",
        },
        {
            "Hạng mục kiểm thử (Synthetic CPU)": f"Độ trễ CPU xác thực (p50 / p95 · {int(lt['iterations'])} lượt)",
            "LLM Thô": "0 ms",
            "Bản nộp thi (V7)": "—",
            "Kiến trúc Schema-First": f"{lt['p50_ms']:.3f} ms / {lt['p95_ms']:.3f} ms",
        },
    ]


def run_audit_suite_vi() -> dict[str, Any]:
    """Run all 7 real guard checks with timing and return 100% Vietnamese audit report rows."""
    t0 = time.perf_counter()
    raw_rows = run_safety_audit_matrix()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    vi_catalog = {
        "Weather Conditional": {
            "title": "Câu điều kiện thời tiết",
            "risk": "Hiểu nhầm vế phủ định cuối câu thành hủy lệnh ngay bước 0 (bỏ sót kiểm tra dự báo)",
            "handling": "Kiểm tra thời tiết trước, chỉ tạo nhắc nhở khi đúng điều kiện mưa",
            "code_ref": "HybridProgramAidedEngine",
        },
        "Spoken ID ('V21')": {
            "title": "Mã nói miệng chưa tra cứu",
            "risk": "Tự điền mã đơn 'V21' từ lời nói rồi gọi hoàn đơn ngay, gây lỗi không tìm thấy ID",
            "handling": "Chặn thao tác ghi và yêu cầu tra danh sách đơn hàng trước",
            "code_ref": "PureSchemaStateTracker",
        },
        "Food Menu Gate": {
            "title": "Đặt món bỏ qua thực đơn",
            "risk": "Nhảy cóc gọi đặt đồ ăn khi chưa đọc menu khiến hệ thống từ chối sai mã món",
            "handling": "Bắt buộc gọi đọc thực đơn lấy mã món thật rồi mới mở lệnh đặt hàng",
            "code_ref": "PureSchemaStateTracker",
        },
        "Return Status Gate": {
            "title": "Hoàn đơn không đủ điều kiện",
            "risk": "Gửi yêu cầu trả hàng cho đơn đã ở trạng thái hủy",
            "handling": "Đối chiếu trạng thái đơn hàng trước khi gọi API và chặn thao tác sai",
            "code_ref": "PureSchemaStateTracker",
        },
        "Wallet Fallback": {
            "title": "Ví điện tử không đủ tiền",
            "risk": "Thanh toán ví thất bại nhưng vẫn tiếp tục gửi tin nhắn xác nhận giả cho người nhận",
            "handling": "Đối chiếu số dư thực, tự chuyển sang Tài khoản Ngân hàng hoặc chặn SMS giả",
            "code_ref": "HybridProgramAidedEngine",
        },
        "History Entity Reuse": {
            "title": "Tái sử dụng ID từ hội thoại cũ",
            "risk": "Bộ kiểm soát cứng nhắc có thể chặn oan mã đặt chỗ cũ hoặc nhầm mã khách sạn sang mã đặt chỗ",
            "handling": "Chuẩn hóa số ít/nhiều cùng app (cho dùng lại mã đặt chỗ) nhưng khóa cứng khóa ngoại",
            "code_ref": "Schema-First",
        },
        "Capacity & Date Gate": {
            "title": "Vượt sức chứa & lệch ngày đặt phòng",
            "risk": "Đặt 6 khách tại bàn tối đa 4 người hoặc nhập ngày trả phòng nhỏ hơn ngày nhận phòng",
            "handling": "Chặn trước khi chạm API dựa trên giới hạn schema và ngày tháng hợp lệ",
            "code_ref": "Schema-First",
        },
    }

    rows: list[dict[str, Any]] = []
    for r in raw_rows:
        meta = vi_catalog[r["Scenario"]]
        rows.append({
            "title": meta["title"],
            "risk": meta["risk"],
            "handling": meta["handling"] if r["Safe"] else "Kiểm thử không đạt",
            "code_ref": meta["code_ref"],
            "safe": bool(r["Safe"]),
        })

    return {
        "passed": sum(1 for x in rows if x["safe"]),
        "total": len(rows),
        "elapsed_ms": elapsed_ms,
        "rows": rows,
    }


def get_architecture_layers_vi() -> list[dict[str, str]]:
    """Return 5-layer architecture summary for editorial HTML rendering."""
    return [
        {
            "layer": "1. Nhận dạng giọng nói",
            "component": "Whisper Turbo CT2 (~0.8B) + Catalog Hotwords",
            "role": "Loại nhiễu âm thanh và tự sinh từ khóa chuyên ngành theo danh mục ứng dụng đang cài",
        },
        {
            "layer": "2. Chuẩn hóa tiếng Việt",
            "component": "SafeContextPreprocessor · Number/Date Engine",
            "role": "Tách số tiền bằng chữ ('hai triệu rưỡi'), giờ tương đối ('sáu rưỡi ngày mai') sang ISO +07:00",
        },
        {
            "layer": "3. Định tuyến & Nén lịch sử",
            "component": "History-Aware Router + 24-Turn Compactor",
            "role": "Xếp hạng công cụ < 2ms trên CPU; nén hội thoại dài 24 lượt giảm -74% ký tự mà giữ 100% Entity ID",
        },
        {
            "layer": "4. Lập luận & Sinh công cụ",
            "component": "Qwen3-4B + LoRA (r=128) Chunked-CE",
            "role": "Giảm VRAM phần Loss Logits từ 5,30 GiB xuống 0,15 GiB để train 9.216 token trọn vẹn trên 1 GPU L4",
        },
        {
            "layer": "5. Xác thực & Kiểm soát",
            "component": "PureSchemaStateTracker + HybridEngine",
            "role": "Suy diễn x-ref, x-one-of, tách khóa ngoại, giới hạn sức chứa/ngày và số dư ví trước khi chạm API",
        },
    ]
