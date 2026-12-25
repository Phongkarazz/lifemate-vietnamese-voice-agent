"""Pure stateless schema constraint checks used by PureSchemaStateTracker."""
from __future__ import annotations

import re
from typing import Any

from src.tool_parser import _HHMM_RE, _ISO_DATE_RE, _ISO_TZ_RE


def check_one_of_constraint(
    tool_name: str,
    tool_args: dict[str, Any],
    params_spec: dict[str, Any],
) -> str | None:
    """Validate catalog `x-one-of` parameter requirements."""
    one_of = params_spec.get("x-one-of") or []
    if not (isinstance(one_of, list) and one_of):
        return None
    groups = (
        [one_of]
        if all(isinstance(x, str) for x in one_of)
        else [g for g in one_of if isinstance(g, list) and g]
    )
    for group in groups:
        if not any(tool_args.get(gk) not in (None, "", [], {}) for gk in group):
            return (
                f"Công cụ '{tool_name}' yêu cầu cung cấp ít nhất một trong các tham số "
                f"({', '.join(str(gk) for gk in group)}) theo ràng buộc x-one-of."
            )
    return None


def check_temporal_constraints(
    tool_args: dict[str, Any],
    props: dict[str, Any],
) -> str | None:
    """Validate date ranges (`check_in/out`, `start/end_date`) and ISO-8601 timezones."""
    check_in = tool_args.get("check_in")
    check_out = tool_args.get("check_out")
    if (
        isinstance(check_in, str)
        and isinstance(check_out, str)
        and _ISO_DATE_RE.match(check_in)
        and _ISO_DATE_RE.match(check_out)
        and check_in >= check_out
    ):
        return f"Khoảng ngày không hợp lệ: check_out ('{check_out}') phải lớn hơn check_in ('{check_in}')."

    start_date = tool_args.get("start_date")
    end_date = tool_args.get("end_date")
    if (
        isinstance(start_date, str)
        and isinstance(end_date, str)
        and _ISO_DATE_RE.match(start_date)
        and _ISO_DATE_RE.match(end_date)
        and start_date > end_date
    ):
        return f"Khoảng ngày không hợp lệ: end_date ('{end_date}') không được nhỏ hơn start_date ('{start_date}')."

    for k, v in tool_args.items():
        p_fmt = (props.get(k) or {}).get("format")
        if p_fmt == "date-time" and isinstance(v, str) and "T" in v and not _ISO_TZ_RE.search(v):
            return f"Tham số thời gian '{k}={v}' thiếu múi giờ ISO-8601 (cần hậu tố '+07:00')."
    return None


def check_device_type_match(
    tool_name: str,
    tool_args: dict[str, Any],
    device_types: dict[str, str],
) -> str | None:
    """Verify live observed device type matches smart-home tool family."""
    if "device_id" not in tool_args:
        return None
    dev_id = str(tool_args["device_id"])
    actual_type = device_types.get(dev_id)
    if not actual_type:
        return None
    tool_sub = tool_name.split(".", 1)[-1]
    expected_type = None
    if "fan" in tool_sub:
        expected_type = "fan"
    elif "light" in tool_sub:
        expected_type = "light"
    elif "climate" in tool_sub:
        expected_type = "climate"
    elif "switch" in tool_sub:
        expected_type = "switch"

    if expected_type and actual_type != expected_type:
        return (
            f"Thiết bị '{dev_id}' có loại thực tế là '{actual_type}', không thể dùng với '{tool_name}' "
            f"(chỉ áp dụng cho thiết bị loại '{expected_type}'). Hãy chọn đúng device_id phù hợp."
        )
    return None


def check_entity_bounds(
    tool_name: str,
    kind: str,
    tool_args: dict[str, Any],
    observed_entities: dict[str, dict[str, Any]],
) -> str | None:
    """Validate availability, capacity, room types, slots, hours, episodes, status, seats, and stock."""
    for k, v in tool_args.items():
        if not (isinstance(v, str) and v in observed_entities):
            continue
        obj = observed_entities[v]

        if kind == "write" and obj.get("available") is False:
            return f"Đối tượng '{v}' hiện không còn khả dụng (available=False)."

        if isinstance(obj.get("available_spots"), int) and obj["available_spots"] <= 0:
            return f"Đối tượng '{v}' đã hết chỗ trống (available_spots=0). Hãy chọn địa điểm khác còn chỗ."

        guests_req = tool_args.get("guests")
        max_guests = obj.get("max_guests") if isinstance(obj.get("max_guests"), int) else obj.get("max_capacity")
        if isinstance(guests_req, int) and isinstance(max_guests, int) and guests_req > max_guests:
            return f"Đối tượng '{v}' chỉ nhận tối đa {max_guests} khách, không thể đặt cho {guests_req} khách."

        room_type_req = tool_args.get("room_type")
        raw_room_types = obj.get("room_types") or obj.get("types")
        if isinstance(room_type_req, str) and room_type_req.strip() and isinstance(raw_room_types, list) and raw_room_types:
            valid_room_types: list[str] = []
            unavailable_room_types: set[str] = set()
            for rt in raw_room_types:
                if isinstance(rt, str) and rt.strip():
                    valid_room_types.append(rt.strip())
                elif isinstance(rt, dict):
                    rt_name = rt.get("type") or rt.get("name") or rt.get("room_type")
                    if isinstance(rt_name, str) and rt_name.strip():
                        valid_room_types.append(rt_name.strip())
                        if rt.get("available") is False:
                            unavailable_room_types.add(rt_name.strip().lower())
            req_rt_l = room_type_req.strip().lower()
            if valid_room_types and req_rt_l not in {rt.lower() for rt in valid_room_types}:
                return (
                    f"Loại phòng '{room_type_req}' không có tại '{v}'. "
                    f"Các loại hợp lệ: {', '.join(valid_room_types)}."
                )
            if req_rt_l in unavailable_room_types:
                return f"Loại phòng '{room_type_req}' tại '{v}' hiện đã hết phòng trống."

        time_req = tool_args.get("time")
        raw_slots = obj.get("slots") or obj.get("available_slots")
        if kind == "write" and isinstance(time_req, str) and time_req.strip() and isinstance(raw_slots, list):
            str_slots = [str(sl).strip() for sl in raw_slots if isinstance(sl, str) and str(sl).strip()]
            if str_slots:
                req_s = time_req.strip()
                m_req_hhmm = _HHMM_RE.search(req_s)
                req_hhmm = m_req_hhmm.group(1) if m_req_hhmm else ""
                matched = False
                for sl in str_slots:
                    if re.fullmatch(r"\d{2}:\d{2}", sl):
                        if sl == req_s or sl == req_hhmm:
                            matched = True
                            break
                    elif sl == req_s or (len(sl) >= 10 and req_s.startswith(sl)):
                        matched = True
                        break
                if not matched:
                    return (
                        f"Khung giờ '{req_s}' không nằm trong danh sách giờ trống của '{v}'. "
                        f"Giờ trống: {', '.join(str_slots)}."
                    )

        if kind == "write" and isinstance(time_req, str) and isinstance(obj.get("open"), str) and isinstance(obj.get("close"), str):
            open_s = obj["open"].strip()
            close_s = obj["close"].strip()
            m_hhmm = _HHMM_RE.search(time_req.strip())
            if m_hhmm and re.fullmatch(r"\d{2}:\d{2}", open_s) and re.fullmatch(r"\d{2}:\d{2}", close_s):
                hhmm = m_hhmm.group(1)
                if open_s < close_s and not (open_s <= hhmm <= close_s):
                    return f"Thời gian '{hhmm}' nằm ngoài giờ hoạt động của '{v}' ({open_s} - {close_s})."

        ep_req = tool_args.get("episode")
        max_ep = obj.get("episodes") if isinstance(obj.get("episodes"), int) else obj.get("total_episodes")
        if isinstance(ep_req, int) and isinstance(max_ep, int) and (ep_req < 1 or ep_req > max_ep):
            return f"Tập phim episode={ep_req} không hợp lệ cho '{v}' (chỉ có từ 1 đến {max_ep} tập)."

        raw_status = obj.get("status")
        status_l = raw_status.strip().lower() if isinstance(raw_status, str) else ""
        if status_l == "ended" and "end" in tool_name:
            return f"Phiên '{v}' đã kết thúc trước đó rồi, không gọi lại lệnh này."
        if status_l == "delivered" and "cancel" in tool_name:
            return f"Đơn hàng '{v}' đã giao (delivered), không thể hủy trực tiếp."
        if "return" in tool_name and status_l in (
            "cancelled",
            "canceled",
            "returned",
            "refunded",
            "shipping",
            "in_transit",
            "pending",
            "processing",
            "preparing",
        ):
            return f"Đơn hàng '{v}' đang ở trạng thái '{raw_status}', không đủ điều kiện yêu cầu trả hàng."
        if status_l in ("cancelled", "canceled") and any(
            w in tool_name for w in ("cancel", "return", "pay", "confirm")
        ):
            return f"Đối tượng '{v}' đã bị hủy ({raw_status}), không thể tiếp tục thao tác '{tool_name}'."

        seats_req = tool_args.get("seats")
        if isinstance(seats_req, int) and isinstance(obj.get("seats_left"), int) and seats_req > obj["seats_left"]:
            return (
                f"Chuyến '{v}' chỉ còn {obj['seats_left']} chỗ trống, không đủ đặt {seats_req} ghế. "
                f"Hãy chọn chuyến khác có đủ số chỗ."
            )

        qty_req = tool_args.get("quantity")
        if isinstance(qty_req, (int, float)) and isinstance(obj.get("stock"), (int, float)) and qty_req > obj["stock"]:
            return (
                f"Số lượng tồn kho của '{v}' chỉ còn {obj['stock']}, không đủ số lượng {qty_req}. "
                f"Không thể thao tác vượt quá số lượng tồn kho."
            )
    return None
