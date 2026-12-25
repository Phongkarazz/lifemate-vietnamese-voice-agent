"""ASR transcript normalization, phonetic repair, and catalog hotword prompting."""
from __future__ import annotations

import re
from typing import Any

APP_DOMAIN_HOTWORDS: dict[str, list[str]] = {
    "alarm": ["báo thức", "hẹn giờ", "tắt báo thức"],
    "appliances": ["máy giặt", "máy rửa bát", "robot hút bụi"],
    "banking": ["chuyển khoản", "ngân hàng", "số dư", "sổ tiết kiệm", "thụ hưởng"],
    "bill_payment": ["hóa đơn", "tiền điện", "tiền nước", "internet", "ví điện tử"],
    "calendar": ["lịch hẹn", "cuộc họp", "sự kiện", "dời lịch"],
    "chat_ott": ["Zalo", "nhắn Zalo", "gọi Zalo", "nhóm chat"],
    "contacts": ["danh bạ", "số điện thoại", "liên hệ"],
    "ecommerce": ["mua sắm", "giỏ hàng", "đặt hàng", "trả hàng", "hủy đơn"],
    "email": ["email", "hộp thư", "lưu trữ"],
    "event_tickets": ["vé sự kiện", "đêm nhạc", "vở kịch", "Sài Gòn Cười"],
    "ewallet": ["ví điện tử", "MoMo", "ZaloPay", "nạp tiền điện thoại", "quét mã QR"],
    "flights": ["chuyến bay", "vé máy bay", "làm thủ tục", "check-in", "Hà Nội", "Đà Nẵng", "Tân Sơn Nhất"],
    "food_delivery": ["đặt đồ ăn", "nhà hàng", "thực đơn", "giao đồ ăn"],
    "gold_price": ["giá vàng", "SJC", "PNJ", "vàng nhẫn", "vàng miếng"],
    "grocery": ["đi chợ", "yến mạch", "sữa tươi", "rau củ", "giỏ hàng"],
    "habit_tracker": ["thói quen", "chuỗi ngày", "đánh dấu"],
    "parking": ["bãi đỗ xe", "đặt chỗ đỗ xe"],
    "pantry": ["tủ bếp", "nguyên liệu", "tồn kho"],
    "public_transit": ["xe buýt", "tàu điện", "metro", "thẻ đi xe"],
    "recipes": ["công thức nấu ăn", "khẩu phần", "nguyên liệu"],
    "reminders": ["nhắc nhở", "lời nhắc"],
    "ride_hailing": ["đặt xe", "gọi xe", "cuốc xe"],
    "shopping_list": ["danh sách mua sắm", "cần mua"],
    "smart_home": ["đèn", "quạt", "điều hòa", "máy lạnh", "công tắc", "kịch bản"],
    "sms": ["tin nhắn SMS", "nhắn SMS", "gửi SMS"],
    "stocks": ["cổ phiếu", "chứng khoán", "danh mục", "đặt lệnh"],
    "train_bus_tickets": ["vé tàu", "vé xe khách", "chuyến tàu"],
    "translator": ["dịch sang tiếng Anh", "tiếng Pháp", "tiếng Nhật", "tiếng Hàn"],
    "tv": ["tivi", "kênh VTV1", "VTV3", "HBO", "âm lượng"],
    "weather": ["thời tiết", "dự báo", "trời mưa", "chất lượng không khí"],
}

# Known Whisper subtitle hallucinations on silence / background noise in Vietnamese
_HALLUCINATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"hãy\s+subscribe\s+cho\s+kênh\s+ghiền\s+mì\s+gõ[^.?!]*[.?!]?", re.IGNORECASE),
    re.compile(r"để\s+không\s+bỏ\s+lỡ\s+những\s+video\s+hấp\s+dẫn[^.?!]*[.?!]?", re.IGNORECASE),
    re.compile(r"hãy\s+subscribe\s+cho\s+video[^.?!]*[.?!]?", re.IGNORECASE),
    re.compile(r"cảm\s+ơn\s+các\s+bạn\s+đã\s+(?:xem|theo\s+dõi)\s+video[^.?!]*[.?!]?", re.IGNORECASE),
    re.compile(r"nhớ\s+đăng\s+ký\s+kênh\s+và\s+bấm\s+chuông[^.?!]*[.?!]?", re.IGNORECASE),
    re.compile(r"subtitles?\s+by[^.?!]*[.?!]?", re.IGNORECASE),
]

# High-precision phonetic replacements for systematic Whisper Vietnamese ASR confusions
_PHONETIC_RULES: list[tuple[re.Pattern[str], str]] = [
    # "Zalo" misheard as "giao lời khô", "giao lời", "giao lưu", "ra lô", "gia lô"
    (re.compile(r"\bgiao\s+lời\s+khô\b", re.IGNORECASE), "Zalo cho"),
    (re.compile(r"\bgiao\s+lời\s+cho\b", re.IGNORECASE), "Zalo cho"),
    (re.compile(r"\bnhắn\s+giao\s+lời\b", re.IGNORECASE), "nhắn Zalo"),
    (re.compile(r"\bgiao\s+lưu\s+cho\b", re.IGNORECASE), "Zalo cho"),
    (re.compile(r"\b(?:ra|gia)\s+lô\s+cho\b", re.IGNORECASE), "Zalo cho"),
    (re.compile(r"\bgọi\s+(?:giao\s+lời|ra\s+lô|gia\s+lô)\b", re.IGNORECASE), "gọi Zalo"),
    # "SMS" misheard as "em em", "ép em", "FM"
    (re.compile(r"\b(?:nhắn|nhận|gửi)\s+(?:tin\s+)?(?:em\s+em|ép\s+em|fm)\b", re.IGNORECASE), "nhắn SMS"),
    (re.compile(r"\btin\s+nhắn\s+(?:em\s+em|ép\s+em|fm)\b", re.IGNORECASE), "tin nhắn SMS"),
    # "báo thức" misheard as "mào tức", "báo tức", "bạo lực"
    (re.compile(r"\b(?:mào|báo)\s+tức\b", re.IGNORECASE), "báo thức"),
    (re.compile(r"\bđặt\s+bạo\s+lực\s+lúc\b", re.IGNORECASE), "đặt báo thức lúc"),
    # Food / grocery items
    (re.compile(r"\byếu\s+mạch\b", re.IGNORECASE), "yến mạch"),
    (re.compile(r"\bdư\s+dụt\b", re.IGNORECASE), "dưa chuột"),
    # Event tickets / places
    (re.compile(r"\bnạp\s+chiếu\s+phim\b", re.IGNORECASE), "rạp chiếu phim"),
    (re.compile(r"\bnạp\s+phim\b", re.IGNORECASE), "rạp phim"),
    (re.compile(r"\bchuyện\s+làm\b", re.IGNORECASE), "triển lãm"),
    # Stocks / Trading
    (re.compile(r"\bchứng\s+quán\b", re.IGNORECASE), "chứng khoán"),
    (re.compile(r"\bcổ\s+khiếu\b", re.IGNORECASE), "cổ phiếu"),
    # Transit / Flights / Parking
    (re.compile(r"\bvốn\s+chỗ\b", re.IGNORECASE), "bốn chỗ"),
    (re.compile(r"\bvé\s+xe\s+cách\b", re.IGNORECASE), "vé xe khách"),
    (re.compile(r"\bvé\s+tào\b", re.IGNORECASE), "vé tàu"),
    (re.compile(r"\bbãi\s+đổi\s+xe\b", re.IGNORECASE), "bãi đỗ xe"),
    (re.compile(r"\bxăng\s+chín\s+lắm\b", re.IGNORECASE), "xăng RON 95"),
    # Calendar & Contacts
    (re.compile(r"\bhuyết\s+(?:lịch\s+)?họp\b", re.IGNORECASE), "hủy cuộc họp"),
    (re.compile(r"\bđói\s+tá\b", re.IGNORECASE), "đối tác"),
    # Smart home & Pantry
    (re.compile(r"\bđiều\s+hoàng\b", re.IGNORECASE), "điều hòa"),
    (re.compile(r"\btủ\s+bế\b", re.IGNORECASE), "tủ bếp"),
    (re.compile(r"\bgiỏ\s+hàn\b", re.IGNORECASE), "giỏ hàng"),
]

# Collapse repeated words/phrases looped >= 3 times (e.g. "các bạn, các bạn, các bạn...")
_WORD_LOOP_RE = re.compile(r"\b(\w+(?:\s+\w+)?)(?:[\s,]+\1){2,}\b", re.IGNORECASE)


def clean_asr_transcript(text: str, installed_apps: dict[str, Any] | None = None) -> str:
    """Clean Whisper hallucinations, repetition loops, and systematic Vietnamese phonetic confusions."""
    if not text:
        return ""
    cleaned = text.strip()

    # 1. Strip YouTube subtitle hallucinations
    for pat in _HALLUCINATION_PATTERNS:
        cleaned = pat.sub(" ", cleaned)

    # 2. Collapse word/bigram repetition loops (apply twice for nested loops)
    for _ in range(2):
        cleaned = _WORD_LOOP_RE.sub(r"\1", cleaned)

    # 3. Apply phonetic normalization rules
    for pat, repl in _PHONETIC_RULES:
        cleaned = pat.sub(repl, cleaned)

    # 4. Context-conditional phonetic fixes based on installed_apps
    apps = set((installed_apps or {}).keys())
    if "bill_payment" in apps:
        cleaned = re.sub(r"\bhóa\s+đơn\s+tiền\s+(?:được|lớp)\b", "hóa đơn tiền nước", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\btiền\s+lớp\s+tháng\s+này\b", "tiền nước tháng này", cleaned, flags=re.IGNORECASE)
    if "tv" in apps:
        cleaned = re.sub(r"\bkênh\s+vov\s*([1-9])\b", r"kênh VTV\1", cleaned, flags=re.IGNORECASE)

    # Clean up extra whitespace and trailing punctuation artifacts
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,")
    return cleaned


def _append_unique_ci(target: list[str], seen_lower: set[str], raw_val: Any, max_len: int = 48) -> None:
    """Append string value preserving first-seen case if not empty and not already present."""
    if not raw_val or isinstance(raw_val, bool):
        return
    s = re.sub(r"\s+", " ", str(raw_val)).strip(" ,;.")
    if not s or len(s) > max_len:
        return
    low = s.lower()
    if low not in seen_lower:
        seen_lower.add(low)
        target.append(s)


def _is_readable_hotword_enum(val: Any) -> bool:
    """Keep human-readable domain enums / short uppercase codes while filtering snake_case IDs."""
    if not isinstance(val, str):
        return False
    s = val.strip()
    if not s or len(s) > 32:
        return False
    if "_" in s:
        return s.replace("_", "").isupper() and len(s) <= 8
    return True


def build_asr_hotwords_prompt(
    sample: dict[str, Any],
    catalog_apps_map: dict[str, dict[str, Any]] | None = None,
    catalog_tools_map: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Build a Vietnamese initial_prompt with proper nouns from context/history and
    catalog-driven domain hotwords (supporting unseen apps zero-shot).
    """
    ctx = sample.get("context") or {}
    profile = ctx.get("user_profile") or {}
    installed_apps = ctx.get("installed_apps") or {}
    terms: list[str] = []
    seen_terms: set[str] = set()

    for k in ("name", "city", "home_address", "work_address"):
        _append_unique_ci(terms, seen_terms, profile.get(k))

    # Extract entity names/titles mentioned in history list OR single-dict tool_results
    entity_keys = ("name", "title", "label", "room", "symbol", "channel", "stop", "route", "hotel_name", "clinic")
    for turn in sample.get("history") or []:
        for tr in turn.get("tool_results") or []:
            if not isinstance(tr, dict):
                continue
            for val in tr.values():
                items = val if isinstance(val, list) else ([val] if isinstance(val, dict) else [])
                for item in items:
                    if isinstance(item, dict):
                        for name_k in entity_keys:
                            _append_unique_ci(terms, seen_terms, item.get(name_k))

    # Build zero-shot catalog-driven domain vocabulary + fallback APP_DOMAIN_HOTWORDS
    domain_words: list[str] = []
    seen_domain: set[str] = set()
    catalog_apps_map = catalog_apps_map or {}
    catalog_tools_map = catalog_tools_map or {}

    for app_name, app_cfg in installed_apps.items():
        if app_name == "sys":
            continue
        meta = catalog_apps_map.get(app_name) or {}
        if meta.get("name_vi"):
            _append_unique_ci(domain_words, seen_domain, meta["name_vi"])
        desc = meta.get("description") or ""
        if isinstance(desc, str) and desc.strip():
            for clause in re.split(r"[,;.]", desc):
                clause_clean = re.sub(r"\s+", " ", clause).strip()
                if clause_clean and len(clause_clean.split()) <= 5:
                    _append_unique_ci(domain_words, seen_domain, clause_clean)

        # Harvest readable enum values from app tool specs
        tool_entries: list[dict[str, Any]] = []
        raw_app_tools = (app_cfg or {}).get("tools") if isinstance(app_cfg, dict) else []
        for t in raw_app_tools or []:
            if isinstance(t, str) and t in catalog_tools_map:
                tool_entries.append(catalog_tools_map[t])
            elif isinstance(t, dict):
                tool_entries.append(t)
        if not tool_entries and isinstance(meta.get("tools"), list):
            for t in meta["tools"]:
                if isinstance(t, dict):
                    tool_entries.append(t)
                elif isinstance(t, str) and t in catalog_tools_map:
                    tool_entries.append(catalog_tools_map[t])

        for tspec in tool_entries:
            props = (tspec.get("parameters") or {}).get("properties") or {}
            for p_info in props.values():
                for enum_val in p_info.get("enum") or []:
                    if _is_readable_hotword_enum(enum_val):
                        _append_unique_ci(domain_words, seen_domain, enum_val)

        for kw in APP_DOMAIN_HOTWORDS.get(app_name, [])[:3]:
            _append_unique_ci(domain_words, seen_domain, kw)

    parts = ["Trợ lý ảo tiếng Việt LifeMate."]
    if terms:
        parts.append(f"Tên riêng: {', '.join(terms[:20])}.")
    if domain_words:
        parts.append(f"Từ khóa: {', '.join(domain_words[:24])}.")
    return " ".join(parts)
