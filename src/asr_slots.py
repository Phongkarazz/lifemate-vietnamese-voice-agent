"""Critical Vietnamese slot extraction and ASR provenance record dataclass."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from src.preprocessor_a import extract_context_entities, strip_accents

_PROTECTED_VIETNAMESE_STOPWORDS: set[str] = {
    "tu", "di", "den", "o", "tai", "vao", "ra", "ve", "cho", "voi", "cua", "bang",
    "dang", "da", "se", "khong", "chua", "dung", "thoi", "hay", "nhe", "nha", "giup",
    "dum", "ho", "toi", "minh", "em", "anh", "chi", "bac", "co", "chu", "sep",
    "hom", "nay", "mai", "sang", "trua", "chieu", "dem", "gio", "phut", "ruoi",
    "mot", "hai", "ba", "bon", "nam", "lam", "sau", "bay", "tam", "chin", "muoi",
    "tram", "nghin", "ngan", "trieu", "ty", "dong", "k", "nua", "het", "tat", "ca",
    "neu", "thi", "ma", "nhung", "hoac", "va", "la", "duoc", "can", "muon",
    "xem", "kiem", "tra", "coi", "dat", "huy", "xoa", "bat", "tat", "mo", "dong",
    "chuyen", "nap", "tra", "thanh", "toan", "mua", "ban", "giu", "lai", "doi",
    "nhac", "hen", "goi", "nhan", "gui", "tin", "lich", "bao", "thuc", "xe", "ve",
    "phong", "nha", "cong", "ty", "van", "quan", "tp", "pho", "duong",
    "bun", "cha", "pho", "com", "ca", "phe", "tra", "sua", "nuoc", "dien", "mang",
}

# Number word mapping for slot extraction
_VI_NUMBER_WORDS: dict[str, int] = {
    "không": 0,
    "một": 1,
    "mốt": 1,
    "hai": 2,
    "ba": 3,
    "bốn": 4,
    "tư": 4,
    "năm": 5,
    "lăm": 5,
    "sáu": 6,
    "bảy": 7,
    "bẩy": 7,
    "tám": 8,
    "chín": 9,
    "mười": 10,
}

_DATE_TIME_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hom_nay", re.compile(r"\bhôm\s+nay\b", re.IGNORECASE)),
    ("ngay_mai", re.compile(r"\b(?:ngày\s+mai|sáng\s+mai|chiều\s+mai|tối\s+mai|mai)\b", re.IGNORECASE)),
    ("ngay_kia", re.compile(r"\b(?:ngày\s+kia|ngày\s+mốt)\b", re.IGNORECASE)),
    ("sang_nay", re.compile(r"\bsáng\s+nay\b", re.IGNORECASE)),
    ("chieu_nay", re.compile(r"\bchiều\s+nay\b", re.IGNORECASE)),
    ("toi_nay", re.compile(r"\btối\s+nay\b", re.IGNORECASE)),
    ("cuoi_tuan", re.compile(r"\bcuối\s+tuần\b", re.IGNORECASE)),
    ("thu_trong_tuan", re.compile(r"\bthứ\s+(?:hai|ba|tư|năm|sáu|bảy|2|3|4|5|6|7)\b", re.IGNORECASE)),
    ("chu_nhat", re.compile(r"\bchủ\s+nhật\b", re.IGNORECASE)),
    (
        "explicit_hour_half",
        re.compile(
            r"\b(\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|mười\s+một|mười\s+hai)\s*(?:giờ\s*)?rưỡi\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_hour_min",
        re.compile(
            r"\b(\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|mười\s+một|mười\s+hai)\s*giờ(?:\s*(\d+|mười|mười\s+lăm|hai\s+mươi|ba\s+mươi|bốn\s+lăm)\s*(?:phút)?)?\b",
            re.IGNORECASE,
        ),
    ),
    ("offset_nua_tieng", re.compile(r"\bnửa\s+tiếng\b", re.IGNORECASE)),
    ("offset_1_tieng", re.compile(r"\b(?:1|một)\s+tiếng\b", re.IGNORECASE)),
    ("offset_2_tieng", re.compile(r"\b(?:2|hai)\s+tiếng\b", re.IGNORECASE)),
]

_NEGATION_CANCEL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "self_cancel_full",
        re.compile(
            r"(?:à\s+mà\s+thôi|thôi\s+khỏi|khỏi\s+cần|thôi\s+không\s+cần|bỏ\s+qua\s+đi|đừng\s+làm|thôi\s+bỏ\s+đi|thôi\s+đừng\s+làm)",
            re.IGNORECASE,
        ),
    ),
    (
        "keep_unchanged",
        re.compile(
            r"(?:cứ\s+để\s+nguyên|cứ\s+giữ\s+nguyên|không\s+mưa\s+giữ\s+nguyên|không\s+mưa\s+thì\s+thôi|cứ\s+để\s+đó|cứ\s+để\s+lịch\s+đó)",
            re.IGNORECASE,
        ),
    ),
    (
        "self_repair_a_khong",
        re.compile(r"\b(?:à\s+không|à\s+nhầm|ý\s+tôi\s+là|đổi\s+lại\s+thành)\b", re.IGNORECASE),
    ),
    (
        "only_view_override",
        re.compile(r"\b(?:chỉ\s+cần\s+xem|chỉ\s+xem|xem\s+giúp)\b", re.IGNORECASE),
    ),
    (
        "conditional_if_not",
        re.compile(r"\b(?:còn\s+không\s+thì|nếu\s+không|phòng\s+nào\s+.*?\s+thì\s+thôi)\b", re.IGNORECASE),
    ),
]


@dataclass
class ASRProvenanceRecord:
    """Complete audit record for a single audio transcription & fallback decision."""

    sample_id: str
    audio_path: str
    raw_whisper_transcript: str
    whisper_cleaned_transcript: str
    qwen3_asr_transcript: Optional[str]
    current_hybrid_transcript: str
    fallback_corrected_transcript: str
    secondary_asr_invoked: bool
    trigger_reasons: List[str] = field(default_factory=list)
    correction_reasons: List[str] = field(default_factory=list)
    confidence_evidence: Dict[str, Any] = field(default_factory=dict)
    conflict_detected: bool = False
    ambiguous_slots: Dict[str, Any] = field(default_factory=dict)
    clarification_prompt: Optional[str] = None
    whisper_latency_sec: float = 0.0
    qwen3_latency_sec: float = 0.0
    total_latency_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_critical_slots(text: str, sample: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Extract normalized critical slots (numbers/amounts, dates/times, negations, proper nouns)
    from a Vietnamese utterance for cross-ASR consistency verification and evaluation.
    """
    t = (text or "").strip()
    t_lower = t.lower()

    # 1. Extract numbers and amounts (handle self-repair like "5 giờ nhé, à không, 5 rưỡi")
    numbers: List[str] = []
    # Normalize common spoken amounts (exclude clock units 'giờ'/'phút' which belong to dates_times)
    for m in re.finditer(r"\b(\d+(?:[.,]\d+)?)\s*(nghìn|ngàn|triệu|tỷ|k|%|chỗ|tiếng|giờ|phút|cổ\s+phiếu)?\b", t_lower):
        num_str = m.group(1).replace(".", "").replace(",", "")
        unit = (m.group(2) or "").strip()
        if unit in ("giờ", "phút"):
            continue
        if unit in ("nghìn", "ngàn", "k"):
            try:
                numbers.append(str(int(num_str) * 1000))
            except ValueError:
                numbers.append(f"{num_str}_{unit}")
        elif unit == "triệu":
            try:
                numbers.append(str(int(num_str) * 1000000))
            except ValueError:
                numbers.append(f"{num_str}_{unit}")
        else:
            numbers.append(f"{num_str}{('_' + unit) if unit else ''}")

    # Spoken Vietnamese number phrases (e.g. "bốn chỗ", "một nửa", "năm mươi ngàn", "tám giờ")
    spoken_num_patterns = [
        (r"\b(?:bốn|4)\s+chỗ\b", "4_chỗ"),
        (r"\b(?:bảy|7)\s+chỗ\b", "7_chỗ"),
        (r"\b(?:một\s+nửa|1/2|nửa\s+tiếng)\b", "0.5_half"),
        (r"\b(?:năm\s+mươi|50)\s*(?:nghìn|ngàn)\b", "50000"),
        (r"\b(?:một\s+trăm|100)\s*(?:nghìn|ngàn)\b", "100000"),
        (r"\b(?:hai\s+trăm|200)\s*(?:nghìn|ngàn)\b", "200000"),
        (r"\b(?:năm\s+trăm|500)\s*(?:nghìn|ngàn)\b", "500000"),
    ]
    for pat, norm_val in spoken_num_patterns:
        if re.search(pat, t_lower) and norm_val not in numbers:
            numbers.append(norm_val)

    # Spoken digit sequences (e.g., phone numbers "không chín năm không...")
    words = [re.sub(r"[^\wà-ỹ]", "", w) for w in t_lower.split()]
    digit_run: List[str] = []
    for w in words:
        if w in _VI_NUMBER_WORDS and _VI_NUMBER_WORDS[w] < 10:
            digit_run.append(str(_VI_NUMBER_WORDS[w]))
        else:
            if len(digit_run) >= 6:
                phone_str = "".join(digit_run)
                if phone_str not in numbers:
                    numbers.append(f"phone:{phone_str}")
            digit_run = []
    if len(digit_run) >= 6:
        phone_str = "".join(digit_run)
        if phone_str not in numbers:
            numbers.append(f"phone:{phone_str}")

    # 2. Extract date/time expressions
    dates_times: List[str] = []
    for label, pat in _DATE_TIME_PATTERNS:
        for m in pat.finditer(t_lower):
            if label in ("explicit_hour_half", "explicit_hour_min"):
                raw_hr = m.group(1).strip()
                hr_val = _VI_NUMBER_WORDS.get(raw_hr, raw_hr)
                if label == "explicit_hour_half":
                    dates_times.append(f"time:{hr_val}:30")
                else:
                    raw_min = (m.group(2) or "00").strip()
                    min_val = _VI_NUMBER_WORDS.get(raw_min, raw_min)
                    dates_times.append(f"time:{hr_val}:{min_val}")
            else:
                if label not in dates_times:
                    dates_times.append(label)

    # 3. Extract negation / cancellation / conditional markers
    negations: List[str] = []
    for label, pat in _NEGATION_CANCEL_PATTERNS:
        if pat.search(t_lower):
            negations.append(label)

    # 4. Extract proper nouns & domain entities grounded in sample context
    entities_found: List[str] = []
    if sample:
        ctx_entities = extract_context_entities(sample)
        t_folded = strip_accents(t_lower)
        for ent_folded, ent_orig in ctx_entities.items():
            # Skip generic user_profile city/name unless explicitly mentioned in utterance
            if re.search(r"\b" + re.escape(ent_folded) + r"\b", t_folded):
                if ent_orig not in entities_found:
                    entities_found.append(ent_orig)

    # Also detect standard domain proper nouns / brands
    for brand in ("Zalo", "SMS", "SJC", "PNJ", "MoMo", "ZaloPay", "VTV1", "VTV3", "EVN", "Sawaco", "ZKN", "FPT", "HPG"):
        if re.search(r"\b" + re.escape(brand.lower()) + r"\b", t_lower):
            if brand not in entities_found:
                entities_found.append(brand)

    return {
        "numbers_amounts": sorted(set(numbers)),
        "dates_times": sorted(set(dates_times)),
        "negation_cancellation": sorted(set(negations)),
        "proper_nouns_entities": sorted(set(entities_found)),
    }
