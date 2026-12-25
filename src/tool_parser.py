"""Tool-call extraction and schema-driven argument normalization utilities."""
from __future__ import annotations

import copy
import json
import re
from typing import Any

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_UNCLOSED_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*\})\s*$", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
_TIME_IN_STR_RE = re.compile(r"(\d{2}:\d{2}(?::\d{2})?)")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_TZ_RE = re.compile(r"(?:Z|[+-]\d{2}:\d{2})$")
_HHMM_RE = re.compile(r"(?:^|T|\s)(\d{2}:\d{2})")

_GENERIC_COLLECTION_STEMS = frozenset({"item", "entry", "record", "result", "data"})


def _normalize_collection_key(coll_name: str) -> tuple[str, str]:
    """Normalize `app.collection` into `(app, singular_stem)` for plural/singular x-ref matching."""
    clean = str(coll_name).replace("[]", "").strip()
    if "." in clean:
        app, field = clean.split(".", 1)
    else:
        app, field = "", clean
    f = field.strip().lower()
    if len(f) > 3 and f.endswith("ies"):
        f = f[:-3] + "y"
    elif (len(f) > 4 and f.endswith(("ches", "shes", "xes", "sses", "zes"))) or f in ("statuses", "buses"):
        f = f[:-2]
    elif len(f) > 2 and f.endswith("s") and not f.endswith("ss"):
        f = f[:-1]
    return app.strip(), f

# Map standard 3-letter airport abbreviations to IATA codes
_AIRPORT_CODE_FIXES: dict[str, str] = {
    "QNE": "UIH",
    "QNH": "UIH",
    "DLT": "DLI",
    "NHA": "CXR",
    "HUE": "HUI",
    "CTO": "VCA",
    "HPG": "HPH",
    "QNI": "VDO",
}

# Conversational prefixes/suffixes to strip from plain-substring search queries
_SEARCH_PREFIX_RE = re.compile(
    r"^(?:vở\s+kịch|vở\s+hài|hài\s+kịch|hà\s+|hãy\s+|đêm\s+nhạc|chương\s+trình|sự\s+kiện|"
    r"bãi\s+đỗ\s+xe\s+trung\s+tâm|bãi\s+xe\s+trung\s+tâm|bãi\s+đỗ\s+xe|bãi\s+xe|"
    r"nhà\s+hàng|quán\s+ăn|bài\s+hát|ca\s+khúc|cuốn\s+sách|khóa\s+học)\s+",
    re.IGNORECASE,
)
_SEARCH_SUFFIX_RE = re.compile(
    r"\s+(?:cho\s+cả\s+nhà|cuối\s+tuần\s+này|cuối\s+tuần|tối\s+nay|ngày\s+mai|giúp\s+tôi|giúp\s+mình)$",
    re.IGNORECASE,
)


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract all tool calls `[{"name": ..., "arguments": {...}}, ...]` from LLM output text."""
    if not text:
        return []
    cleaned = _THINK_RE.sub("", text)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1]
    calls: list[dict[str, Any]] = []

    for raw in _TOOL_CALL_RE.findall(cleaned):
        parsed = _try_parse_json_call(raw)
        if parsed is not None:
            calls.append(parsed)

    if calls:
        return calls

    for raw in _UNCLOSED_TOOL_CALL_RE.findall(cleaned):
        parsed = _try_parse_json_call(raw)
        if parsed is not None:
            calls.append(parsed)

    if calls:
        return calls

    for block in re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL):
        parsed = _try_parse_json_call(block)
        if parsed is not None:
            calls.append(parsed)

    if calls:
        return calls

    for line in cleaned.splitlines():
        line_s = line.strip()
        if line_s.startswith("{") and line_s.endswith("}") and '"name"' in line_s:
            parsed = _try_parse_json_call(line_s)
            if parsed is not None:
                calls.append(parsed)

    return calls


def _try_parse_json_call(raw: str) -> dict[str, Any] | None:
    raw = raw.strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        try:
            repaired = re.sub(r",\s*([}\]])", r"\1", raw)
            obj = json.loads(repaired)
        except Exception:
            return None

    if isinstance(obj, dict) and isinstance(obj.get("name"), str):
        args = obj.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if not isinstance(args, dict):
            args = {}
        return {"name": obj["name"].strip(), "arguments": args}
    return None


def _clean_search_query(query: str) -> str:
    """Clean conversational fillers in free-text search queries."""
    q = query.strip()
    if not q:
        return q
    q2 = _SEARCH_PREFIX_RE.sub("", q)
    q2 = _SEARCH_SUFFIX_RE.sub("", q2).strip()
    return q2 or q


def normalize_arguments(
    name: str,
    arguments: dict[str, Any],
    catalog_tools_map: dict[str, dict[str, Any]],
    tz_offset: str = "+07:00",
) -> dict[str, Any]:
    """Auto-repair common type/format/code issues against the catalog schema before calling env.validate()."""
    args = copy.deepcopy(arguments) if isinstance(arguments, dict) else {}
    spec = (catalog_tools_map.get(name) or {}).get("parameters") or {}
    props = spec.get("properties") or {}
    required = set(spec.get("required") or [])

    cleaned: dict[str, Any] = {}
    for k, v in args.items():
        if props and k not in props:
            continue
        if v in (None, "", [], {}) and k not in required:
            continue

        p_spec = props.get(k) or {}
        p_type = p_spec.get("type")
        p_fmt = p_spec.get("format")

        # Type coercion (distinguish thousand separators like "250.000" from decimals like "1.5")
        if p_type == "integer" and isinstance(v, str):
            v_clean = v.strip()
            if re.match(r"^-?\d{1,3}(?:[.,]\d{3})+$", v_clean):
                v = int(v_clean.replace(",", "").replace(".", ""))
            elif re.match(r"^-?\d+$", v_clean):
                v = int(v_clean)
            else:
                try:
                    f_val = float(v_clean.replace(",", "."))
                    if f_val.is_integer():
                        v = int(f_val)
                except ValueError:
                    pass
        elif p_type == "integer" and isinstance(v, float) and v.is_integer():
            v = int(v)
        elif p_type == "number" and isinstance(v, str):
            try:
                v = float(v.strip())
                if v.is_integer():
                    v = int(v)
            except ValueError:
                pass
        elif p_type == "boolean" and isinstance(v, str):
            if v.strip().lower() in ("true", "1", "yes", "bật", "on"):
                v = True
            elif v.strip().lower() in ("false", "0", "no", "tắt", "off"):
                v = False

        # Format & domain value normalization
        if isinstance(v, str):
            v = v.strip()
            if p_fmt == "date":
                m = _DATE_PREFIX_RE.match(v)
                if m:
                    v = m.group(1)
            elif p_fmt == "time":
                if "T" in v:
                    m = _TIME_IN_STR_RE.search(v.split("T", 1)[1])
                    if m:
                        v = m.group(1)[:5]
                elif len(v) == 8 and v.count(":") == 2 and v.endswith(":00"):
                    v = v[:5]
            elif p_fmt == "date-time":
                if " " in v and "T" not in v:
                    v = v.replace(" ", "T", 1)
                if re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$", v):
                    v = f"{v}:00{tz_offset}"
                elif re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$", v):
                    v = f"{v}{tz_offset}"
                elif re.match(r"^\d{4}-\d{2}-\d{2}$", v):
                    v = f"{v}T00:00:00{tz_offset}"

            # Fix standard airport code abbreviations in flight queries
            if name.startswith("flights.") and k in ("origin", "destination"):
                v_up = v.upper()
                if v_up in _AIRPORT_CODE_FIXES:
                    v = _AIRPORT_CODE_FIXES[v_up]

            # Normalize common TV channel variations
            if name.startswith("tv.") and k == "channel":
                v = re.sub(r"^VOV([1-9])$", r"VTV\1", v.upper())

            # Clean conversational fillers in search queries
            if k == "query":
                v = _clean_search_query(v)

        # Enum case-insensitive repair
        if "enum" in p_spec and isinstance(v, str) and v not in p_spec["enum"]:
            for enum_val in p_spec["enum"]:
                if isinstance(enum_val, str) and enum_val.lower() == v.lower():
                    v = enum_val
                    break

        cleaned[k] = v

    return cleaned
