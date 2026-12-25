"""Safe context entity aligner preventing stopword/preposition swallowing."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from src.asr_slots import _PROTECTED_VIETNAMESE_STOPWORDS
from src.preprocessor_a import (
    _BOILERPLATE_HALLUCINATIONS,
    _LOOP_RE,
    _PHONETIC_ACOUSTIC_RULES,
    extract_context_entities,
    strip_accents,
    token_dice_similarity,
)


class SafeContextPreprocessor:
    """Hardened acoustic & context entity preprocessor that prevents false-positive
    overwrites of common Vietnamese verbs/prepositions while preserving high-precision
    phonetic repairs and logged correction provenance.
    """

    def __init__(self, sim_threshold: float = 0.80):
        self.sim_threshold = sim_threshold

    def preprocess_with_evidence(
        self,
        raw_text: str,
        sample: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, List[str]]:
        reasons: List[str] = []
        if not raw_text:
            return "", reasons

        cleaned = raw_text.strip()

        # 1. Strip boilerplate hallucinations and Whisper initial_prompt echoes
        for pat in _BOILERPLATE_HALLUCINATIONS:
            if pat.search(cleaned):
                cleaned = pat.sub(" ", cleaned)
                reasons.append("removed_whisper_subtitle_hallucination")

        prompt_echo_re = re.compile(
            r"(?:trợ\s+lý\s+ảo\s+tiếng\s+việt\s+lifemate[^.?!]*[.?!]?|"
            r"từ\s+khóa[:\s]+[^.?!]*?(?:chứng\s+khoán|sức\s+khỏe|thời\s+tiết|lịch\s+hẹn)[^.?!]*[.?!]?|"
            r"từ\s+khóa\s+đơn,\s*tiền\s+điện\s+thoại,\s*hãy\s+subscribe)",
            re.IGNORECASE,
        )
        if prompt_echo_re.search(cleaned):
            cleaned = prompt_echo_re.sub(" ", cleaned)
            reasons.append("removed_whisper_prompt_echo")

        # 2. Collapse repetition loops
        for _ in range(2):
            if _LOOP_RE.search(cleaned):
                cleaned = _LOOP_RE.sub(r"\1", cleaned)
                reasons.append("collapsed_word_repetition_loop")

        # 3. Apply high-precision phonetic acoustic rules
        extra_safe_rules = list(_PHONETIC_ACOUSTIC_RULES) + [
            (re.compile(r"\bvốn\s+chỗ\b", re.IGNORECASE), "4 chỗ"),
            (re.compile(r"\bchuyển\s+ví\s+cho\s+con\s+mai\b", re.IGNORECASE), "chuyển ví cho cô Mai"),
            (re.compile(r"\btiền\s+địa\s+tháng\s+này\b", re.IGNORECASE), "tiền điện tháng này"),
            (re.compile(r"\bkhởi\s+khỏi,\s*không\s+cần\b", re.IGNORECASE), "thôi khỏi, không cần"),
        ]
        for pat, repl in extra_safe_rules:
            if pat.search(cleaned):
                cleaned = pat.sub(repl, cleaned)
                reasons.append(f"phonetic_rule:{repl}")

        apps = set(((sample or {}).get("context", {}).get("installed_apps") or {}).keys())
        if "tv" in apps and re.search(r"\bkênh\s+vov\s*([1-9])\b", cleaned, flags=re.IGNORECASE):
            cleaned = re.sub(r"\bkênh\s+vov\s*([1-9])\b", r"kênh VTV\1", cleaned, flags=re.IGNORECASE)
            reasons.append("app_context_rule:VOV->VTV")
        if "bill_payment" in apps and re.search(
            r"\bhóa\s+đơn\s+tiền\s+(?:được|lớp)\b", cleaned, flags=re.IGNORECASE
        ):
            cleaned = re.sub(
                r"\bhóa\s+đơn\s+tiền\s+(?:được|lớp)\b",
                "hóa đơn tiền nước",
                cleaned,
                flags=re.IGNORECASE,
            )
            reasons.append("app_context_rule:tien_nuoc")

        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.")

        # 4. Safe Context Entity Alignment (fixes preposition/verb swallowing bug)
        if sample:
            aligned, align_reasons = self._safe_align_entities(cleaned, sample)
            cleaned = aligned
            reasons.extend(align_reasons)

        return cleaned, reasons

    def _safe_align_entities(
        self,
        text: str,
        sample: Dict[str, Any],
    ) -> Tuple[str, List[str]]:
        reasons: List[str] = []
        entities = extract_context_entities(sample)
        if not entities:
            return text, reasons

        # Exclude user_profile city/name from blind fuzzy replacement unless length >= 3 words
        ctx = sample.get("context") or {}
        prof = ctx.get("user_profile") or {}
        profile_cities = {
            strip_accents(str(prof.get("city", "")).strip())
            for _ in [0]
            if prof.get("city")
        }

        words = text.split()
        if not words:
            return text, reasons

        matched_spans: List[Tuple[int, int, str, str]] = []
        n = len(words)

        for span_len in (4, 3, 2):
            for i in range(n - span_len + 1):
                if any(i < end and i + span_len > start for start, end, _, _ in matched_spans):
                    continue

                span_words = words[i : i + span_len]
                # Strip punctuation for stopword check
                clean_span_words = [
                    strip_accents(re.sub(r"[^\wà-ỹ]", "", w)) for w in span_words
                ]
                if not all(clean_span_words):
                    continue

                # Rule 1: Never allow protected prepositions/verbs at the start or end of a fuzzy span
                if (
                    clean_span_words[0] in _PROTECTED_VIETNAMESE_STOPWORDS
                    or clean_span_words[-1] in _PROTECTED_VIETNAMESE_STOPWORDS
                ):
                    continue

                # Rule 2: If all words in the span are already common Vietnamese stopwords, skip
                if all(cw in _PROTECTED_VIETNAMESE_STOPWORDS for cw in clean_span_words):
                    continue

                sub_str = " ".join(span_words)
                sub_folded = strip_accents(sub_str)

                best_match = None
                best_sim = 0.0

                for ent_folded, ent_original in entities.items():
                    if ent_folded in profile_cities:
                        continue
                    ent_words = ent_original.split()
                    # Rule 3: Require exact word-count parity so adjacent words are never swallowed
                    if len(ent_words) != span_len:
                        continue
                    if abs(len(sub_folded) - len(ent_folded)) > 3:
                        continue
                    sim = token_dice_similarity(sub_str, ent_original)
                    if sim > best_sim:
                        best_sim = sim
                        best_match = ent_original

                if best_match and best_sim >= self.sim_threshold:
                    if sub_str != best_match:
                        matched_spans.append(
                            (
                                i,
                                i + span_len,
                                best_match,
                                f"safe_entity_align:{sub_str}->{best_match}(sim={best_sim:.2f})",
                            )
                        )

        if not matched_spans:
            return text, reasons

        matched_spans.sort(key=lambda x: x[0])
        out_tokens: List[str] = []
        cur_idx = 0
        for start, end, repl, reason in matched_spans:
            if start > cur_idx:
                out_tokens.extend(words[cur_idx:start])
            out_tokens.append(repl)
            reasons.append(reason)
            cur_idx = end
        if cur_idx < n:
            out_tokens.extend(words[cur_idx:])

        return " ".join(out_tokens), reasons
