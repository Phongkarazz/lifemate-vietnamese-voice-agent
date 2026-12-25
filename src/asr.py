"""Backward-compatible facade for offline Whisper ASR and hotword utilities."""
from __future__ import annotations

from .asr_text import (
    APP_DOMAIN_HOTWORDS,
    _HALLUCINATION_PATTERNS,
    _PHONETIC_RULES,
    _WORD_LOOP_RE,
    _append_unique_ci,
    _is_readable_hotword_enum,
    build_asr_hotwords_prompt,
    clean_asr_transcript,
)
from .asr_whisper import Transcriber

__all__ = [
    "APP_DOMAIN_HOTWORDS",
    "Transcriber",
    "_HALLUCINATION_PATTERNS",
    "_PHONETIC_RULES",
    "_WORD_LOOP_RE",
    "_append_unique_ci",
    "_is_readable_hotword_enum",
    "build_asr_hotwords_prompt",
    "clean_asr_transcript",
]
