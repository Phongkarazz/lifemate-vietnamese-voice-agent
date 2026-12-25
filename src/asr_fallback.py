"""Backward-compatible facade for optional dual-ASR fallback and safe entity alignment."""
from __future__ import annotations

from src.asr_context import SafeContextPreprocessor
from src.asr_qwen_fallback import Qwen3ASRTranscriber, UncertaintyAwareASRFallback
from src.asr_slots import (
    _DATE_TIME_PATTERNS,
    _NEGATION_CANCEL_PATTERNS,
    _PROTECTED_VIETNAMESE_STOPWORDS,
    _VI_NUMBER_WORDS,
    ASRProvenanceRecord,
    extract_critical_slots,
)

__all__ = [
    "ASRProvenanceRecord",
    "Qwen3ASRTranscriber",
    "SafeContextPreprocessor",
    "UncertaintyAwareASRFallback",
    "_DATE_TIME_PATTERNS",
    "_NEGATION_CANCEL_PATTERNS",
    "_PROTECTED_VIETNAMESE_STOPWORDS",
    "_VI_NUMBER_WORDS",
    "extract_critical_slots",
]
