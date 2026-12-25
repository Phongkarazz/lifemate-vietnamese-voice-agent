"""Optional Qwen3-ASR secondary transcriber and uncertainty-aware dual-ASR fallback."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.asr import build_asr_hotwords_prompt, clean_asr_transcript
from src.asr_context import SafeContextPreprocessor
from src.asr_slots import ASRProvenanceRecord, extract_critical_slots
from src.preprocessor_a import strip_accents


class Qwen3ASRTranscriber:
    """Optional experimental secondary recognizer wrapping `Qwen/Qwen3-ASR-0.6B`."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-ASR-0.6B",
        device: str = "cpu",
        cache_path: Optional[ str | Path ] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: Dict[str, Dict[str, Any]] = {}
        if self.cache_path and self.cache_path.is_file():
            try:
                self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.cache = {}
        self._model = None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        import sys
        import types
        import torch

        # Optional Japanese forced-aligner dependency (`nagisa`) has no prebuilt cp314 wheel
        # on Windows and is unused when `forced_aligner=None` for Vietnamese ASR.
        for opt_mod in ("nagisa", "soynlp"):
            if opt_mod not in sys.modules:
                try:
                    __import__(opt_mod)
                except ImportError:
                    sys.modules[opt_mod] = types.ModuleType(opt_mod)

        from qwen_asr import Qwen3ASRModel

        use_cuda = self.device == "cuda" and torch.cuda.is_available()
        dtype = torch.bfloat16 if use_cuda else torch.float32
        dev_map = "cuda:0" if use_cuda else "cpu"
        self._model = Qwen3ASRModel.from_pretrained(
            self.model_name,
            dtype=dtype,
            device_map=dev_map,
            max_new_tokens=256,
        )

    def save_cache(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self.cache, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def transcribe_file(
        self,
        wav_path: Path,
        context_hint: str = "",
        cache_key: Optional[str] = None,
    ) -> Tuple[str, float]:
        key = cache_key or str(wav_path)
        if key in self.cache and isinstance(self.cache[key], dict) and self.cache[key].get("text"):
            return self.cache[key]["text"], float(self.cache[key].get("latency_sec", 0.0))

        self._load_model()
        import numpy as np
        import soundfile as sf

        audio_data, sr = sf.read(str(wav_path), dtype="float32")
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)
        t0 = time.perf_counter()
        results = self._model.transcribe(
            audio=(audio_data, int(sr)),
            context=context_hint or "",
            language="Vietnamese",
        )
        latency = time.perf_counter() - t0
        text = results[0].text.strip() if results else ""
        self.cache[key] = {"text": text, "latency_sec": round(latency, 4)}
        return text, latency


class UncertaintyAwareASRFallback:
    """Uncertainty-based dual-ASR fallback pipeline:
    - Uses Whisper (`faster-whisper-large-v3-turbo`) as primary recognizer.
    - Evaluates acoustic confidence + phonetic/slot risk triggers.
    - Invokes secondary recognizer (`Qwen/Qwen3-ASR-0.6B`) ONLY when uncertainty or
      slot risk affects a critical slot.
    - Compares structured critical slots (`numbers_amounts`, `dates_times`,
      `negation_cancellation`, `proper_nouns_entities`) between Whisper and Qwen3-ASR.
    - Never silently guesses between conflicting names, amounts, dates, or negations;
      preserves explicit ambiguity metadata for downstream agent clarification.
    """

    def __init__(
        self,
        whisper_model_path: str = "models/whisper-large-v3-turbo",
        qwen_model_name: str = "Qwen/Qwen3-ASR-0.6B",
        device: str = "cpu",
        whisper_cache_path: Optional[str | Path] = None,
        qwen_cache_path: Optional[str | Path] = None,
        avg_logprob_threshold: float = -0.35,
        always_verify_critical_writes: bool = True,
    ):
        self.whisper_model_path = whisper_model_path
        self.device = device
        self.avg_logprob_threshold = avg_logprob_threshold
        self.always_verify_critical_writes = always_verify_critical_writes
        self.safe_preprocessor = SafeContextPreprocessor(sim_threshold=0.80)
        self.qwen_asr = Qwen3ASRTranscriber(
            model_name=qwen_model_name,
            device=device,
            cache_path=qwen_cache_path,
        )
        self.whisper_cache_path = Path(whisper_cache_path) if whisper_cache_path else None
        self.whisper_cache: Dict[str, Dict[str, Any]] = {}
        if self.whisper_cache_path and self.whisper_cache_path.is_file():
            try:
                self.whisper_cache = json.loads(self.whisper_cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.whisper_cache = {}
        self._whisper_model = None

    def _load_whisper(self) -> None:
        if self._whisper_model is not None:
            return
        from faster_whisper import WhisperModel

        compute_type = "float16" if self.device == "cuda" else "int8"
        self._whisper_model = WhisperModel(
            self.whisper_model_path,
            device=self.device,
            compute_type=compute_type,
        )

    def save_caches(self) -> None:
        if self.whisper_cache_path:
            self.whisper_cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.whisper_cache_path.write_text(
                json.dumps(self.whisper_cache, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        self.qwen_asr.save_cache()

    def transcribe_whisper_with_confidence(
        self,
        wav_path: Path,
        initial_prompt: str = "",
        cache_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        key = cache_key or str(wav_path)
        if key in self.whisper_cache and isinstance(self.whisper_cache[key], dict):
            return self.whisper_cache[key]

        self._load_whisper()
        import numpy as np
        import soundfile as sf

        audio_data, sr = sf.read(str(wav_path), dtype="float32")
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)
        if sr != 16000:
            import soxr

            audio_data = soxr.resample(audio_data, sr, 16000)

        t0 = time.perf_counter()
        segments_iter, info = self._whisper_model.transcribe(
            audio_data,
            language="vi",
            beam_size=5,
            temperature=0.0,
            condition_on_previous_text=False,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            compression_ratio_threshold=2.2,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            vad_filter=True,
            initial_prompt=initial_prompt or None,
        )
        segments = list(segments_iter)
        latency = time.perf_counter() - t0

        raw_text = " ".join(s.text.strip() for s in segments).strip()
        avg_logprob = (
            sum(s.avg_logprob for s in segments) / len(segments) if segments else -1.0
        )
        max_no_speech = max((s.no_speech_prob for s in segments), default=0.0)
        max_comp_ratio = max((s.compression_ratio for s in segments), default=1.0)

        entry = {
            "raw_text": raw_text,
            "avg_logprob": round(float(avg_logprob), 4),
            "no_speech_prob": round(float(max_no_speech), 4),
            "compression_ratio": round(float(max_comp_ratio), 4),
            "latency_sec": round(latency, 4),
        }
        self.whisper_cache[key] = entry
        return entry

    def should_trigger_secondary_asr(
        self,
        whisper_meta: Dict[str, Any],
        whisper_cleaned: str,
        correction_reasons: List[str],
        slots: Dict[str, Any],
        sample: Dict[str, Any],
    ) -> Tuple[bool, List[str]]:
        triggers: List[str] = []
        avg_lp = float(whisper_meta.get("avg_logprob", -1.0))
        comp_ratio = float(whisper_meta.get("compression_ratio", 1.0))

        if avg_lp < self.avg_logprob_threshold:
            triggers.append(f"low_whisper_logprob({avg_lp:.3f}<{self.avg_logprob_threshold})")
        if not whisper_cleaned or len(whisper_cleaned.split()) < 3:
            triggers.append("empty_or_too_short_whisper_transcript")
        if comp_ratio > 1.85:
            triggers.append(f"high_compression_ratio({comp_ratio:.2f})")
        if correction_reasons:
            triggers.append("phonetic_or_entity_repair_triggered")
        if slots["negation_cancellation"]:
            triggers.append("critical_slot:negation_or_self_repair")
        if self.always_verify_critical_writes and (
            slots["numbers_amounts"] or slots["proper_nouns_entities"]
        ):
            installed = set(((sample.get("context") or {}).get("installed_apps") or {}).keys())
            write_sensitive_apps = {"banking", "ewallet", "bill_payment", "stocks", "sms", "chat_ott", "alarm", "calendar", "ride_hailing"}
            if installed & write_sensitive_apps and avg_lp < -0.18:
                triggers.append("critical_write_slot_verification")

        return (len(triggers) > 0), triggers

    def resolve_and_preserve_ambiguity(
        self,
        sample: Dict[str, Any],
        raw_whisper: str,
        whisper_cleaned: str,
        whisper_meta: Dict[str, Any],
        qwen_raw: Optional[str],
        correction_reasons: List[str],
        trigger_reasons: List[str],
        current_hybrid_text: str,
        qwen_latency: float,
    ) -> ASRProvenanceRecord:
        sample_id = sample.get("id", "unknown")
        audio_path = sample.get("audio", "")
        w_latency = float(whisper_meta.get("latency_sec", 0.0))

        w_slots = extract_critical_slots(whisper_cleaned, sample)

        if qwen_raw is None:
            return ASRProvenanceRecord(
                sample_id=sample_id,
                audio_path=audio_path,
                raw_whisper_transcript=raw_whisper,
                whisper_cleaned_transcript=whisper_cleaned,
                qwen3_asr_transcript=None,
                current_hybrid_transcript=current_hybrid_text,
                fallback_corrected_transcript=whisper_cleaned,
                secondary_asr_invoked=False,
                trigger_reasons=trigger_reasons,
                correction_reasons=correction_reasons,
                confidence_evidence={
                    "whisper_avg_logprob": whisper_meta.get("avg_logprob"),
                    "whisper_no_speech_prob": whisper_meta.get("no_speech_prob"),
                    "whisper_slots": w_slots,
                    "resolution": "primary_high_confidence",
                },
                conflict_detected=False,
                ambiguous_slots={},
                clarification_prompt=None,
                whisper_latency_sec=w_latency,
                qwen3_latency_sec=0.0,
                total_latency_sec=w_latency,
            )

        qwen_cleaned, qwen_reasons = self.safe_preprocessor.preprocess_with_evidence(qwen_raw, sample)
        q_slots = extract_critical_slots(qwen_cleaned, sample)

        ambiguous_slots: Dict[str, Any] = {}
        final_text = whisper_cleaned
        final_reasons = list(correction_reasons)

        # 0. Rescue empty Whisper transcript or Whisper subtitle/prompt-echo hallucination using Qwen3-ASR-0.6B
        whisper_had_hallucination = any(
            r in ("removed_whisper_subtitle_hallucination", "removed_whisper_prompt_echo")
            for r in correction_reasons
        )
        if (not whisper_cleaned or whisper_had_hallucination) and qwen_cleaned:
            final_text = qwen_cleaned
            final_reasons.append("qwen3_rescued_whisper_hallucination_or_empty")
            final_reasons.extend(qwen_reasons)
            w_slots = q_slots

        # 1. Check context-grounded proper nouns: if Qwen3-ASR recovered an exact context entity
        #    (e.g. contact name or brand in sample context) that Whisper missed due to phonetic distortion,
        #    verify whether Whisper has a conflicting valid entity or merely a garbled span.
        w_ents = set(w_slots["proper_nouns_entities"])
        q_ents = set(q_slots["proper_nouns_entities"])
        if q_ents != w_ents:
            only_in_q = q_ents - w_ents
            only_in_w = w_ents - q_ents
            if only_in_q and not only_in_w:
                # Qwen3-ASR recognized a context-grounded entity that Whisper missed completely
                # Check if we can safely align the span or adopt Qwen's context entity
                for ent in sorted(only_in_q):
                    final_reasons.append(f"qwen3_recovered_context_entity:{ent}")
            elif only_in_q and only_in_w:
                # Both recognizers found DIFFERENT valid context entities -> NEVER guess!
                ambiguous_slots["proper_nouns_entities"] = {
                    "whisper": sorted(w_ents),
                    "qwen3_asr": sorted(q_ents),
                }

        # 2. Check numbers / amounts conflict
        w_nums = set(w_slots["numbers_amounts"])
        q_nums = set(q_slots["numbers_amounts"])
        if w_nums != q_nums and (w_nums and q_nums):
            ambiguous_slots["numbers_amounts"] = {
                "whisper": sorted(w_nums),
                "qwen3_asr": sorted(q_nums),
            }

        # 3. Check dates / times conflict
        w_dt = set(w_slots["dates_times"])
        q_dt = set(q_slots["dates_times"])
        if w_dt != q_dt and (w_dt and q_dt):
            ambiguous_slots["dates_times"] = {
                "whisper": sorted(w_dt),
                "qwen3_asr": sorted(q_dt),
            }

        # 4. Check negation / cancellation conflict
        w_neg = set(w_slots["negation_cancellation"])
        q_neg = set(q_slots["negation_cancellation"])
        if w_neg != q_neg:
            ambiguous_slots["negation_cancellation"] = {
                "whisper": sorted(w_neg),
                "qwen3_asr": sorted(q_neg),
            }

        conflict_detected = len(ambiguous_slots) > 0
        clarification_prompt = None
        if conflict_detected:
            slot_names_vi = {
                "proper_nouns_entities": "tên liên hệ/đối tượng",
                "numbers_amounts": "số tiền/số lượng",
                "dates_times": "thời gian/ngày giờ",
                "negation_cancellation": "ý định hủy/xác nhận lệnh",
            }
            conflict_desc = ", ".join(slot_names_vi.get(k, k) for k in ambiguous_slots)
            clarification_prompt = (
                f"[ASR_AMBIGUITY_GUARD] Phát hiện xung đột nhận dạng giọng nói ở ({conflict_desc}): "
                f"Whisper='{whisper_cleaned}' vs Qwen3-ASR='{qwen_cleaned}'. "
                f"Không tự ý đoán giá trị khi gọi tool ghi (write); hãy ưu tiên kiểm tra ngữ cảnh hoặc hỏi lại người dùng (sys.ask_missing_info)."
            )
            final_reasons.append(f"preserved_ambiguity_on_conflict:{','.join(ambiguous_slots.keys())}")

        return ASRProvenanceRecord(
            sample_id=sample_id,
            audio_path=audio_path,
            raw_whisper_transcript=raw_whisper,
            whisper_cleaned_transcript=whisper_cleaned,
            qwen3_asr_transcript=qwen_raw,
            current_hybrid_transcript=current_hybrid_text,
            fallback_corrected_transcript=final_text,
            secondary_asr_invoked=True,
            trigger_reasons=trigger_reasons,
            correction_reasons=final_reasons,
            confidence_evidence={
                "whisper_avg_logprob": whisper_meta.get("avg_logprob"),
                "whisper_no_speech_prob": whisper_meta.get("no_speech_prob"),
                "whisper_compression_ratio": whisper_meta.get("compression_ratio"),
                "whisper_slots": w_slots,
                "qwen3_slots": q_slots,
                "resolution": "conflict_ambiguity_preserved" if conflict_detected else "dual_asr_verified",
            },
            conflict_detected=conflict_detected,
            ambiguous_slots=ambiguous_slots,
            clarification_prompt=clarification_prompt,
            whisper_latency_sec=w_latency,
            qwen3_latency_sec=round(qwen_latency, 4),
            total_latency_sec=round(w_latency + qwen_latency, 4),
        )
