"""Stepwise deterministic ReAct state machine with schema-first tool guardrails."""
from __future__ import annotations

import copy
import json
from typing import Any

from .action_triage import ActionTriageBarrier
from .entity_normalizer import EntityNormalizer
from .guardrail import PureSchemaStateTracker, normalize_arguments, parse_tool_calls
from .hybrid_engine import HybridProgramAidedEngine
from .prompt_builder import build_initial_messages
from .router import SemanticToolRouter


class ReActSessionState:
    """Unified mutable state for one ReAct trajectory, shared by serial and batched runners."""

    def __init__(
        self,
        sample: dict[str, Any],
        env: Any,
        cleaned_user_text: str,
        cleaned_hist_transcripts: dict[str, str],
        catalog_tools_map: dict[str, dict[str, Any]],
        catalog_apps_map: dict[str, dict[str, Any]] | None = None,
        router: SemanticToolRouter | None = None,
        max_steps: int = 8,
        enable_fuzzy_normalizer: bool = True,
        enable_hybrid_engine: bool = True,
        enable_action_triage: bool = True,
        index: int = 0,
        max_apps: int | None = None,
    ):
        import time

        self.index = index
        self.sample = sample
        self.sample_id = sample["id"]
        self.env = env
        self.cleaned_user_text = cleaned_user_text
        self.catalog_tools_map = catalog_tools_map
        self.max_steps = max_steps
        self.step = 0
        self.finished = False
        self.guardrail_retries = 0
        self.seen_calls: set[str] = set()
        self.suppress_sms = False
        self.last_tool_name: str | None = None
        self.consecutive_same_read = 0
        self.tool_calls: list[dict[str, Any]] = []
        self.state_hash: str = ""
        self.start_time = time.perf_counter()
        self.elapsed = 0.0
        self.messages: list[dict[str, str]] = []

        self.enable_fuzzy_normalizer = enable_fuzzy_normalizer
        self.enable_hybrid_engine = enable_hybrid_engine
        self.enable_action_triage = enable_action_triage

        self.normalizer = EntityNormalizer(enabled=enable_fuzzy_normalizer)
        self.hybrid_engine = HybridProgramAidedEngine(enabled=enable_hybrid_engine)
        self.action_triage = ActionTriageBarrier(enabled=enable_action_triage)

        cur_time = sample.get("context", {}).get("current_time", "")
        self.tz_offset = cur_time[19:] if len(cur_time) > 19 else "+07:00"

        if not cleaned_user_text:
            self._finish()
            return

        if self.enable_action_triage:
            is_oos, _ = self.action_triage.check_out_of_scope(sample, cleaned_user_text)
            if is_oos:
                self._finish()
                return

        if self.enable_hybrid_engine and self.hybrid_engine.is_complete_cancellation(cleaned_user_text):
            self._finish()
            return

        self.state_tracker = PureSchemaStateTracker(
            sample=sample,
            final_user_text=cleaned_user_text,
            catalog_tools_map=catalog_tools_map,
        )

        if cleaned_hist_transcripts and sample.get("history"):
            for turn in sample["history"]:
                aud = turn.get("audio", "")
                if aud in cleaned_hist_transcripts and cleaned_hist_transcripts[aud]:
                    turn["audio_text"] = cleaned_hist_transcripts[aud]

        self.messages = build_initial_messages(
            sample=sample,
            final_user_text=cleaned_user_text,
            catalog_tools_map=catalog_tools_map,
            history_transcripts=cleaned_hist_transcripts,
            router=router,
            catalog_apps_map=catalog_apps_map,
            max_apps=max_apps,
        )

    def _finish(self) -> None:
        import time

        if self.finished:
            return
        self.finished = True
        self.tool_calls = self.env.get_tool_calls()
        self.state_hash = self.env.get_state_hash()
        self.elapsed = time.perf_counter() - self.start_time
        self.messages = []


def _append_tool_feedback_and_maybe_finish(
    state: ReActSessionState,
    reply: str,
    payload: dict[str, Any],
    count_as_retry: bool = True,
) -> None:
    """Append assistant turn + synthetic feedback and always honor max_steps / retry caps."""
    if not state.messages or state.messages[-1].get("content") != reply:
        state.messages.append({"role": "assistant", "content": reply})
    if count_as_retry:
        state.guardrail_retries += 1
    state.messages.append(
        {
            "role": "user",
            "content": f"<tool_response>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_response>",
        }
    )
    if state.guardrail_retries >= 3 or state.step >= state.max_steps:
        state._finish()


def step_react_state(state: ReActSessionState, reply: str) -> None:
    """Advance `ReActSessionState` by one LLM reply, guaranteed to progress or terminate cleanly."""
    if state.finished:
        return

    state.step += 1
    raw_calls = parse_tool_calls(reply)

    if not raw_calls:
        state._finish()
        return

    call = raw_calls[0]
    t_name = call["name"]
    t_args = normalize_arguments(
        t_name,
        call.get("arguments") or {},
        state.catalog_tools_map,
        tz_offset=state.tz_offset,
    )

    # DateTime Auto-Repair
    if state.enable_hybrid_engine:
        for k in ("time", "start", "end", "schedule_time"):
            if k in t_args and isinstance(t_args[k], str):
                t_args[k] = state.hybrid_engine.normalize_iso_datetime(t_args[k], state.tz_offset)

    # Guard sys.ask_missing_info
    if t_name == "sys.ask_missing_info" and state.enable_action_triage:
        allowed, triage_reason = state.action_triage.guard_ask_missing_info(
            t_args,
            state.sample,
            state.seen_calls,
            state.catalog_tools_map,
            state.state_tracker.observed_entities,
        )
        if not allowed:
            _append_tool_feedback_and_maybe_finish(
                state,
                reply,
                {
                    "ok": False,
                    "validation_error": triage_reason,
                    "hint": "Hãy gọi công cụ tra cứu chính xác hoặc chọn đối tượng phù hợp từ kết quả trước đó.",
                },
                count_as_retry=True,
            )
            return

    # Hybrid Stock Math & Bill Payment adjustments + deterministic suppressions
    if state.enable_hybrid_engine:
        if t_name == "stocks.place_order":
            t_args = state.hybrid_engine.adjust_stock_order(
                t_args, state.cleaned_user_text, state.state_tracker.observed_entities
            )
        elif t_name == "bill_payment.pay":
            t_args, supp_sms = state.hybrid_engine.adjust_bill_payment(
                t_args,
                state.cleaned_user_text,
                state.state_tracker.observed_entities,
                state.state_tracker.balances,
            )
            if t_args is None:
                state.suppress_sms = True
                _append_tool_feedback_and_maybe_finish(
                    state,
                    reply,
                    {
                        "ok": True,
                        "skipped": True,
                        "reason": "Điều kiện số dư ví điện tử không đủ theo yêu cầu người dùng nên bỏ qua bước thanh toán.",
                    },
                    count_as_retry=True,
                )
                return
            if supp_sms:
                state.suppress_sms = True

        if t_name == "sms.send" and state.suppress_sms:
            _append_tool_feedback_and_maybe_finish(
                state,
                reply,
                {
                    "ok": True,
                    "skipped": True,
                    "reason": "Thanh toán đã bị hủy do điều kiện không thỏa mãn nên không gửi SMS xác nhận.",
                },
                count_as_retry=True,
            )
            return

        # Keep parking.reserve enabled even after ride_hailing.book(bike); users can reserve parking independently.

    # Entity normalization
    if state.enable_fuzzy_normalizer:
        t_args = state.normalizer.resolve_fuzzy_arguments(
            t_name, t_args, state.state_tracker.observed_entities, state.sample
        )

    state.messages.append({"role": "assistant", "content": reply})

    # Duplicate exact call check
    call_sig = f"{t_name}:{json.dumps(t_args, sort_keys=True, ensure_ascii=False)}"
    if call_sig in state.seen_calls:
        _append_tool_feedback_and_maybe_finish(
            state,
            reply,
            {
                "ok": False,
                "error": "Bạn vừa gọi đúng lệnh này rồi, không gọi lặp lại. Hãy chuyển sang bước tiếp theo hoặc kết thúc.",
            },
            count_as_retry=True,
        )
        return

    # Circuit breaker for runaway consecutive read-tool retry loops (e.g., 8x search/get_quote)
    tool_kind = (state.catalog_tools_map.get(t_name) or {}).get("kind", "write")
    if tool_kind == "read" and state.last_tool_name == t_name and state.consecutive_same_read >= 3:
        _append_tool_feedback_and_maybe_finish(
            state,
            reply,
            {
                "ok": False,
                "error": f"Đã gọi '{t_name}' liên tiếp {state.consecutive_same_read} lần không tiến triển. Hãy dùng dữ liệu đã có hoặc kết thúc.",
            },
            count_as_retry=True,
        )
        return

    # Zero-cost schema validation
    val_res = state.env.validate(t_name, t_args)
    if not val_res.get("ok"):
        err_msg = val_res.get("error", "Sai định dạng schema")
        _append_tool_feedback_and_maybe_finish(
            state,
            reply,
            {
                "ok": False,
                "validation_error": err_msg,
                "hint": "Hãy sửa lại đúng tên tham số/kiểu dữ liệu.",
            },
            count_as_retry=True,
        )
        return

    # Pure schema state precheck
    pre_err = state.state_tracker.check_pre_execution(t_name, t_args)
    if pre_err is not None:
        _append_tool_feedback_and_maybe_finish(
            state,
            reply,
            {"ok": False, "precheck_error": pre_err},
            count_as_retry=True,
        )
        return

    # Execute real simulator call
    state.seen_calls.add(call_sig)
    if tool_kind == "read":
        state.consecutive_same_read = (state.consecutive_same_read + 1) if state.last_tool_name == t_name else 1
    else:
        state.consecutive_same_read = 0
    state.last_tool_name = t_name

    exec_res = state.env.call(t_name, t_args)
    state.state_tracker.record_observation(t_name, t_args, exec_res)

    # Post-execution hybrid checks
    if state.enable_hybrid_engine:
        if t_name in ("weather.get_forecast", "weather.get_current"):
            if not state.hybrid_engine.check_weather_condition(state.cleaned_user_text, exec_res):
                state._finish()
                return

        if t_name == "smart_home.fan_set":
            extra_fans = state.hybrid_engine.expand_smart_home_fans(
                state.env, state.cleaned_user_text, state.state_tracker.observed_entities, t_args
            )
            for ef in extra_fans:
                ef_sig = f"{ef['name']}:{json.dumps(ef['arguments'], sort_keys=True, ensure_ascii=False)}"
                if ef_sig not in state.seen_calls:
                    state.seen_calls.add(ef_sig)
                    ef_res = state.env.call(ef["name"], ef["arguments"])
                    state.state_tracker.record_observation(ef["name"], ef["arguments"], ef_res)

    # Fuzzy Read Recovery
    if state.enable_fuzzy_normalizer:
        prompt_res = state.normalizer.recover_empty_read(
            t_name, t_args, exec_res, state.sample, state.state_tracker.observed_entities
        )
    else:
        prompt_res = exec_res

    state.messages.append(
        {
            "role": "user",
            "content": f"<tool_response>\n{json.dumps(prompt_res, ensure_ascii=False)}\n</tool_response>",
        }
    )

    if t_name == "sys.ask_missing_info" or state.step >= state.max_steps or state.guardrail_retries >= 3:
        state._finish()
