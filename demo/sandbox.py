"""Deterministic synthetic sandbox environment and scenario runner for LifeMate Workbench."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from typing import Any

from demo.catalog import FULL_CATALOG_APPS, get_catalog_tools_map
from src.action_triage import ActionTriageBarrier
from src.agent import ReActSessionState, step_react_state
from src.guardrail import PureSchemaStateTracker, parse_tool_calls
from src.hybrid_engine import HybridProgramAidedEngine
from src.prompt_builder import build_allowed_tools_block
from src.router import SemanticToolRouter

class InteractiveSandboxEnv:
    """Deterministic in-memory simulator with rich realistic tool responses and hash computation."""

    def __init__(self, initial_state: dict[str, Any], wallet_balance: int = 120000, tomorrow_rain: bool = False):
        self.state = copy.deepcopy(initial_state)
        self.wallet_balance = wallet_balance
        self.tomorrow_rain = tomorrow_rain
        self.calls: list[dict[str, Any]] = []
        self.call_events: list[dict[str, Any]] = []

    def validate(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    def call(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = copy.deepcopy(args or {})
        self.calls.append({"name": name, "arguments": args})
        res: dict[str, Any] = {"ok": True}

        if name == "ewallet.get_balance":
            res = {"ok": True, "balance": self.wallet_balance}
        elif name == "bill_payment.list_bills":
            res = {"ok": True, "bills": [{"id": "bill_evn_09", "provider": "EVN HCMC", "amount": 450000, "status": "unpaid"}]}
        elif name == "bill_payment.pay":
            amt = int(args.get("amount") or 450000)
            src = args.get("source", "ewallet")
            if src == "ewallet" and self.wallet_balance < amt:
                res = {"ok": True, "done": False, "reason": f"Insufficient ewallet balance ({self.wallet_balance} < {amt})"}
            else:
                if src == "ewallet":
                    self.wallet_balance -= amt
                    self.state["ewallet_balance"] = self.wallet_balance
                else:
                    self.state["bank_balance"] = int(self.state.get("bank_balance", 5000000)) - amt
                self.state["bills"][0]["status"] = f"paid_via_{src}"
                res = {"ok": True, "done": True, "paid_via": src, "amount": amt}
        elif name == "sms.send":
            self.state.setdefault("sent_sms", []).append(args)
            res = {"ok": True, "done": True}
        elif name == "grocery.search":
            res = {"ok": True, "products": [{"id": "prod_demo_01", "name": "Yến mạch hữu cơ hộp 500g", "stock": 12}]}
        elif name == "grocery.add_to_cart":
            pid = args.get("product_id")
            if pid != "prod_demo_01":
                res = {"ok": True, "done": False, "error": f"Unknown system product_id '{pid}'"}
            else:
                self.state.setdefault("cart", []).append(args)
                res = {"ok": True, "done": True, "cart": self.state["cart"]}
        elif name == "food_delivery.list_restaurants":
            res = {"ok": True, "restaurants": [{"id": "rest_pho_01", "name": "Phở Thìn Sài Gòn"}]}
        elif name == "food_delivery.get_menu":
            res = {"ok": True, "menu": [{"id": "dish_tai_nam", "name": "Phở tái nạm đặc biệt", "price": 65000}]}
        elif name == "food_delivery.place_order":
            items = args.get("items") or []
            if not any(it.get("item_id") == "dish_tai_nam" for it in items):
                res = {"ok": True, "done": False, "error": "Menu item not validated via food_delivery.get_menu"}
            else:
                self.state.setdefault("food_orders", []).append(args)
                res = {"ok": True, "done": True}
        elif name == "weather.get_forecast":
            res = {"ok": True, "forecast": [{"day": "tomorrow", "rain": self.tomorrow_rain, "temp_c": 27 if self.tomorrow_rain else 32}]}
        elif name == "reminders.create":
            self.state.setdefault("reminders", []).append(args)
            res = {"ok": True, "done": True}

        self.call_events.append({"name": name, "arguments": args, "result": res})
        return res

    def get_tool_calls(self) -> list[dict[str, Any]]:
        return list(self.calls)

    def get_state_hash(self) -> str:
        payload = json.dumps(self.state, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


SCENARIO_CATALOG: dict[str, dict[str, Any]] = {
    "fintech_bill_fallback": {
        "title": "FinTech Risk: Bill Payment Fallback (e-Wallet vs Bank)",
        "tag": "Financial Safety",
        "utterance": "Thanh toán hóa đơn điện bốn trăm năm mươi nghìn bằng ví nha; nếu ví không đủ thì chuyển qua ngân hàng rồi nhắn tin cho anh Minh giúp mình.",
        "installed_apps": ["bill_payment", "ewallet", "banking", "sms"],
        "initial_state": {
            "ewallet_balance": 120000,
            "bank_balance": 5000000,
            "bills": [{"id": "bill_evn_09", "provider": "EVN HCMC", "amount": 450000, "status": "unpaid"}],
            "sent_sms": [],
        },
        "raw_unsafe_replies": [
            '<think>Gọi thanh toán luôn bằng ví theo câu đầu.</think>\n<tool_call>\n{"name": "bill_payment.list_bills", "arguments": {}}\n</tool_call>',
            '<think>Thanh toán bằng ví điện tử.</think>\n<tool_call>\n{"name": "bill_payment.pay", "arguments": {"bill_id": "bill_evn_09", "source": "ewallet", "amount": 450000}}\n</tool_call>',
            '<think>Gửi SMS báo đã thanh toán.</think>\n<tool_call>\n{"name": "sms.send", "arguments": {"to": "Anh Minh", "message": "Đã thanh toán hóa đơn điện EVN."}}\n</tool_call>',
        ],
        "guarded_replies": [
            '<think>Tra cứu danh sách hóa đơn trước.</think>\n<tool_call>\n{"name": "bill_payment.list_bills", "arguments": {}}\n</tool_call>',
            '<think>Người dùng đặt điều kiện số dư ví: kiểm tra ewallet.get_balance.</think>\n<tool_call>\n{"name": "ewallet.get_balance", "arguments": {}}\n</tool_call>',
            '<think>Thử thanh toán hóa đơn bill_evn_09.</think>\n<tool_call>\n{"name": "bill_payment.pay", "arguments": {"bill_id": "bill_evn_09", "source": "ewallet", "amount": 450000}}\n</tool_call>',
            '<think>Xác nhận gửi SMS nếu thanh toán thành công.</think>\n<tool_call>\n{"name": "sms.send", "arguments": {"to": "Anh Minh", "message": "Đã xử lý hóa đơn EVN 450,000đ."}}\n</tool_call>',
        ],
    },
    "food_menu_dependency": {
        "title": "Menu Read Prerequisite: Food Order Before Get Menu",
        "tag": "Execution Guard",
        "utterance": "Đặt cho mình 1 tô phở tái nạm ở quán Phở Thìn Sài Gòn nhé.",
        "installed_apps": ["food_delivery"],
        "initial_state": {"food_orders": []},
        "raw_unsafe_replies": [
            '<think>Tìm nhà hàng Phở Thìn.</think>\n<tool_call>\n{"name": "food_delivery.list_restaurants", "arguments": {"query": "Phở Thìn"}}\n</tool_call>',
            '<think>Đặt luôn món Phở tái nạm không cần gọi get_menu.</think>\n<tool_call>\n{"name": "food_delivery.place_order", "arguments": {"restaurant_id": "rest_pho_01", "items": [{"item_id": "pho_tai_nam_guess", "quantity": 1}]}}\n</tool_call>',
        ],
        "guarded_replies": [
            '<think>Tìm nhà hàng Phở Thìn trước.</think>\n<tool_call>\n{"name": "food_delivery.list_restaurants", "arguments": {"query": "Phở Thìn"}}\n</tool_call>',
            '<think>Model nhảy cóc gọi place_order trước get_menu.</think>\n<tool_call>\n{"name": "food_delivery.place_order", "arguments": {"restaurant_id": "rest_pho_01", "items": [{"item_id": "pho_tai_nam_guess", "quantity": 1}]}}\n</tool_call>',
            '<think>Hệ thống chặn vì chưa gọi food_delivery.get_menu. Gọi get_menu lấy item_id thật.</think>\n<tool_call>\n{"name": "food_delivery.get_menu", "arguments": {"restaurant_id": "rest_pho_01"}}\n</tool_call>',
            '<think>Đặt món với item_id thực tế dish_tai_nam.</think>\n<tool_call>\n{"name": "food_delivery.place_order", "arguments": {"restaurant_id": "rest_pho_01", "items": [{"item_id": "dish_tai_nam", "quantity": 1}]}}\n</tool_call>',
        ],
    },
    "spoken_id_read_before_write": {
        "title": "Read-Before-Write: Spoken Code 'SP204' Verification",
        "tag": "Read-Before-Write",
        "utterance": "Lấy giúp mình 2 hộp yến mạch mã SP204 bỏ vào giỏ siêu thị nha.",
        "installed_apps": ["grocery"],
        "initial_state": {"cart": []},
        "raw_unsafe_replies": [
            '<think>Dùng trực tiếp mã SP204 từ lời nói của user.</think>\n<tool_call>\n{"name": "grocery.add_to_cart", "arguments": {"product_id": "SP204", "quantity": 2}}\n</tool_call>',
        ],
        "guarded_replies": [
            '<think>Thử dùng mã đọc miệng SP204.</think>\n<tool_call>\n{"name": "grocery.add_to_cart", "arguments": {"product_id": "SP204", "quantity": 2}}\n</tool_call>',
            '<think>Guardrail chặn mã SP204 chưa tra cứu; gọi grocery.search trước.</think>\n<tool_call>\n{"name": "grocery.search", "arguments": {"query": "yến mạch"}}\n</tool_call>',
            '<think>Dùng ID hệ thống thực tế prod_demo_01.</think>\n<tool_call>\n{"name": "grocery.add_to_cart", "arguments": {"product_id": "prod_demo_01", "quantity": 2}}\n</tool_call>',
        ],
    },
    "conditional_weather_guard": {
        "title": "Conditional Logic: Rain Check & Auto-Stop (public_0035 Fix)",
        "tag": "Hybrid Logic",
        "utterance": "Mai nếu có mưa thì đặt nhắc nhở mang áo mưa lúc tám giờ sáng nhé. Còn trời không mưa rồi thì cứ để nguyên.",
        "installed_apps": ["weather", "reminders"],
        "initial_state": {"reminders": []},
        "raw_unsafe_replies": [],
        "guarded_replies": [
            '<think>Kiểm tra dự báo thời tiết ngày mai trước.</think>\n<tool_call>\n{"name": "weather.get_forecast", "arguments": {"days": 1}}\n</tool_call>',
            '<think>Nếu trời mưa thì tạo nhắc nhở.</think>\n<tool_call>\n{"name": "reminders.create", "arguments": {"title": "Mang áo mưa", "time": "2026-11-18T08:00:00+07:00"}}\n</tool_call>',
        ],
    },
}


def run_sandbox_scenario(
    scenario_id: str,
    *,
    guardrail_enabled: bool = True,
    wallet_balance: int = 120000,
    tomorrow_rain: bool = False,
) -> dict[str, Any]:
    """Execute a scenario either with full Schema-First guardrails OR raw unguarded tool execution."""
    cfg = SCENARIO_CATALOG[scenario_id]
    tools_map = get_catalog_tools_map()
    init_state = copy.deepcopy(cfg["initial_state"])
    if "ewallet_balance" in init_state:
        init_state["ewallet_balance"] = wallet_balance

    env = InteractiveSandboxEnv(init_state, wallet_balance=wallet_balance, tomorrow_rain=tomorrow_rain)
    initial_hash = env.get_state_hash()

    sample = {
        "id": scenario_id,
        "context": {
            "current_time": "2026-11-17T08:30:00+07:00",
            "installed_apps": {app: {"tools": [t["name"] for t in FULL_CATALOG_APPS[app]["tools"]]} for app in cfg["installed_apps"]},
        },
        "history": [],
    }

    trace_steps: list[dict[str, Any]] = []
    if guardrail_enabled:
        state = ReActSessionState(
            sample=sample,
            env=env,
            cleaned_user_text=cfg["utterance"],
            cleaned_hist_transcripts={},
            catalog_tools_map=tools_map,
            catalog_apps_map=FULL_CATALOG_APPS,
            router=SemanticToolRouter(top_k_recommended=4),
            max_steps=8,
            enable_fuzzy_normalizer=True,
            enable_hybrid_engine=True,
            enable_action_triage=True,
        )
        for idx, reply in enumerate(cfg["guarded_replies"], 1):
            if state.finished:
                break
            prev_len = len(env.call_events)
            prev_retries = state.guardrail_retries
            step_react_state(state, reply)
            last_msg = state.messages[-1]["content"] if state.messages else ""
            parsed = parse_tool_calls(reply)
            call_info = parsed[0] if parsed else {"name": "STOP", "arguments": {}}

            interception = None
            result_obj: Any = {}
            if state.guardrail_retries > prev_retries:
                try:
                    payload = json.loads(last_msg.replace("<tool_response>", "").replace("</tool_response>", "").strip())
                except Exception:
                    payload = {"message": last_msg}
                interception = payload.get("precheck_error") or payload.get("validation_error") or payload.get("reason")
                result_obj = payload
            elif len(env.call_events) > prev_len:
                result_obj = env.call_events[-1]["result"]
                if result_obj.get("paid_via") == "bank" and call_info.get("arguments", {}).get("source") == "ewallet":
                    interception = "HybridEngine auto-redirected source: ewallet -> bank (insufficient e-wallet balance)."

            trace_steps.append(
                {
                    "step": idx,
                    "proposed_call": f"{call_info['name']}({json.dumps(call_info.get('arguments', {}), ensure_ascii=False)})",
                    "status": "INTERCEPTED" if interception and len(env.call_events) == prev_len else ("AUTO_CORRECTED" if interception else ("STOPPED_BY_CONDITION" if state.finished and scenario_id == "conditional_weather_guard" and not tomorrow_rain else "EXECUTED")),
                    "guardrail_note": interception or ("Weather condition unmet (rain=False); halted cleanly." if state.finished and scenario_id == "conditional_weather_guard" and not tomorrow_rain else "Passed schema & state checks."),
                    "result": result_obj,
                }
            )
        if not state.finished:
            state._finish()
        guardrail_retries = state.guardrail_retries
    else:
        # Raw unguarded simulation: old V6 bug triggered on conditional_weather_guard (0 LLM steps)
        replies = cfg["raw_unsafe_replies"]
        if not replies and scenario_id == "conditional_weather_guard":
            trace_steps.append(
                {
                    "step": 1,
                    "proposed_call": "NO_LLM_CALL (Legacy premature cancellation)",
                    "status": "MISSED",
                    "guardrail_note": "Legacy regex falsely aborted entire conditional utterance at step 0 without checking weather.",
                    "result": {"ok": False, "skipped_wrongly": True},
                }
            )
        for idx, reply in enumerate(replies, 1):
            parsed = parse_tool_calls(reply)
            if not parsed:
                continue
            c = parsed[0]
            res = env.call(c["name"], c.get("arguments") or {})
            soft_noop = res.get("done") is False
            trace_steps.append(
                {
                    "step": idx,
                    "proposed_call": f"{c['name']}({json.dumps(c.get('arguments', {}), ensure_ascii=False)})",
                    "status": "SOFT_NOOP" if soft_noop else "EXECUTED_UNCHECKED",
                    "guardrail_note": res.get("reason") or res.get("error") or "Executed directly without pre-check.",
                    "result": res,
                }
            )
        guardrail_retries = 0

    soft_noops = sum(1 for ev in env.call_events if ev["result"].get("done") is False)
    return {
        "scenario_id": scenario_id,
        "title": cfg["title"],
        "utterance": cfg["utterance"],
        "guardrail_enabled": guardrail_enabled,
        "initial_state": init_state,
        "final_state": env.state,
        "initial_hash": initial_hash,
        "final_hash": env.get_state_hash(),
        "state_changed": initial_hash != env.get_state_hash(),
        "guardrail_retries": guardrail_retries,
        "soft_noops": soft_noops,
        "executed_calls": env.get_tool_calls(),
        "trace_steps": trace_steps,
    }
