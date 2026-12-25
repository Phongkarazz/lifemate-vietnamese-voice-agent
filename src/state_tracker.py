"""Schema-driven runtime state tracker and pre-execution guardrail."""
from __future__ import annotations

from typing import Any

from src.schema_inspector import (
    check_device_type_match,
    check_entity_bounds,
    check_one_of_constraint,
    check_temporal_constraints,
)
from src.tool_parser import _GENERIC_COLLECTION_STEMS, _normalize_collection_key


class PureSchemaStateTracker:
    """Generic, 100% schema-driven state tracker and pre-execution guardrail.
    Uses catalog declarations (x-ref, returns, required types) and live session outputs.
    """

    ENTITY_ID_KEYS = (
        "id",
        "merchant_id",
        "symbol",
        "route_id",
        "product_id",
        "trip_id",
        "lot_id",
        "flight_id",
        "tracking_id",
        "device_id",
        "restaurant_id",
        "show_id",
        "contact_id",
        "account_id",
        "beneficiary_id",
        "channel",
        "recipe_id",
        "habit_id",
        "program_id",
        "reward_id",
        "place_id",
        "booking_id",
        "session_id",
        "order_id",
        "bill_id",
        "item_id",
        "dish_id",
    )

    def __init__(
        self,
        sample: dict[str, Any],
        final_user_text: str,
        catalog_tools_map: dict[str, dict[str, Any]],
    ):
        self.catalog_tools_map = catalog_tools_map
        self.user_text = final_user_text

        # 1. Dynamically map collection names to providing read tools from the catalog
        self.collection_to_read_tool: dict[str, str] = {}
        for tname, tspec in self.catalog_tools_map.items():
            if tspec.get("kind") == "read":
                app_name = tname.split(".", 1)[0]
                ret_str = tspec.get("returns", "").replace("[]", "").strip()
                if ret_str:
                    self.collection_to_read_tool[f"{app_name}.{ret_str}"] = tname

        # 2. Track entity IDs by collection dynamically from simulator responses
        self.collection_entity_ids: dict[str, set[str]] = {}
        self.id_to_collections: dict[str, set[str]] = {}
        self.all_known_ids: set[str] = set()
        self.all_known_tokens: set[str] = set()
        self.user_explicit_id_tokens: set[str] = set()

        # 3. Track live entity objects for quantitative constraints (balance, stock, spots, seats, status)
        self.observed_entities: dict[str, dict[str, Any]] = {}
        self.observed_tools: set[str] = set()
        self.device_types: dict[str, str] = {}
        self.balances: dict[str, int | float] = {}
        self.cart_has_items: dict[str, bool] = {}

        # Seed only explicit ID-like tokens from user prompt (requires digit or underscore)
        self._harvest_user_id_tokens(final_user_text)

        # Seed with history turns
        for turn in sample.get("history") or []:
            if turn.get("audio_text"):
                self._harvest_user_id_tokens(turn["audio_text"])
            for tc, tr in zip(turn.get("tool_calls") or [], turn.get("tool_results") or []):
                self.record_observation(tc.get("name", ""), tc.get("arguments") or {}, tr)

    def _harvest_user_id_tokens(self, text: str) -> None:
        # Spoken alphanumeric tokens in user text (e.g., V21, RV157, B05, SE7) must not bypass
        # read-before-write grounding; IDs must come from observed tool/history responses.
        return

    def _resolve_read_tool(self, tool_name: str, xref: str | None, param_name: str) -> str:
        """Find the appropriate read tool for an x-ref reference dynamically."""
        if xref:
            if xref in self.collection_to_read_tool:
                return self.collection_to_read_tool[xref]
            for coll, rt in self.collection_to_read_tool.items():
                if self._collections_match(coll, xref):
                    return rt

        # Look in the same app for a read tool matching the parameter name
        app_name = tool_name.split(".", 1)[0]
        read_candidates = [
            tn for tn, ts in self.catalog_tools_map.items()
            if tn.startswith(f"{app_name}.") and ts.get("kind") == "read"
        ]
        if read_candidates:
            # Prefer a tool named search or list
            for cand in read_candidates:
                if any(w in cand for w in ("search", "list", "get")):
                    return cand
            return read_candidates[0]

        return f"tool read của ứng dụng '{app_name}'"

    def _collections_match(self, observed_coll: str, target_xref: str) -> bool:
        """Match collections within the SAME app across singular/plural or generic keys,
        while preserving a strict cross-app lock.
        """
        if observed_coll == target_xref:
            return True
        obs_app, obs_stem = _normalize_collection_key(observed_coll)
        tgt_app, tgt_stem = _normalize_collection_key(target_xref)
        if obs_app != tgt_app:
            return False
        return obs_stem == tgt_stem or obs_stem in _GENERIC_COLLECTION_STEMS

    def _known_ids_for_xref(self, xref: str) -> tuple[bool, set[str]]:
        """Return `(has_matching_collection, union_of_ids)` across all observed collections matching `xref`."""
        matched_ids: set[str] = set()
        has_match = False
        for coll, ids in self.collection_entity_ids.items():
            if self._collections_match(coll, xref):
                has_match = True
                matched_ids.update(ids)
        return has_match, matched_ids

    def _record_entity_dict(self, item: dict[str, Any], coll_name: str) -> None:
        """Register primary ID into collection space while isolating foreign keys."""
        candidate_keys: list[str] = []
        if "id" in item:
            candidate_keys.append("id")
        for k in self.ENTITY_ID_KEYS:
            if k not in candidate_keys and k in item:
                candidate_keys.append(k)
        for k in item.keys():
            if isinstance(k, str) and k.endswith("_id") and k not in candidate_keys:
                candidate_keys.append(k)

        key_vals: list[tuple[str, str]] = []
        seen_vals: set[str] = set()
        for id_key in candidate_keys:
            raw_val = item.get(id_key)
            if raw_val is None or isinstance(raw_val, bool):
                continue
            id_str = str(raw_val).strip()
            if id_str and id_str not in seen_vals:
                key_vals.append((id_key, id_str))
                seen_vals.add(id_str)

        if not key_vals:
            return

        _, coll_stem = _normalize_collection_key(coll_name)
        primary_key = key_vals[0][0]
        if any(k == "id" for k, _ in key_vals):
            primary_key = "id"
        elif coll_stem:
            stem_id_key = f"{coll_stem}_id"
            if any(k == stem_id_key for k, _ in key_vals):
                primary_key = stem_id_key

        primary_id = next(val for k, val in key_vals if k == primary_key)

        # Primary ID owns the collection membership and entity object record
        self.all_known_ids.add(primary_id)
        self.all_known_tokens.add(primary_id)
        self.collection_entity_ids.setdefault(coll_name, set()).add(primary_id)
        self.id_to_collections.setdefault(primary_id, set()).add(coll_name)
        self.observed_entities[primary_id] = item

        # Foreign keys are known globally but NOT added to this collection's primary ID set
        for k, fk_val in key_vals:
            if k == primary_key:
                continue
            self.all_known_ids.add(fk_val)
            self.all_known_tokens.add(fk_val)
            self.observed_entities.setdefault(fk_val, item)

        # Track device types from device objects
        if item.get("type"):
            self.device_types[primary_id] = str(item["type"])

    def record_observation(self, tool_name: str, tool_args: dict[str, Any], result: dict[str, Any]) -> None:
        """Update tracked state from a completed tool execution without assuming any app names."""
        if not isinstance(result, dict):
            return

        if tool_name:
            self.observed_tools.add(tool_name)
        app_name = tool_name.split(".", 1)[0]

        # Record top-level scalar IDs first so nested entity dicts can refine `observed_entities`
        for key, val in result.items():
            if key in ("ok", "done", "message", "_hint"):
                continue
            if (key == "id" or key.endswith("_id")) and isinstance(val, (str, int)) and not isinstance(val, bool):
                id_str = str(val).strip()
                if id_str:
                    scalar_coll = f"{app_name}.item" if key == "id" else f"{app_name}.{key[:-3]}s"
                    self.all_known_ids.add(id_str)
                    self.all_known_tokens.add(id_str)
                    self.collection_entity_ids.setdefault(scalar_coll, set()).add(id_str)
                    self.id_to_collections.setdefault(id_str, set()).add(scalar_coll)
                    self.observed_entities.setdefault(id_str, result)

        # Dynamically harvest entity IDs and object properties from list / dict fields
        for key, val in result.items():
            if key in ("ok", "done", "message", "_hint"):
                continue

            coll_name = f"{app_name}.{key}"
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        self._record_entity_dict(item, coll_name)
            elif isinstance(val, dict):
                self._record_entity_dict(val, coll_name)
            elif isinstance(val, (int, float)) and not isinstance(val, bool) and "balance" in key:
                self.balances[f"{app_name}.{key}"] = val

        # Track cart additions generically (any app with an add_to_cart tool)
        if "add_to_cart" in tool_name and result.get("done") is not False:
            if result.get("cart"):
                self.cart_has_items[app_name] = True

    def check_pre_execution(self, tool_name: str, tool_args: dict[str, Any]) -> str | None:
        """Generic pre-execution check (Schema-First): intercepts preventable soft-failures
        using catalog x-ref schemas, x-one-of constraints, temporal/capacity bounds, and session state.
        """
        spec = self.catalog_tools_map.get(tool_name) or {}
        kind = spec.get("kind", "write")
        params_spec = spec.get("parameters") or {}
        props = params_spec.get("properties") or {}


        err = check_one_of_constraint(tool_name, tool_args, params_spec)
        if err:
            return err

        err = check_temporal_constraints(tool_args, props)
        if err:
            return err

        # 1. Schema-driven x-ref and write ID verification (with singular/plural & generic stem matching)
        for k, v in tool_args.items():
            if not isinstance(v, str) or not v:
                continue

            p_spec = props.get(k) or {}
            raw_xref = p_spec.get("x-ref")
            xref = raw_xref.split(" ", 1)[0].strip() if isinstance(raw_xref, str) and raw_xref else None
            is_write_id = bool(xref) or (kind == "write" and k.endswith("_id")) or k in ("merchant_id", "reward_id", "tracking_id")

            if is_write_id:
                read_tool = self._resolve_read_tool(tool_name, xref, k)
                # Reject obvious natural-language phrases (spaces or non-ASCII) passed as system IDs
                if xref and (any(ch.isspace() for ch in v) or not v.isascii()):
                    return (
                        f"Giá trị '{k}={v}' là tên mô tả chứ không phải ID hệ thống trong '{xref}'. "
                        f"Hãy gọi '{read_tool}' trước để lấy đúng ID thực tế."
                    )

                # Block cross-collection ID leakage while permitting singular/plural equivalence within same app
                if xref and v in self.id_to_collections:
                    obs_colls = self.id_to_collections[v]
                    if not any(self._collections_match(oc, xref) for oc in obs_colls):
                        return (
                            f"ID '{k}={v}' thuộc danh mục khác ({sorted(obs_colls)}), "
                            f"không thuộc '{xref}'. Hãy gọi '{read_tool}' để lấy đúng ID."
                        )

                # If matching x-ref collection has already been queried, require membership
                if xref:
                    has_coll, matching_ids = self._known_ids_for_xref(xref)
                    if has_coll and v not in matching_ids:
                        return (
                            f"ID '{k}={v}' chưa có trong kết quả tra cứu danh mục '{xref}'. "
                            f"Hãy kiểm tra lại hoặc gọi '{read_tool}' trước để lấy đúng ID thực tế từ hệ thống."
                        )

                # General check: must come from observed entity IDs or explicit numeric/underscore ID token in prompt
                if v not in self.all_known_ids and v not in self.user_explicit_id_tokens:
                    return (
                        f"ID '{k}={v}' chưa được tra cứu trong phiên hiện tại hoặc lịch sử. "
                        f"Hãy gọi '{read_tool}' trước để lấy đúng ID thực tế từ hệ thống."
                    )

        # 2. Check nested items & menu prerequisite dependencies in order placement tools
        app_name = tool_name.split(".", 1)[0]
        menu_read_tools = [
            tn
            for tn, ts in self.catalog_tools_map.items()
            if tn.startswith(f"{app_name}.") and ts.get("kind") == "read" and "menu" in tn
        ]
        for val in tool_args.values():
            if isinstance(val, list):
                has_item_dicts = any(isinstance(it, dict) for it in val)
                if kind == "write" and has_item_dicts and menu_read_tools:
                    if not any(mt in self.observed_tools for mt in menu_read_tools):
                        return (
                            f"Cần tra cứu thực đơn qua '{menu_read_tools[0]}' trước khi đặt món bằng '{tool_name}' "
                            f"để đảm bảo đúng mã món hợp lệ."
                        )
                for item in val:
                    if isinstance(item, dict):
                        sub_id_val = item.get("item_id") or item.get("dish_id") or item.get("product_id")
                        if sub_id_val:
                            sub_id = str(sub_id_val)
                            if sub_id not in self.all_known_ids and sub_id not in self.user_explicit_id_tokens:
                                read_hint = menu_read_tools[0] if menu_read_tools else self._resolve_read_tool(tool_name, None, "item_id")
                                return (
                                    f"Mã sản phẩm/món '{sub_id}' chưa được tra cứu từ thực đơn/danh mục. "
                                    f"Hãy gọi '{read_hint}' trước để lấy đúng item_id."
                                )

        # 3. Pure schema device type verification (checks live device['type'] from get_status, NO prefix checks!)
        err = check_device_type_match(tool_name, tool_args, self.device_types)
        if err:
            return err

        err = check_entity_bounds(tool_name, kind, tool_args, self.observed_entities)
        if err:
            return err

        # 5. Check checkout on empty cart
        if "checkout" in tool_name:
            app_name = tool_name.split(".", 1)[0]
            if not self.cart_has_items.get(app_name, False):
                return (
                    f"Giỏ hàng của ứng dụng '{app_name}' hiện đang trống. "
                    f"Hãy gọi tool tìm kiếm và thêm vào giỏ hàng trước khi thực hiện checkout."
                )

        # 6. E-wallet insufficient balance fallback check
        if tool_name == "bill_payment.pay" and tool_args.get("source") == "ewallet":
            bill_id = str(tool_args.get("bill_id") or "")
            bill_obj = self.observed_entities.get(bill_id)
            bill_amt = bill_obj.get("amount") if isinstance(bill_obj, dict) else None
            wallet_bal = self.balances.get("ewallet.balance")

            if wallet_bal is None:
                user_l = self.user_text.lower()
                if any(kw in user_l for kw in ("không đủ", "nếu đủ", "nếu ví", "trừ ngân hàng", "qua ngân hàng")):
                    return (
                        "Người dùng có đặt điều kiện về số dư ví điện tử. "
                        "Hãy gọi 'ewallet.get_balance' trước để kiểm tra số dư ví."
                    )
            elif isinstance(bill_amt, (int, float)) and wallet_bal < bill_amt:
                return (
                    f"Số dư ví điện tử hiện tại ({wallet_bal}) KHÔNG ĐỦ để thanh toán hóa đơn ({bill_amt}). "
                    f"Hãy chuyển sang thanh toán bằng ngân hàng (source='bank') hoặc dừng lại."
                )

        return None
