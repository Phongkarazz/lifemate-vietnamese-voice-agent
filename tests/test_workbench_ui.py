"""Regression tests for the LifeMate Workbench UI and backend."""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

from demo.scenarios import (
    SCENARIO_CATALOG,
    analyze_vietnamese_utterance,
    get_architecture_layers_vi,
    get_benchmark_comparison_rows,
    run_audit_suite_vi,
    run_safety_audit_matrix,
    run_sandbox_scenario,
    run_workbench_turn,
)

ROOT = Path(__file__).resolve().parents[1]


class TestWorkbenchUI(unittest.TestCase):
    def test_app_py_compiles_cleanly(self) -> None:
        src = (ROOT / "app.py").read_text(encoding="utf-8")
        ast.parse(src, filename="app.py")
        compile(src, "app.py", "exec")

    def test_sandbox_scenarios_guardrail_on_vs_off(self) -> None:
        res_off = run_sandbox_scenario("fintech_bill_fallback", guardrail_enabled=False, wallet_balance=120000)
        res_on = run_sandbox_scenario("fintech_bill_fallback", guardrail_enabled=True, wallet_balance=120000)
        self.assertGreater(res_off["soft_noops"], 0)
        self.assertEqual(res_on["soft_noops"], 0)
        self.assertEqual(res_on["final_state"]["bills"][0]["status"], "paid_via_bank")

        food_off = run_sandbox_scenario("food_menu_dependency", guardrail_enabled=False)
        food_on = run_sandbox_scenario("food_menu_dependency", guardrail_enabled=True)
        self.assertGreater(food_off["soft_noops"], 0)
        self.assertEqual(food_on["soft_noops"], 0)
        self.assertEqual([c["name"] for c in food_on["executed_calls"]], ["food_delivery.list_restaurants", "food_delivery.get_menu", "food_delivery.place_order"])

    def test_all_scenarios_and_safety_matrix_pass(self) -> None:
        for sid in SCENARIO_CATALOG:
            r = run_sandbox_scenario(sid, guardrail_enabled=True)
            self.assertEqual(r["soft_noops"], 0, f"{sid} had soft_noops under guardrail!")

        matrix = run_safety_audit_matrix()
        self.assertEqual(len(matrix), 7)
        self.assertTrue(all(row["Safe"] for row in matrix))

        evo_rows = get_benchmark_comparison_rows()
        self.assertGreaterEqual(len(evo_rows), 6)
        self.assertIn("Kiến trúc Schema-First", evo_rows[0])

    def test_analyze_vietnamese_utterance(self) -> None:
        out = analyze_vietnamese_utterance("Chuyển hai triệu năm trăm nghìn sang ví lúc 8 rưỡi tối mai", top_k=4)
        self.assertEqual(out["parsed_number"], 2500000)
        self.assertEqual(out["monetary_amount"], 2500000)
        self.assertIsNotNone(out["resolved_iso"])
        self.assertFalse(out["is_cancellation"])
        self.assertGreater(out["char_savings_pct"], 0.0)

        food_out = analyze_vietnamese_utterance("Đặt cho mình 1 tô phở tái nạm ở quán Phở Thìn Sài Gòn nhé.", top_k=4)
        self.assertIsNone(food_out["monetary_amount"])
        self.assertEqual(food_out["recommended_apps"][0], "food_delivery")

    def test_workbench_turn_and_audit_suite_vi(self) -> None:
        # 1. Preset turn with execution guard ON vs OFF
        on_res = run_workbench_turn(
            SCENARIO_CATALOG["fintech_bill_fallback"]["utterance"],
            guardrail_enabled=True,
            wallet_balance=120_000,
        )
        off_res = run_workbench_turn(
            SCENARIO_CATALOG["fintech_bill_fallback"]["utterance"],
            guardrail_enabled=False,
            wallet_balance=120_000,
        )
        self.assertEqual(on_res["mode"], "preset")
        self.assertEqual(on_res["receipt_card"]["kind"], "warn")
        self.assertEqual(off_res["receipt_card"]["kind"], "err")
        self.assertGreater(len(on_res["steps"]), 0)

        # 2. Custom Vietnamese utterance flows end-to-end (anchored deterministic check)
        custom_res = run_workbench_turn(
            "Chuyển hai triệu năm trăm nghìn cho chị Lan lúc 8 giờ rưỡi tối mai nhé",
            guardrail_enabled=True,
            current_time_iso="2026-11-17T09:00:00+07:00",
        )
        self.assertEqual(custom_res["mode"], "custom")
        self.assertIn(custom_res["nlp"]["recommended_apps"][0], ("ewallet", "banking"))
        self.assertEqual(custom_res["nlp"]["monetary_amount"], 2500000)
        self.assertEqual(custom_res["nlp"]["resolved_iso"], "2026-11-18T20:30:00+07:00")
        self.assertGreaterEqual(len(custom_res["steps"]), 1)

        # 2b. Spoken half-hour without 'giờ' ('sáu rưỡi ngày mai') + user phở order
        pho_res = run_workbench_turn(
            "Đặt cho mình 1 tô phở tái nạm ở quán Phở Thìn Sài Gòn nhé, giá 20000, sáu rưỡi ngày mai",
            guardrail_enabled=True,
            current_time_iso="2026-11-22T14:28:00+07:00",
        )
        self.assertEqual(pho_res["nlp"]["recommended_apps"][0], "food_delivery")
        self.assertEqual(pho_res["nlp"]["monetary_amount"], 20000)
        self.assertEqual(pho_res["nlp"]["resolved_iso"], "2026-11-23T06:30:00+07:00")

        pho_short = run_workbench_turn(
            "Đặt 1 tô phở tái nạm giá 65000 lúc sáu rưỡi ngày mai",
            guardrail_enabled=True,
            current_time_iso="2026-12-01T16:00:00+07:00",
        )
        self.assertEqual(pho_short["nlp"]["recommended_apps"][0], "food_delivery")
        self.assertEqual(pho_short["nlp"]["monetary_amount"], 65000)
        self.assertEqual(pho_short["nlp"]["resolved_iso"], "2026-12-02T06:30:00+07:00")

        # 2c. Default live Vietnam wall-clock resolves 'ngày mai' relative to real today (UTC+7)
        from datetime import datetime, timedelta, timezone

        expected_tomorrow = (datetime.now(timezone(timedelta(hours=7))).date() + timedelta(days=1)).strftime("%Y-%m-%d")
        live_res = run_workbench_turn("Đặt lịch họp sáu rưỡi ngày mai", guardrail_enabled=True)
        self.assertEqual(live_res["nlp"]["resolved_iso"], f"{expected_tomorrow}T06:30:00+07:00")

        # 3. Clean Vietnamese audit suite passes 7/7 with zero English dev jargon
        audit = run_audit_suite_vi()
        self.assertEqual(audit["passed"], 7)
        self.assertEqual(audit["total"], 7)
        joined = " ".join(r["title"] + " " + r["risk"] + " " + r["handling"] for r in audit["rows"])
        for jargon in ("SOFT_NOOP", "done=False", "Premature Regex Cancel", "Aborts (0 calls)", "May confuse hotel_id"):
            self.assertNotIn(jargon, joined)

        self.assertEqual(len(get_architecture_layers_vi()), 5)

        # 4. Zero promotional version copy in UI or outputs
        ui_sources = [(ROOT / "app.py").read_text(encoding="utf-8")]
        if (ROOT / "ui").is_dir():
            for p in sorted((ROOT / "ui").glob("*.py")):
                ui_sources.append(p.read_text(encoding="utf-8"))
            for p in sorted((ROOT / "ui" / "assets").glob("*.css")):
                ui_sources.append(p.read_text(encoding="utf-8"))
        combined_ui_src = "\n".join(ui_sources)
        app_src_l = combined_ui_src.lower()
        sample_outputs = " ".join(
            [
                on_res["assistant_reply"],
                custom_res["assistant_reply"],
                custom_res["receipt_card"]["badge"],
                joined,
            ]
        ).lower()
        for banned in ("lá chắn v9", "bảo vệ v9", "phân tích trực tiếp v9", ">v9.0<", "(không tham số)", "lm-delta", "lm-rail-status"):
            self.assertNotIn(banned, app_src_l)
            self.assertNotIn(banned, sample_outputs)

        for step in pho_res["steps"]:
            self.assertNotIn("UNVERIFIED_INPUT", str(step.get("args", {})))

        # 5. Schema-clean custom state & execution rail intervention leads
        self.assertIn("execution_guard_enabled", custom_res["final_state"])
        self.assertNotIn("guardrail_v9", custom_res["final_state"])
        for step in on_res["steps"] + off_res["steps"]:
            if step["status_kind"] in ("warn", "err"):
                self.assertTrue(step.get("lead_vi"), f"Expected non-empty lead_vi for {step}")
            else:
                self.assertEqual(step.get("lead_vi"), "")

        # 6. UX/UI accessibility, reduced-motion, Plotly fixedrange, and responsive table CSS
        for required_token in ("prefers-reduced-motion", "focus-visible", "fixedrange=True", "overflow-x: auto"):
            self.assertIn(required_token, combined_ui_src)

    def test_modular_ui_accessibility_and_zero_raw_hex_in_components(self) -> None:
        import re

        from ui.components import (
            build_loss_convergence_chart,
            build_public_progression_chart,
            render_audit_table,
        )
        from ui.styles import DESIGN_SYSTEM_CSS
        from ui.views import handle_composer_submit

        # Entrypoint stays lean
        app_lines = (ROOT / "app.py").read_text(encoding="utf-8").splitlines()
        self.assertLessEqual(len(app_lines), 90)

        # CSS tokens & WCAG / mobile ergonomic rules
        for required in (
            "--bg-subtle: #F8FAFC",
            "cursor: pointer",
            "scroll-padding-top",
            "min-height: 44px",
            "prefers-reduced-motion",
            ":focus-visible",
            "overflow-x: auto",
            ".lm-col-highlight",
        ):
            self.assertIn(required, DESIGN_SYSTEM_CSS)
        self.assertNotIn(".v9col", DESIGN_SYSTEM_CSS)

        # Zero inline raw hex colors inside HTML style="..." attributes in ui/components.py & ui/views.py
        for mod_path in (ROOT / "ui" / "components.py", ROOT / "ui" / "views.py"):
            mod_text = mod_path.read_text(encoding="utf-8")
            self.assertIsNone(
                re.search(r'style="[^"]*#[0-9a-fA-F]{3,6}', mod_text),
                f"Found inline raw hex style in {mod_path.name}",
            )

        # SVG checkmark instead of Unicode bullet in audit table
        audit_html = render_audit_table(
            [{"title": "Test", "code_ref": "Guard", "risk": "R", "handling": "H", "safe": True}]
        )
        self.assertIn("<svg", audit_html)
        self.assertNotIn("●", audit_html)

        # Empty composer submit sets notice and preserves active conversation
        fake_state = {
            "workbench_active_text": "Giữ nguyên câu hiện tại",
            "workbench_hint": "fintech_bill_fallback",
            "composer_input": "   ",
            "composer_empty_notice": False,
        }
        handle_composer_submit(fake_state)
        self.assertTrue(fake_state["composer_empty_notice"])
        self.assertEqual(fake_state["workbench_active_text"], "Giữ nguyên câu hiện tại")
        self.assertEqual(fake_state["workbench_hint"], "fintech_bill_fallback")

        # Non-empty composer submit clears notice, updates active text, and resets input
        fake_state["composer_input"] = "Đặt 1 tô phở 65.000đ"
        handle_composer_submit(fake_state)
        self.assertFalse(fake_state["composer_empty_notice"])
        self.assertEqual(fake_state["workbench_active_text"], "Đặt 1 tô phở 65.000đ")
        self.assertIsNone(fake_state["workbench_hint"])
        self.assertEqual(fake_state["composer_input"], "")

        # Non-color-only chart encoding + locked zoom
        loss_fig = build_loss_convergence_chart()
        self.assertEqual(loss_fig.data[0].line.dash, "dash")
        self.assertEqual(loss_fig.data[0].marker.symbol, "circle-open")
        self.assertEqual(loss_fig.data[1].marker.symbol, "circle")
        self.assertTrue(loss_fig.layout.xaxis.fixedrange)
        self.assertTrue(loss_fig.layout.yaxis.fixedrange)

        prog_fig = build_public_progression_chart()
        self.assertTrue(prog_fig.layout.xaxis.fixedrange)

        # Zero deprecated use_container_width in app.py or ui/views.py
        for p in (ROOT / "app.py", ROOT / "ui" / "views.py"):
            src = p.read_text(encoding="utf-8")
            self.assertNotIn("use_container_width", src)

    def test_docs_links_resolve_and_have_zero_vibe_terms(self) -> None:
        import re

        link_re = re.compile(r"\[[^\]]+\]\(([^)#]+)\)")
        all_docs = [ROOT / "README.md", ROOT / "training" / "README.md"] + sorted((ROOT / "docs").rglob("*.md"))
        for doc in all_docs:
            text = doc.read_text(encoding="utf-8")
            for banned in ("benchmark_v9_suite", "V8_RESEARCH_ROADMAP", "Control Tower", "vibe-coding", "chaos_matrix"):
                self.assertNotIn(banned, text, f"Found '{banned}' in {doc.relative_to(ROOT)}")
            for target in link_re.findall(text):
                target = target.strip()
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                resolved = (doc.parent / target).resolve()
                self.assertTrue(resolved.exists(), f"Broken link '{target}' in {doc.relative_to(ROOT)}")

    def test_configs_recommended_cli_commands_point_to_existing_scripts(self) -> None:
        import json

        for cfg_path in sorted((ROOT / "configs").glob("*.json")):
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            cmd = data.get("recommended_cli_command")
            if not cmd:
                continue
            parts = cmd.split()
            py_script = next((tok for tok in parts if tok.endswith(".py")), None)
            self.assertIsNotNone(py_script, f"No .py script in {cfg_path.name}")
            self.assertTrue((ROOT / str(py_script)).is_file(), f"Missing script '{py_script}' in {cfg_path.name}")

    def test_zero_vibe_coding_or_legacy_version_terms_in_backend_and_benchmark(self) -> None:
        from scripts.benchmarks.benchmark_schema_guardrails import (
            format_markdown_table,
            run_schema_benchmark_summary,
        )

        self.assertIn("food_menu_dependency", SCENARIO_CATALOG)
        self.assertNotIn("v8_food_menu_dependency", SCENARIO_CATALOG)

        matrix = run_safety_audit_matrix()
        self.assertEqual(len(matrix), 7)
        self.assertTrue(all("Schema-First" in row and "V9 Guardrail" not in row for row in matrix))

        audit = run_audit_suite_vi()
        self.assertTrue(all("handling" in row and "v9_handling" not in row for row in audit["rows"]))

        rows = get_benchmark_comparison_rows()
        self.assertIn("Kiến trúc Schema-First", rows[0])

        md = format_markdown_table(run_schema_benchmark_summary())
        self.assertNotIn("V9", md)
        self.assertIn("Schema-First", md)

        scenarios_src = (ROOT / "demo" / "scenarios.py").read_text(encoding="utf-8")
        for banned in ("Control Tower", "chaos_matrix", "V8 Guardrail", "V9 Guardrail", "v9_handling"):
            self.assertNotIn(banned, scenarios_src)


if __name__ == "__main__":
    unittest.main()
