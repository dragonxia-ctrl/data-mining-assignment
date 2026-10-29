# -*- coding: utf-8 -*-
"""Tool / ToolRegistry / DecisionAgent 协议、轨迹与 Semantica 决策审计测试。"""
from __future__ import annotations

import unittest

from support import SANDBOX, make_service
from src.agent import DecisionAgent


class TestToolRegistryAndAgent(unittest.TestCase):
    def setUp(self):
        self.service = make_service(self._testMethodName)
        self.trace_path = SANDBOX / f"trace_{self._testMethodName}.jsonl"
        if self.trace_path.exists():
            self.trace_path.unlink()
        self.agent = DecisionAgent(self.service, kb=self.service.kb, trace_path=self.trace_path)

    def test_registry_contains_eight_required_tools(self):
        self.assertEqual(set(self.agent.registry.names()), {
            "recommend", "explain_dish", "rate_dish", "rate_venue",
            "update_preferences", "search_menu", "make_order_slip", "show_history",
        })
        self.assertEqual(len(self.agent.registry), 8)

    def test_tool_schemas_declare_required_parameters(self):
        schemas = {row["name"]: row for row in self.agent.tool_schemas()}
        self.assertIn("dish_id", schemas["explain_dish"]["parameters"])
        self.assertTrue(schemas["explain_dish"]["parameters"]["dish_id"]["required"])
        self.assertTrue(schemas["rate_dish"]["parameters"]["stars"]["required"])
        self.assertTrue(schemas["update_preferences"]["parameters"]["changes"]["required"])
        self.assertFalse(schemas["recommend"]["parameters"]["query"]["required"])

    def test_recommend_protocol_trace_and_semantica_decision(self):
        before = 0
        log_path = self.service.kb.decision_log_path
        if log_path.exists():
            before = len(log_path.read_text(encoding="utf-8").splitlines())
        result = self.agent.call_tool("recommend", query="想吃清淡的", count=2)
        self.assertEqual(set(result), {"ok", "data", "error", "source"})
        self.assertTrue(result["ok"])
        self.assertGreaterEqual(len(result["data"]["recommendations"]), 2)
        rows = self.agent.trace_records(limit=10)
        self.assertTrue(rows)
        self.assertEqual(rows[-1]["tool"], "recommend")
        self.assertTrue(rows[-1]["decision_id"])
        after = len(log_path.read_text(encoding="utf-8").splitlines())
        self.assertEqual(after, before + 1)
        self.assertIn("Semantica", result["source"])

    def test_unknown_tool_is_captured(self):
        result = self.agent.call_tool("no_such_tool", foo=1)
        self.assertFalse(result["ok"])
        self.assertIn("未知工具", result["error"])
        rows = self.agent.trace_records(limit=5)
        self.assertEqual(rows[-1]["tool"], "no_such_tool")
        self.assertFalse(rows[-1]["ok"])

    def test_missing_required_parameter_is_captured(self):
        result = self.agent.call_tool("explain_dish")
        self.assertFalse(result["ok"])
        self.assertIn("缺少必填参数", result["error"])

    def test_unexpected_parameter_is_captured(self):
        result = self.agent.call_tool("search_menu", query="鸡", nonexistent=1)
        self.assertFalse(result["ok"])
        self.assertIn("不接受参数", result["error"])

    def test_run_plan_rejects_more_than_six_steps(self):
        plan = [{"tool": "search_menu", "params": {"query": "鸡"}}] * 7
        result = self.agent.run_plan(plan)
        self.assertFalse(result["ok"])
        self.assertIn("最多 6 步", result["error"])
        with self.assertRaises(ValueError):
            DecisionAgent(self.service, kb=self.service.kb, trace_path=self.trace_path, max_steps=7)

    def test_run_plan_stops_on_first_failure(self):
        plan = [
            {"tool": "explain_dish", "params": {"dish_id": "D999"}},
            {"tool": "search_menu", "params": {"query": "鸡"}},
        ]
        result = self.agent.run_plan(plan)
        self.assertFalse(result["ok"])
        steps = result["data"]["steps"]
        self.assertEqual(len(steps), 1)
        self.assertFalse(steps[0]["ok"])

    def test_run_plan_success_and_trace(self):
        plan = [
            {"tool": "search_menu", "params": {"query": "鸡", "limit": 3}},
            {"tool": "show_history", "params": {"limit": 5}},
        ]
        result = self.agent.run_plan(plan)
        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["executed_steps"], 2)
        self.assertEqual(len(self.agent.trace_records(limit=10)), 2)

    def test_preference_tool_keeps_safety_lists(self):
        result = self.agent.call_tool(
            "update_preferences",
            changes={"budget": 18, "allergens": ["芝麻"]},
        )
        self.assertTrue(result["ok"])
        prefs = result["data"]
        self.assertIn("花生", prefs["allergens"])
        self.assertIn("芝麻", prefs["allergens"])
        self.assertEqual(prefs["budget"], 18.0)
        self.assertIn("香菜", prefs["avoid_ingredients"])


if __name__ == "__main__":
    unittest.main()
