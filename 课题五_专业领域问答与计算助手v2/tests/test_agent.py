# -*- coding: utf-8 -*-
"""Agent 工具调用、轨迹、求解工具与会话。"""
from __future__ import annotations

import unittest

from src.agent import Agent, ToolRegistry
from src.services import AssistantService


class TestAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = AssistantService()
        cls.agent = Agent(service=cls.service)

    def test_run_answer_and_trace(self):
        r = self.agent.run("使用 N=8、t=1/125 s，求 EV100。")
        self.assertEqual(r["response_type"], "answer")
        self.assertGreaterEqual(len(r["agent"]["tool_calls"]), 2)
        self.assertTrue(r["agent"]["run_id"])
        self.assertIn("search_formula", [t["tool"] for t in r["agent"]["tool_calls"]])
        self.assertTrue(r["agent_trace"])
        self.assertTrue(r["verification"]["ok"])

    def test_tool_specs(self):
        names = {t["name"] for t in self.agent.tool_specs()}
        for name in ["search_formula", "formula_detail", "calculate", "solve",
                     "explain_variable", "compare_formulas", "retrieve_context",
                     "graph_path", "verify_answer", "stats"]:
            self.assertIn(name, names)

    def test_unknown_tool(self):
        r = self.agent.call_tool("nope")
        self.assertFalse(r["ok"])
        self.assertIn("未知工具", r["error"])

    def test_solve_tool(self):
        r = self.agent.call_tool("solve", target="t", assignments={"EV100": 12, "N": 8},
                                 units={"EV100": "EV", "N": "f-number"})
        self.assertTrue(r["ok"])
        self.assertAlmostEqual(r["data"]["value"], 0.015625, places=6)

    def test_graph_path_tool(self):
        r = self.agent.call_tool("graph_path", source="ev100", target="ev_iso", max_hops=3)
        self.assertIn("data", r)
        self.assertTrue(r["ok"])
        self.assertIn("path", r["data"])

    def test_tool_missing_argument(self):
        r = self.agent.call_tool("formula_detail")
        self.assertFalse(r["ok"])
        self.assertIn("缺少工具参数", r["error"])

    def test_refusal_trace(self):
        r = self.agent.run("如何用 Photoshop 给人像磨皮？")
        self.assertEqual(r["response_type"], "refusal")
        self.assertTrue(r["agent_trace"])

    def test_registry(self):
        reg = ToolRegistry()
        self.assertEqual(reg.names(), [])


if __name__ == "__main__":
    unittest.main()
