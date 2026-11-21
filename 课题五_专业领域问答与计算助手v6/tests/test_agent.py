# -*- coding: utf-8 -*-
"""Agent 工具调用、轨迹、求解工具与会话。

这些测试验证：
- Agent 规则规划确实调用了检索/求解工具；
- 8 个工具都已注册，未知工具与缺参数会返回结构化错误；
- 工具调用轨迹与最终回答的决策记录可用。
"""
from __future__ import annotations

import unittest

from src.agent import Agent, ToolRegistry
from src.services import AssistantService


class TestAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 整个测试类共用一个服务与 Agent，避免重复加载向量模型。
        cls.service = AssistantService()
        cls.agent = Agent(service=cls.service)

    def test_run_answer_and_trace(self):
        """一道数值题应返回 answer，并留下检索/求解工具轨迹与自校验结果。"""
        r = self.agent.run("使用 N=8、t=1/125 s，求 EV100。")
        self.assertEqual(r["response_type"], "answer")
        self.assertGreaterEqual(len(r["agent"]["tool_calls"]), 2)
        self.assertTrue(r["agent"]["run_id"])
        self.assertIn("search_formula", [t["tool"] for t in r["agent"]["tool_calls"]])
        self.assertTrue(r["agent_trace"])
        self.assertTrue(r["verification"]["ok"])

    def test_tool_specs(self):
        """8 个工具必须全部注册。"""
        names = {t["name"] for t in self.agent.tool_specs()}
        for name in ["search_formula", "formula_detail", "calculate", "solve",
                     "list_formulas", "explain_variable", "retrieve_context", "graph_path"]:
            self.assertIn(name, names)

    def test_unknown_tool(self):
        """未知工具应返回 ok=False 且说明原因，而不是抛异常。"""
        r = self.agent.call_tool("nope")
        self.assertFalse(r["ok"])
        self.assertIn("未知工具", r["error"])

    def test_solve_tool(self):
        """solve 工具能由 EV100=12、N=8 反解出 t=0.015625 s。"""
        r = self.agent.call_tool("solve", target="t", assignments={"EV100": 12, "N": 8},
                                 units={"EV100": "EV", "N": "f-number"})
        self.assertTrue(r["ok"])
        self.assertAlmostEqual(r["data"]["value"], 0.015625, places=6)

    def test_graph_path_tool(self):
        """graph_path 工具能在 ContextGraph 上找到 ev100 -> ev_iso 的路径。"""
        r = self.agent.call_tool("graph_path", source="ev100", target="ev_iso", max_hops=3)
        self.assertIn("data", r)
        self.assertTrue(r["ok"])
        self.assertIn("path", r["data"])

    def test_tool_missing_argument(self):
        """缺少必填参数时应返回“缺少工具参数”，而不是执行工具。"""
        r = self.agent.call_tool("formula_detail")
        self.assertFalse(r["ok"])
        self.assertIn("缺少工具参数", r["error"])

    def test_refusal_trace(self):
        """范围外问题应拒答，但 Agent 仍要留下轨迹（至少一次尝试检索）。"""
        r = self.agent.run("如何用 Photoshop 给人像磨皮？")
        self.assertEqual(r["response_type"], "refusal")
        self.assertTrue(r["agent_trace"])

    def test_registry(self):
        """空注册表的 names() 应为空列表。"""
        reg = ToolRegistry()
        self.assertEqual(reg.names(), [])


if __name__ == "__main__":
    unittest.main()
