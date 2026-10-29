# -*- coding: utf-8 -*-
"""Agent / ToolRegistry 测试：路由、异常捕获、trace、决策记录。"""
from __future__ import annotations

import json
import unittest

from support import get_agent


class TestAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = get_agent()

    def test_tool_registry_has_required_tools(self):
        names = {t["name"] for t in self.agent.registry.specs()}
        self.assertEqual(names, {
            "ingest_chat", "list_items", "search_items",
            "item_detail", "draft_message", "stats",
        })

    def test_search_tool_and_decision(self):
        out = self.agent.run("search_items", query="有没有人出自行车")
        self.assertTrue(out["ok"])
        self.assertTrue(out["result"])
        self.assertTrue(all("自行车" in it["title"] for it in out["result"]))
        self.assertTrue(out["decision_id"])
        self.assertIn("trace", out)

    def test_list_and_stats_tools(self):
        listed = self.agent.run("list_items", category="招聘")
        self.assertTrue(listed["ok"])
        self.assertTrue(all(it["category"] == "招聘" for it in listed["result"]))
        stats = self.agent.run("stats")
        self.assertTrue(stats["ok"])
        self.assertEqual(stats["result"]["items_total"], 35)

    def test_draft_and_detail_tools(self):
        search = self.agent.run("search_items", query="自行车")
        item_id = search["result"][0]["item_id"]
        draft = self.agent.run("draft_message", key=item_id, kind="inquiry")
        self.assertTrue(draft["ok"])
        self.assertIn("还在吗", draft["result"]["text"])
        detail = self.agent.run("item_detail", key=item_id)
        self.assertTrue(detail["ok"])
        self.assertEqual(detail["result"]["item_id"], item_id)
        self.assertTrue(detail["result"]["provenance_chain"])

    def test_tool_result_structure(self):
        out = self.agent.run("stats")
        for key in ("ok", "data", "result", "error", "source"):
            self.assertIn(key, out)
        self.assertTrue(out["ok"])
        self.assertIsNone(out["error"])
        self.assertIn("Semantica", out["source"])

    def test_run_plan_caps_at_six_steps(self):
        steps = [("stats", {})] * 7
        out = self.agent.run_plan(steps)
        self.assertFalse(out["ok"])
        self.assertIn("上限", out["error"])
        ok_plan = self.agent.run_plan([("stats", {}), ("search_items", {"query": "自行车"})])
        self.assertTrue(ok_plan["ok"])
        self.assertEqual(len(ok_plan["steps"]), 2)

    def test_exception_is_captured(self):
        out = self.agent.run("not_a_tool", x=1)
        self.assertFalse(out["ok"])
        self.assertIn("未知工具", out["error"])
        self.assertIn("traceback", out["trace"])

    def test_trace_file_is_written(self):
        self.agent.run("stats")
        self.assertTrue(self.agent.trace_path.exists())
        lines = [json.loads(x) for x in self.agent.trace_path.read_text(encoding="utf-8").splitlines() if x]
        self.assertTrue(lines)
        self.assertIn("tool", lines[-1])
        self.assertIn("ok", lines[-1])

    def test_natural_language_routing(self):
        out = self.agent.handle("帮我统计一下现在有多少条信息")
        self.assertEqual(out["tool"], "stats")
        search = self.agent.handle("有没有人出自行车？")
        self.assertEqual(search["tool"], "search_items")
        self.assertTrue(search["result"])
        draft = self.agent.handle("帮我问一下这个还在吗")
        self.assertEqual(draft["tool"], "draft_message")
        self.assertIn("还在吗", draft["result"]["text"])

    def test_failed_tool_has_low_confidence_decision(self):
        out = self.agent.run("draft_message", key="不存在的条目XYZ")
        self.assertFalse(out["ok"])
        self.assertIn("未找到条目", out["error"])


if __name__ == "__main__":
    unittest.main()
