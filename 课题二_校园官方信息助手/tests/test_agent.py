# -*- coding: utf-8 -*-
import json
import tempfile
import unittest
from pathlib import Path

from tests.helpers import PAGES_DIR, SOURCES_PATH

from src.agent import Agent
from src.config import PROFILE_PATH, PROJECT_ROOT, parse_now
from src.semantica_kb import SemanticaKB
from src.services import CampusService, Profile
from src.store import NoticeStore


class TestAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.now = parse_now()
        cls.kb = SemanticaKB(root / "kbroot")
        cls.store = NoticeStore(root / "agent.db")
        cls.service = CampusService(PROJECT_ROOT, cls.kb, cls.store,
                                    Profile.load(PROFILE_PATH), cls.now)
        cls.service.build_knowledge(PAGES_DIR, SOURCES_PATH, reset=True)
        cls.trace_path = root / "agent_trace.jsonl"
        cls.agent = Agent(cls.service, cls.kb, cls.trace_path, now=cls.now)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_tool_registry_has_six_tools(self):
        self.assertEqual(
            ["check_changes", "list_relevant", "make_todo", "notice_detail",
             "search_notices", "sync_sources"],
            self.agent.registry.names(),
        )
        schemas = self.agent.registry.schemas()
        self.assertEqual(6, len(schemas))
        for schema in schemas:
            self.assertEqual("function", schema["type"])
            self.assertTrue(schema["function"]["name"])
            self.assertIn("parameters", schema["function"])

    def test_detail_query_uses_search_then_detail(self):
        result = self.agent.run("程序设计竞赛报名需要什么材料？")
        self.assertEqual(["search_notices", "notice_detail"], result["tool_calls"])
        self.assertEqual([], result["errors"])
        self.assertIn("程序设计竞赛", result["answer"])
        self.assertIn("报名表", result["answer"])
        self.assertIn("2026-11-15", result["answer"])
        self.assertTrue(result["decision_id"])

    def test_todo_query_uses_make_todo(self):
        result = self.agent.run("帮我生成一份按截止时间排序的待办清单。")
        self.assertEqual(["make_todo"], result["tool_calls"])
        self.assertEqual(7, result["results"]["make_todo"]["count"])
        self.assertIn("待办清单", result["answer"])
        self.assertIn("2026-11-05", result["answer"])

    def test_trace_is_jsonl_and_error_capture(self):
        self.agent.run("现在有哪些适合我的竞赛通知？")
        self.assertTrue(self.trace_path.exists())
        lines = [json.loads(line) for line in
                 self.trace_path.read_text(encoding="utf-8").splitlines() if line]
        self.assertGreaterEqual(len(lines), 1)
        self.assertIn("tool", lines[-1])
        self.assertIn("query", lines[-1])
        with self.assertRaises(KeyError):
            self.agent.registry.call("not_a_tool")
        with self.assertRaises(ValueError):
            self.agent.registry.get("notice_detail").run()

    def test_z_check_changes_tool_can_be_invoked_directly(self):
        result = self.agent.registry.call("check_changes")
        self.assertIn("changes", result)
        self.assertIn("alerts", result)
        self.assertIn("ignored", result)


if __name__ == "__main__":
    unittest.main()
