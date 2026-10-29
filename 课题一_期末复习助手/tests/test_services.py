# -*- coding: utf-8 -*-
"""业务服务、Semantica 集成与智能体测试（unittest）。"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import unittest
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import Agent
from src.config import ALIASES_PATH, NO_RESULT_TEXT, RAW_DIR
from src.services import ReviewService


class TestServiceAndSemantica(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warnings.filterwarnings("ignore")
        cls.tmp_root = PROJECT_ROOT / "logs" / f"test_service_{os.getpid()}"
        shutil.rmtree(cls.tmp_root, ignore_errors=True)
        cls.tmp_root.mkdir(parents=True, exist_ok=True)
        cls.service = ReviewService(
            root=cls.tmp_root, raw_dir=RAW_DIR, aliases_path=ALIASES_PATH,
            db_path=cls.tmp_root / "review_state.db",
        )
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cls.build_summary = cls.service.build_knowledge(rebuild=True)
        if not cls.build_summary.get("ok"):
            raise RuntimeError("测试夹具构建 Semantica 图失败")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def setUp(self) -> None:
        self.service.store.reset_business()

    # ---------------- Semantica 图 / 溯源 ----------------
    def test_semantica_graph_and_exports(self) -> None:
        kg = self.service.kb.kg
        self.assertGreaterEqual(len(kg["entities"]), 30)
        self.assertGreater(len(kg["relationships"]), 100)
        self.assertGreater(len(self.service.kb.chunks), 20)
        for name in ("kg.json", "kg.ttl", "kg.graphml",
                     "context_graph.json", "provenance.db", "chunks.jsonl"):
            path = self.tmp_root / "data" / "knowledge" / name
            self.assertTrue(path.exists(), name)
            self.assertGreater(path.stat().st_size, 0, name)
        stats = self.service.kb.stats()
        self.assertGreater(stats["entities"], 0)
        self.assertGreater(stats["relationships"], 0)
        self.assertTrue(stats["semantica_ready"])

    def test_provenance_not_empty(self) -> None:
        summary = self.service.kb.provenance_summary("栈")
        self.assertGreater(summary["lineage_chain_length"], 0)
        self.assertTrue(summary["sources"])
        chain = summary["lineage"]["lineage_chain"]
        self.assertTrue(any(item.get("source_quote") for item in chain))
        self.assertTrue(any(item.get("source_document") for item in chain))

    # ---------------- 重点排序 ----------------
    def test_importance_weights_and_components(self) -> None:
        data = self.service.importance()
        self.assertEqual(data["weights"], {"mention": 0.4, "centrality": 0.3, "exam": 0.3})
        items = data["items"]
        self.assertGreaterEqual(len(items), 20)
        scores = [x["score"] for x in items]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for row in items[:10]:
            c = row["components"]
            reconstructed = (c["mention_component"] + c["centrality_component"]
                             + c["exam_component"])
            self.assertAlmostEqual(row["score"], reconstructed, places=3)
        self.assertEqual(items[0]["rank"], 1)
        self.assertIn(items[0]["concept"], {"图", "时间复杂度", "栈"})

    def test_explain_importance_has_components(self) -> None:
        data = self.service.explain_importance("图")
        self.assertTrue(data["found"])
        self.assertIn("0.4", data["answer"])
        self.assertIn("Semantica", data["answer"])
        self.assertTrue(data["source"].endswith(".md"))

    # ---------------- 提纲 ----------------
    def test_outline_covers_five_lectures(self) -> None:
        outline = self.service.review_outline()
        self.assertEqual(len(outline["lectures"]), 5)
        for lecture in outline["lectures"]:
            self.assertTrue(lecture["source"].startswith("第"))
            self.assertGreater(len(lecture["concepts"]), 3)
            self.assertEqual(len(lecture["focus"]), 3)
            for concept in lecture["concepts"]:
                self.assertTrue((RAW_DIR / concept["source"]).exists())
                self.assertTrue(concept["section"])

    # ---------------- 出题 / 判分 / 错题本 ----------------
    def test_quiz_types_and_sources(self) -> None:
        data = self.service.generate_quiz(n=12, seed=42)
        questions = data["questions"]
        self.assertEqual(len(questions), 12)
        self.assertEqual({q["type"] for q in questions}, {"fill", "choice", "short"})
        ids = [q["id"] for q in questions]
        self.assertEqual(len(ids), len(set(ids)))
        for q in questions:
            self.assertTrue(q["source"], q["id"])
            self.assertTrue((RAW_DIR / q["source"]).exists(), q["source"])
            self.assertGreaterEqual(int(q["page"]), 1)
            self.assertTrue(q["section"])
            self.assertTrue(q["answer"])
            self.assertTrue(q["explanation"])
            self.assertTrue(q["quote"])
            if q["type"] == "choice":
                self.assertEqual(len(q["options"]), 4)
                self.assertTrue(any(opt.startswith(f"{q['answer']}. ") for opt in q["options"]))

    def test_fill_grading_and_alias(self) -> None:
        data = self.service.generate_quiz(n=30, seed=42)
        fill = next(q for q in data["questions"] if q["type"] == "fill")
        result = self.service.grade_answer(fill, fill["concept"])
        self.assertEqual(result["score"], 1.0)
        self.assertTrue(result["correct"])
        wrong = self.service.grade_answer(fill, "绝对错误的答案")
        self.assertEqual(wrong["score"], 0.0)
        self.assertFalse(wrong["correct"])
        aliases = self.service.entity_aliases(fill["concept"])
        if len(aliases) > 1:
            alias_result = self.service.grade_answer(fill, aliases[1])
            self.assertEqual(alias_result["score"], 1.0)

    def test_choice_grading(self) -> None:
        data = self.service.generate_quiz(n=30, seed=42)
        choice = next(q for q in data["questions"] if q["type"] == "choice")
        correct = self.service.grade_answer(choice, choice["answer"])
        self.assertEqual(correct["score"], 1.0)
        wrong_letter = "A" if choice["answer"] != "A" else "B"
        wrong = self.service.grade_answer(choice, wrong_letter)
        self.assertEqual(wrong["score"], 0.0)

    def test_wrongbook_counts_and_latest_error(self) -> None:
        data = self.service.generate_quiz(n=30, seed=42)
        fill = next(q for q in data["questions"] if q["type"] == "fill")
        concept = fill["concept"]
        r1 = self.service.submit_answer(fill, "第一次错误")
        r2 = self.service.submit_answer(fill, "第二次错误")
        self.assertFalse(r1["grade"]["correct"])
        self.assertFalse(r2["grade"]["correct"])
        rows = self.service.wrongbook()
        row = next(x for x in rows if x["concept"] == concept)
        self.assertEqual(row["wrong_count"], 2)
        self.assertEqual(row["last_user_answer"], "第二次错误")
        self.assertEqual(row["concept"], concept)
        self.assertTrue(row["source"])
        self.service.submit_answer(fill, fill["answer"])
        rows2 = self.service.wrongbook()
        row2 = next(x for x in rows2 if x["concept"] == concept)
        self.assertEqual(row2["wrong_count"], 2)
        self.assertEqual(self.service.store.summary()["attempts"], 3)

    # ---------------- 定位 / 拒答 / 先修 ----------------
    def test_locate_concept_with_source(self) -> None:
        result = self.service.locate_concept("栈在哪一讲")
        self.assertTrue(result["found"])
        self.assertFalse(result["refused"])
        self.assertTrue(result["provenance"])
        self.assertGreaterEqual(result["lineage_count"], 1)
        source = result["sources"][0]
        self.assertEqual(source["source"], "第2讲_栈与队列.md")
        self.assertEqual(source["page"], 2)
        self.assertTrue(source["quote"])
        self.assertIn("栈", result["answer"])

    def test_no_result_is_refused_without_source(self) -> None:
        result = self.service.answer_question("量子纠错码在哪里讲")
        self.assertTrue(result["refused"])
        self.assertFalse(result["found"])
        self.assertEqual(result["answer"], NO_RESULT_TEXT)
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["provenance"], {})

    def test_prerequisite_uses_relation_evidence(self) -> None:
        result = self.service.answer_question("学习深度优先搜索之前需要掌握什么")
        self.assertTrue(result["found"])
        self.assertEqual(result["mode"], "graph_prerequisite")
        self.assertIn("递归", result["answer"])
        self.assertEqual(result["sources"][0]["source"], "第4讲_图.md")
        self.assertIn("深度优先搜索", result["sources"][0]["quote"])

    def test_multiple_concepts_located(self) -> None:
        result = self.service.answer_question("二叉搜索树和平衡二叉树分别在哪一讲")
        self.assertTrue(result["found"])
        self.assertIn("二叉搜索树", result["concepts"])
        self.assertIn("平衡二叉树", result["concepts"])
        self.assertEqual(result["sources"][0]["source"], "第3讲_树与二叉树.md")

    def test_search_has_graph_expansion(self) -> None:
        hits = self.service.search("快速排序的时间复杂度", top_k=3)
        self.assertTrue(hits)
        self.assertTrue(any(hit["source"] == "第5讲_排序与查找.md" for hit in hits))
        self.assertTrue(any(hit["graph_expanded"] for hit in hits))
        self.assertTrue(any("快速排序" in hit["matched_concepts"] for hit in hits))

    # ---------------- Agent ----------------
    def test_agent_tools_trace_and_decision(self) -> None:
        trace = self.tmp_root / "logs" / "agent_trace.jsonl"
        agent = Agent(self.service, trace_path=trace, max_steps=6)
        self.assertEqual(
            set(agent.registry.names()),
            {"ingest", "search", "get_outline", "generate_quiz", "submit_answer",
             "get_wrongbook", "locate_concept", "explain_importance"},
        )
        result = agent.run("栈在哪一讲")
        self.assertTrue(result["ok"])
        self.assertTrue(result["decision_id"])
        self.assertEqual(len(result["steps"]), 1)
        self.assertTrue(result["result"]["found"])
        self.assertTrue(trace.exists())
        lines = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
        self.assertGreaterEqual(len(lines), 2)
        self.assertEqual(lines[-1]["event"], "final")
        self.assertEqual(result["max_steps"], 6)

    def test_agent_routes_quiz_and_handles_error(self) -> None:
        trace = self.tmp_root / "logs" / "agent_trace2.jsonl"
        agent = Agent(self.service, trace_path=trace)
        quiz = agent.run("给我出3道题")
        self.assertTrue(quiz["ok"])
        self.assertEqual(len(quiz["result"]["questions"]), 3)
        bad = agent.run_tool("not_a_tool")
        self.assertFalse(bad["ok"])
        self.assertIn("未知工具", bad["error"])
        self.assertTrue(bad["decision_id"])


if __name__ == "__main__":
    unittest.main()
