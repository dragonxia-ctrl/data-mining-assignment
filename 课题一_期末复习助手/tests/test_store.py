# -*- coding: utf-8 -*-
"""SQLite 业务状态测试：仅作答与错题，不替代知识图谱。"""
from __future__ import annotations

import os
import shutil
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.store import ReviewStore


class TestReviewStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = PROJECT_ROOT / "logs" / f"test_store_{os.getpid()}"
        shutil.rmtree(cls.tmp, ignore_errors=True)
        cls.tmp.mkdir(parents=True, exist_ok=True)
        cls.db_path = cls.tmp / "store.db"

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self) -> None:
        if self.db_path.exists():
            try:
                self.db_path.unlink()
            except OSError:
                pass
        self.store = ReviewStore(self.db_path)

    @staticmethod
    def _question() -> dict:
        return {
            "id": "Q001", "type": "fill", "concept": "栈",
            "answer": "栈", "source": "第2讲_栈与队列.md",
        }

    def test_record_wrong_attempt_and_wrongbook(self) -> None:
        q = self._question()
        self.store.record_attempt(q, "错误1", {"score": 0.0, "correct": False})
        self.store.record_attempt(q, "错误2", {"score": 0.0, "correct": False})
        rows = self.store.wrongbook()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["concept"], "栈")
        self.assertEqual(rows[0]["wrong_count"], 2)
        self.assertEqual(rows[0]["last_user_answer"], "错误2")
        self.assertEqual(rows[0]["last_correct_answer"], "栈")
        self.assertEqual(rows[0]["last_source"], "第2讲_栈与队列.md")

    def test_correct_attempt_does_not_increment(self) -> None:
        q = self._question()
        self.store.record_attempt(q, "栈", {"score": 1.0, "correct": True})
        summary = self.store.summary()
        self.assertEqual(summary["attempts"], 1)
        self.assertEqual(summary["wrong_attempts"], 0)
        self.assertEqual(summary["wrong_concepts"], 0)
        self.assertEqual(self.store.wrongbook(), [])

    def test_reset_business_keeps_empty_business_state(self) -> None:
        q = self._question()
        self.store.record_attempt(q, "错误", {"score": 0.0, "correct": False})
        self.assertEqual(self.store.summary()["attempts"], 1)
        self.store.reset_business()
        self.assertEqual(self.store.summary(), {
            "attempts": 0, "wrong_concepts": 0, "wrong_attempts": 0,
        })
        self.assertTrue(self.db_path.exists())


if __name__ == "__main__":
    unittest.main()
