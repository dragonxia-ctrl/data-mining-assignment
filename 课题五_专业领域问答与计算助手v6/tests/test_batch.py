# -*- coding: utf-8 -*-
"""批量运行：逐条隔离、可恢复、错误统计。

测试覆盖：
- 正常批量 + 第二次运行跳过已完成项（断点续跑）；
- 单条异常不影响其他条目；
- 多轮 turns 按顺序执行。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.agent import Agent
from src.batch import BatchItem, BatchRunner
from src.services import AssistantService


class _FailAgent:
    """测试用的假 Agent：问题里含 bad 就抛异常，否则返回固定答案。"""

    def run(self, question, context=None):
        if "bad" in question:
            raise RuntimeError("injected failure")
        return {"response_type": "answer", "formula_id": "ev100",
                "result_value": 1.0, "result_unit": "EV", "source_pages": [3],
                "text": "ok", "verification": {"ok": True}}


class TestBatchRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = AssistantService()

    def test_run_and_resume(self):
        """第一次跑两条都成功；第二次应跳过两条且不重复写行。"""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "batch.jsonl"
            items = [
                BatchItem("q1", "使用 N=8、t=1/125 s，求 EV100。"),
                BatchItem("q2", "f=50 mm、N=8、c=0.03 mm、s=3000 mm，求景深总深。"),
            ]
            runner = BatchRunner(lambda: Agent(service=self.service), retries=0)
            summary = runner.run(items, out)
            self.assertEqual(summary.total, 2)
            self.assertEqual(summary.success, 2)
            self.assertTrue(out.exists())
            lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(lines), 2)

            # 第二次运行应跳过已完成项
            summary2 = BatchRunner(lambda: Agent(service=self.service), retries=0).run(items, out)
            self.assertEqual(summary2.skipped, 2)
            self.assertEqual(summary2.success, 0)
            self.assertEqual(len(out.read_text(encoding="utf-8").splitlines()), 2)

    def test_error_isolation(self):
        """一条异常不应中断整批，失败条目写入 ok=False。"""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "batch.jsonl"
            items = [BatchItem("ok", "normal"), BatchItem("bad", "bad question")]
            runner = BatchRunner(lambda: _FailAgent(), retries=0)  # type: ignore[arg-type]
            # _FailAgent 不是 Agent，但 BatchRunner 只用 run()，鸭子类型
            summary = runner.run(items, out)
            self.assertEqual(summary.total, 2)
            self.assertEqual(summary.success, 1)
            self.assertEqual(summary.failed, 1)
            lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(lines), 2)
            self.assertFalse(lines[1]["ok"])

    def test_turns(self):
        """多轮条目：第一轮追问，第二轮补充参数后应得到 answer。"""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "batch.jsonl"
            items = [BatchItem("multi", "", turns=[
                "f=50 mm、光圈 f/8，求超焦距 H。", "弥散圆取 0.03 mm。"
            ])]
            runner = BatchRunner(lambda: Agent(service=self.service), retries=0)
            summary = runner.run(items, out)
            self.assertEqual(summary.success, 1)
            row = json.loads(out.read_text(encoding="utf-8").strip())
            self.assertEqual(row["response_type"], "answer")


if __name__ == "__main__":
    unittest.main()
