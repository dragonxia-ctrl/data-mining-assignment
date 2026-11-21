# -*- coding: utf-8 -*-
"""可恢复、逐条隔离的批量运行器。

设计目标
--------
- **逐条隔离**：某一条问题抛异常，不影响后续条目；
- **可重试**：单条最多重试 `retries` 次；
- **可恢复**：输出文件已存在的 id 会被跳过，重跑不会重复计算；
- **可观测**：输出 JSONL 每行含类型、公式、数值、页码、自校验、耗时等。

不启用线程池并发：本项目的瓶颈是确定性的检索/求解，单线程更易复现与排障。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from tools.common_utils import percentile
from .agent import Agent


@dataclass
class BatchItem:
    """一条待处理问题；`turns` 非空时按多轮会话顺序执行。"""
    id: str
    question: str
    turns: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchSummary:
    """批量运行汇总。"""
    total: int = 0
    success: int = 0
    failed: int = 0
    skipped: int = 0
    output: str = ""
    p50_ms: float = 0.0
    p95_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total": self.total, "success": self.success, "failed": self.failed,
            "skipped": self.skipped, "output": self.output,
            "p50_ms": self.p50_ms, "p95_ms": self.p95_ms,
        }


class BatchRunner:
    """批量执行器；通过 `agent_factory` 延迟创建 Agent，便于复用同一服务。"""

    def __init__(self, agent_factory: Callable[[], Agent],
                 retries: int = 2, resume: bool = True):
        self.agent_factory = agent_factory
        self.retries = max(0, int(retries))
        self.resume = resume
        self._agent: Optional[Agent] = None

    def _get_agent(self) -> Agent:
        """惰性创建并复用同一个 Agent（共享知识库与决策图）。"""
        if self._agent is None:
            self._agent = self.agent_factory()
        return self._agent

    def run(self, items: Sequence[BatchItem], output_path: Path) -> BatchSummary:
        """执行全部未完成条目，返回汇总。"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 1) 读取已有输出，收集已完成 id（断点续跑）。
        completed: set[str] = set()
        if self.resume and output_path.exists():
            for line in output_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    row = json.loads(line)
                    if row.get("id"):
                        completed.add(str(row["id"]))
                except json.JSONDecodeError:
                    continue

        pending = [it for it in items if it.id not in completed]
        summary = BatchSummary(total=len(items), skipped=len(items) - len(pending),
                               output=str(output_path))
        if not pending:
            return summary

        # 2) 逐条执行，写一行 flush 一行：进程中断也不会丢已完成结果。
        latencies: List[float] = []
        with output_path.open("a", encoding="utf-8") as fh:
            for item in pending:
                record = self._run_one(self._get_agent(), item)
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                fh.flush()
                self._tally(record, summary, latencies)

        summary.p50_ms = percentile(latencies, 50)
        summary.p95_ms = percentile(latencies, 95)
        return summary

    def _run_one(self, agent: Agent, item: BatchItem) -> Dict[str, Any]:
        """执行单条（含多轮）并做重试；任何异常都转成结构化 error。"""
        started = time.perf_counter()
        attempts = 0
        last_error = ""
        response: Dict[str, Any] = {}
        while attempts <= self.retries:
            attempts += 1
            try:
                response = self._run_turns(agent, item)
                if response.get("response_type") != "error":
                    break
                last_error = str(response.get("error") or "")
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                response = {"ok": False, "response_type": "error", "formula_id": None,
                            "result_value": None, "result_unit": None, "source_pages": [],
                            "missing": [], "error": last_error}
            if attempts <= self.retries:
                # 退避重试：0.2s、0.4s……最多 2s。
                time.sleep(min(2.0, 0.2 * attempts))

        elapsed = round((time.perf_counter() - started) * 1000, 3)
        return {
            "id": item.id, "question": item.question, "turns": item.turns,
            "ok": response.get("response_type") != "error",
            "response_type": response.get("response_type"),
            "formula_id": response.get("formula_id"),
            "formula_ids": response.get("formula_ids"),
            "result_value": response.get("result_value"),
            "result_unit": response.get("result_unit"),
            "source_pages": response.get("source_pages", []),
            "verification": response.get("verification"),
            "text": response.get("text", ""),
            "error": response.get("error") or last_error or None,
            "attempts": attempts, "elapsed_ms": elapsed,
            "metadata": item.metadata,
        }

    @staticmethod
    def _run_turns(agent: Agent, item: BatchItem) -> Dict[str, Any]:
        """按 turns 顺序执行多轮；上一轮追问的 pending_context 传给下一轮。"""
        turns = item.turns or [item.question]
        context = None
        response: Dict[str, Any] = {}
        for turn in turns:
            response = agent.run(turn, context=context)
            context = response.get("pending_context") if response.get("response_type") == "needs_clarification" else None
        return response

    @staticmethod
    def _tally(record: Dict[str, Any], summary: BatchSummary, latencies: List[float]) -> None:
        """累计成功/失败与耗时。"""
        latencies.append(float(record.get("elapsed_ms") or 0.0))
        if record.get("ok"):
            summary.success += 1
        else:
            summary.failed += 1
