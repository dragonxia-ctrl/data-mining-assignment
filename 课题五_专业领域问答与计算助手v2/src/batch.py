# -*- coding: utf-8 -*-
"""可恢复、可并发、逐条隔离的批量运行器。"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .agent import Agent


@dataclass
class BatchItem:
    id: str
    question: str
    turns: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchSummary:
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
    def __init__(self, agent_factory: Callable[[], Agent], max_workers: int = 1,
                 retries: int = 2, resume: bool = True):
        self.agent_factory = agent_factory
        self.max_workers = max(1, int(max_workers))
        self.retries = max(0, int(retries))
        self.resume = resume
        self._agent: Optional[Agent] = None

    def _get_agent(self) -> Agent:
        if self._agent is None:
            self._agent = self.agent_factory()
        return self._agent

    def run(self, items: Sequence[BatchItem], output_path: Path) -> BatchSummary:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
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

        latencies: List[float] = []
        with output_path.open("a", encoding="utf-8") as fh:
            if self.max_workers == 1:
                for item in pending:
                    record = self._run_one(self._get_agent(), item)
                    fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                    fh.flush()
                    self._tally(record, summary, latencies)
            else:
                with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                    futures = {}
                    for item in pending:
                        agent = self.agent_factory()
                        futures[pool.submit(self._run_one, agent, item)] = item
                    for future in as_completed(futures):
                        try:
                            record = future.result()
                        except Exception as exc:
                            item = futures[future]
                            record = {
                                "id": item.id, "question": item.question, "ok": False,
                                "error": f"{type(exc).__name__}: {exc}",
                                "response_type": "error", "attempts": 0, "elapsed_ms": 0,
                            }
                        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                        fh.flush()
                        self._tally(record, summary, latencies)
        summary.p50_ms = _pct(latencies, 50)
        summary.p95_ms = _pct(latencies, 95)
        return summary

    def _run_one(self, agent: Agent, item: BatchItem) -> Dict[str, Any]:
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
        turns = item.turns or [item.question]
        context = None
        response: Dict[str, Any] = {}
        for turn in turns:
            response = agent.run(turn, context=context)
            context = response.get("pending_context") if response.get("response_type") == "needs_clarification" else None
        return response

    @staticmethod
    def _tally(record: Dict[str, Any], summary: BatchSummary, latencies: List[float]) -> None:
        latencies.append(float(record.get("elapsed_ms") or 0.0))
        if record.get("ok"):
            summary.success += 1
        else:
            summary.failed += 1


def _pct(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p / 100.0
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return round(ordered[lo], 3)
    return round(ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo), 3)
