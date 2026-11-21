# -*- coding: utf-8 -*-
"""轻量业务结果快照：只保存作答记录，审计轨迹由 Semantica ContextGraph 负责。

知识图谱唯一来源是 Semantica 的 `data/knowledge/` 导出；Agent 的推理/决策轨迹
通过 `ContextGraph.record_decision()` 写入图谱，本模块不再维护第二套 JSONL 轨迹。
`logs/answers.jsonl` 只是业务层的“回答摘要”，便于统计与排障。
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import ROOT
from .jsonutil import jsonable


def _utc_now() -> str:
    """当前 UTC 时间（秒级 ISO 字符串）。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class BusinessStore:
    """JSONL 作答快照；写入失败不影响回答。"""

    def __init__(self, root: Path | None = None):
        self.root = Path(root or ROOT)
        self.log_dir = self.root / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.answers_path = self.log_dir / "answers.jsonl"
        # 同一进程内可能有多个线程写日志，用锁保证每行完整。
        self._lock = threading.Lock()

    def append_jsonl(self, path: Path, payload: Dict[str, Any]) -> None:
        """追加一行 JSON（自动创建父目录、处理不可序列化对象）。"""
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(jsonable(payload), ensure_ascii=False, default=str) + "\n")

    def read_jsonl(self, path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """读取 JSONL；坏行跳过，`limit` 只取最后 N 条。"""
        if not path.exists():
            return []
        rows = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows[-limit:] if limit else rows

    def record_answer(self, question: str, response: Dict[str, Any],
                      channel: str = "cli", session_id: str = "") -> Dict[str, Any]:
        """把回答的关键字段写入 `logs/answers.jsonl`，返回写入的记录。"""
        record = {
            "timestamp": _utc_now(), "session_id": session_id, "channel": channel,
            "question": question, "response_type": response.get("response_type"),
            "ok": bool(response.get("ok")), "formula_id": response.get("formula_id"),
            "formula_ids": response.get("formula_ids"),
            "result_value": response.get("result_value"),
            "result_unit": response.get("result_unit"),
            "source_pages": response.get("source_pages", []),
            "confidence": response.get("confidence"),
            "verification_ok": (response.get("verification") or {}).get("ok"),
            "error": response.get("error"),
            "elapsed_ms": response.get("elapsed_ms"),
            "agent_run_id": (response.get("agent") or {}).get("run_id"),
        }
        self.append_jsonl(self.answers_path, record)
        return record
