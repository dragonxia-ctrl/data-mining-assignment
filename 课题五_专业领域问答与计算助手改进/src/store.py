# -*- coding: utf-8 -*-
"""业务状态存储：作答、评分、批次快照、Agent 轨迹与运行清单。

这里刻意不保存知识图谱实体或关系：知识层唯一来源是 Semantica 的
`data/knowledge/` 导出。本模块仅服务于复现、审计和统计。
"""
from __future__ import annotations

import json
import platform
import sys
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .config import LOG_DIR, ROOT
from .jsonutil import jsonable


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class BusinessStore:
    """JSONL 业务日志 + 小型状态快照。"""

    def __init__(self, root: Path | None = None):
        self.root = Path(root or ROOT)
        self.log_dir = self.root / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.answers_path = self.log_dir / "answers.jsonl"
        self.batch_path = self.log_dir / "batch_results.jsonl"
        self.agent_trace_path = self.log_dir / "agent_trace.jsonl"
        self.state_path = self.log_dir / "state.json"
        self.manifest_path = self.log_dir / "run_manifest.json"
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 低层 JSONL
    # ------------------------------------------------------------------
    def append_jsonl(self, path: Path, payload: Dict[str, Any]) -> None:
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(jsonable(payload), ensure_ascii=False, default=str) + "\n")

    def read_jsonl(self, path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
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

    # ------------------------------------------------------------------
    # 业务记录
    # ------------------------------------------------------------------
    def record_answer(self, question: str, response: Dict[str, Any],
                      channel: str = "cli", session_id: str = "") -> Dict[str, Any]:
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
        self._update_state()
        return record

    def record_batch(self, records: Iterable[Dict[str, Any]], summary: Dict[str, Any],
                     source: str = "") -> None:
        payload = {
            "timestamp": _utc_now(), "source": source,
            "summary": summary, "records": list(records),
        }
        self.append_jsonl(self.batch_path, payload)
        self._update_state()

    def record_agent_step(self, record: Dict[str, Any]) -> None:
        payload = {"timestamp": _utc_now(), **record}
        self.append_jsonl(self.agent_trace_path, payload)

    def record_manifest(self, payload: Dict[str, Any]) -> None:
        data = {
            "timestamp": _utc_now(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            **payload,
        }
        self.manifest_path.write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2),
                                      encoding="utf-8")

    # ------------------------------------------------------------------
    # 状态快照
    # ------------------------------------------------------------------
    def _update_state(self) -> None:
        answer_rows = self.read_jsonl(self.answers_path)
        by_type = Counter(str(r.get("response_type")) for r in answer_rows)
        by_formula = Counter(str(r.get("formula_id")) for r in answer_rows if r.get("formula_id"))
        batch_rows = self.read_jsonl(self.batch_path)
        trace_rows = self.read_jsonl(self.agent_trace_path)
        state = {
            "updated_at": _utc_now(), "answers_total": len(answer_rows),
            "answers_by_type": dict(by_type), "answers_by_formula": dict(by_formula.most_common(20)),
            "batches_total": len(batch_rows), "agent_trace_steps": len(trace_rows),
            "latest_questions": [r.get("question") for r in answer_rows[-5:]],
            "note": "仅业务状态；知识图谱以 data/knowledge/ 下 Semantica 导出为准。",
        }
        self.state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def stats(self) -> Dict[str, Any]:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        self._update_state()
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def session_summary(self, response_rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
        rows = list(response_rows)
        return {
            "total": len(rows), "ok": sum(1 for r in rows if r.get("ok")),
            "by_type": dict(Counter(str(r.get("response_type")) for r in rows)),
        }
