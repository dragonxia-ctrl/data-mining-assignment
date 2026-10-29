# -*- coding: utf-8 -*-
"""SQLite 业务状态层：消息、状态事件、待确认队列。

注意：这里只保存「业务状态」，不是知识图谱。知识图谱由 Semantica 的
GraphBuilder / ContextGraph / ProvenanceManager 负责。数据库里只写入
脱敏后的文本与昵称别名，不保存原始昵称、手机号、微信号、QQ。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .extract import alias_name, hash_sender


SCHEMA = """
CREATE TABLE IF NOT EXISTS sender_map (
    sender_hash TEXT PRIMARY KEY,
    alias TEXT UNIQUE NOT NULL,
    first_seen TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT UNIQUE NOT NULL,
    timestamp TEXT NOT NULL,
    sender_hash TEXT NOT NULL,
    sender_alias TEXT NOT NULL,
    text TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    source_file TEXT NOT NULL,
    line_no INTEGER DEFAULT 0,
    seq INTEGER DEFAULT 0,
    category TEXT DEFAULT '',
    is_listing INTEGER DEFAULT 0,
    status_intent TEXT DEFAULT '',
    status_phrase TEXT DEFAULT '',
    item_name TEXT DEFAULT '',
    items_json TEXT DEFAULT '[]',
    price REAL,
    price_text TEXT DEFAULT '',
    condition TEXT DEFAULT '',
    location TEXT DEFAULT '',
    job_title TEXT DEFAULT '',
    company TEXT DEFAULT '',
    salary TEXT DEFAULT '',
    headcount INTEGER,
    deadline TEXT DEFAULT '',
    activity_title TEXT DEFAULT '',
    event_time TEXT DEFAULT '',
    event_location TEXT DEFAULT '',
    contact TEXT DEFAULT '',
    extra_json TEXT DEFAULT '{}',
    base_status TEXT DEFAULT '',
    status TEXT DEFAULT '',
    created_at TEXT DEFAULT '',
    UNIQUE(timestamp, sender_hash, text_hash)
);
CREATE INDEX IF NOT EXISTS idx_messages_ts ON messages(timestamp);
CREATE INDEX IF NOT EXISTS idx_messages_cat ON messages(category);
CREATE TABLE IF NOT EXISTS status_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    sender_alias TEXT NOT NULL,
    status TEXT NOT NULL,
    target_item_id TEXT DEFAULT '',
    target_item_title TEXT DEFAULT '',
    method TEXT DEFAULT '',
    confidence REAL DEFAULT 0.0,
    applied INTEGER DEFAULT 0,
    note TEXT DEFAULT '',
    created_at TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_status_msg ON status_events(message_id);
CREATE TABLE IF NOT EXISTS pending_status (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT UNIQUE NOT NULL,
    timestamp TEXT NOT NULL,
    sender_alias TEXT NOT NULL,
    text TEXT NOT NULL,
    reason TEXT DEFAULT '',
    candidates_json TEXT DEFAULT '[]',
    created_at TEXT DEFAULT '',
    resolved INTEGER DEFAULT 0
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChatStore:
    def __init__(self, path: Path, salt: str):
        self.path = Path(path)
        self.salt = salt
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    def reset(self) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM status_events")
            conn.execute("DELETE FROM pending_status")
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM sender_map")
            conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('messages','status_events','pending_status')")

    # ------------------------------------------------------------------
    # 昵称映射（只保存哈希 -> 用户X，不保存原昵称）
    # ------------------------------------------------------------------
    def ensure_sender(self, raw_name: str, timestamp: str = "") -> tuple:
        h = hash_sender(raw_name, self.salt)
        with self.connect() as conn:
            row = conn.execute("SELECT alias FROM sender_map WHERE sender_hash=?", (h,)).fetchone()
            if row:
                return h, row["alias"]
            n = conn.execute("SELECT COUNT(*) AS c FROM sender_map").fetchone()["c"]
            alias = alias_name(n)
            # 极小概率别名已被占用（重置不彻底）时顺延
            while conn.execute("SELECT 1 FROM sender_map WHERE alias=?", (alias,)).fetchone():
                n += 1
                alias = alias_name(n)
            conn.execute(
                "INSERT INTO sender_map(sender_hash, alias, first_seen) VALUES (?,?,?)",
                (h, alias, timestamp or _now()),
            )
            return h, alias

    def alias_lookup(self) -> Dict[str, str]:
        """返回 {原始昵称: 用户X}。原始昵称只在此刻从调用方传入，不落库。"""
        return {}

    def sender_aliases(self) -> List[Dict[str, str]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT sender_hash, alias FROM sender_map ORDER BY alias").fetchall()
        return [dict(r) for r in rows]

    def alias_for_hash(self, h: str) -> str:
        with self.connect() as conn:
            row = conn.execute("SELECT alias FROM sender_map WHERE sender_hash=?", (h,)).fetchone()
        return row["alias"] if row else ""

    # ------------------------------------------------------------------
    # 消息
    # ------------------------------------------------------------------
    def add_message(self, record: Dict[str, Any]) -> bool:
        fields = [
            "message_id", "timestamp", "sender_hash", "sender_alias", "text",
            "text_hash", "source_file", "line_no", "seq", "category",
            "is_listing", "status_intent", "status_phrase", "item_name", "items_json",
            "price", "price_text", "condition", "location", "job_title",
            "company", "salary", "headcount", "deadline", "activity_title",
            "event_time", "event_location", "contact", "extra_json",
            "base_status", "status", "created_at",
        ]
        values = []
        for f in fields:
            v = record.get(f)
            if f in ("items_json", "extra_json") and not isinstance(v, str):
                v = json.dumps(v or ([] if f == "items_json" else {}), ensure_ascii=False)
            if f == "created_at" and not v:
                v = _now()
            values.append(v)
        sql = (
            "INSERT OR IGNORE INTO messages(" + ",".join(fields) + ") VALUES ("
            + ",".join(["?"] * len(fields)) + ")"
        )
        with self.connect() as conn:
            cur = conn.execute(sql, values)
            return cur.rowcount > 0

    def _row_to_message(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        for key, default in (("items_json", []), ("extra_json", {})):
            try:
                d[key] = json.loads(d.get(key) or ("[]" if key == "items_json" else "{}"))
            except Exception:
                d[key] = default
        return d

    def list_messages(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages ORDER BY timestamp ASC, id ASC"
            ).fetchall()
        return [self._row_to_message(r) for r in rows]

    def get_message(self, message_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM messages WHERE message_id=?", (message_id,)).fetchone()
        return self._row_to_message(row) if row else None

    def count_messages(self) -> int:
        with self.connect() as conn:
            return conn.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"]

    def distinct_sources(self) -> List[str]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT source_file, MIN(timestamp) AS t FROM messages GROUP BY source_file ORDER BY t"
            ).fetchall()
        return [r["source_file"] for r in rows if r["source_file"]]

    def update_message_status(self, message_id: str, status: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE messages SET status=? WHERE message_id=?", (status, message_id))

    # ------------------------------------------------------------------
    # 状态事件 / 待确认队列
    # ------------------------------------------------------------------
    def clear_derived(self) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM status_events")
            conn.execute("DELETE FROM pending_status")
            conn.execute("UPDATE messages SET status=''")

    def add_status_event(self, message_id: str, timestamp: str, sender_alias: str,
                         status: str, target_item_id: str = "", target_item_title: str = "",
                         method: str = "", confidence: float = 0.0, applied: bool = False,
                         note: str = "") -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO status_events(message_id,timestamp,sender_alias,status,"
                "target_item_id,target_item_title,method,confidence,applied,note,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (message_id, timestamp, sender_alias, status, target_item_id,
                 target_item_title, method, float(confidence), 1 if applied else 0,
                 note, _now()),
            )
            return int(cur.lastrowid)

    def list_status_events(self, applied: Optional[bool] = None) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM status_events"
        params: List[Any] = []
        if applied is not None:
            sql += " WHERE applied=?"
            params.append(1 if applied else 0)
        sql += " ORDER BY timestamp ASC, id ASC"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def add_pending(self, message_id: str, timestamp: str, sender_alias: str,
                    text: str, reason: str, candidates: Iterable[Dict[str, Any]] = ()) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO pending_status(message_id,timestamp,sender_alias,text,"
                "reason,candidates_json,created_at,resolved) VALUES (?,?,?,?,?,?,?,0)",
                (message_id, timestamp, sender_alias, text, reason,
                 json.dumps(list(candidates), ensure_ascii=False), _now()),
            )

    def list_pending(self, unresolved_only: bool = True) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM pending_status"
        if unresolved_only:
            sql += " WHERE resolved=0"
        sql += " ORDER BY timestamp ASC, id ASC"
        with self.connect() as conn:
            rows = [dict(r) for r in conn.execute(sql).fetchall()]
        for r in rows:
            try:
                r["candidates_json"] = json.loads(r.get("candidates_json") or "[]")
            except Exception:
                r["candidates_json"] = []
        return rows

    def stats(self) -> Dict[str, Any]:
        with self.connect() as conn:
            messages = conn.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"]
            senders = conn.execute("SELECT COUNT(*) AS c FROM sender_map").fetchone()["c"]
            events = conn.execute("SELECT COUNT(*) AS c FROM status_events").fetchone()["c"]
            applied = conn.execute("SELECT COUNT(*) AS c FROM status_events WHERE applied=1").fetchone()["c"]
            pending = conn.execute("SELECT COUNT(*) AS c FROM pending_status WHERE resolved=0").fetchone()["c"]
            cats = {r["category"]: r["c"] for r in conn.execute(
                "SELECT category, COUNT(*) AS c FROM messages GROUP BY category ORDER BY c DESC"
            ).fetchall()}
        return {
            "messages": messages, "senders": senders, "status_events": events,
            "status_applied": applied, "pending": pending, "categories": cats,
        }

    def close(self) -> None:
        pass
