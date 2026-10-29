# -*- coding: utf-8 -*-
"""业务状态存储：通知快照、内容哈希、变化事件。

SQLite 只保存“业务状态”（用于幂等 sync、change diff、待办展示），
知识图谱仍由 Semantica 的 GraphBuilder / ContextGraph 构建与查询。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .config import DB_PATH


SCHEMA = """
CREATE TABLE IF NOT EXISTS notices (
    url TEXT PRIMARY KEY,
    notice_id TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    category TEXT,
    organization TEXT,
    source_file TEXT,
    posted_at TEXT,
    deadline TEXT,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    fields_json TEXT NOT NULL,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT NOT NULL,
    notice_id TEXT,
    content_hash TEXT NOT NULL,
    fields_json TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    source_file TEXT,
    UNIQUE(url, content_hash)
);
CREATE TABLE IF NOT EXISTS changes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT NOT NULL,
    notice_id TEXT,
    change_type TEXT NOT NULL,
    field TEXT NOT NULL DEFAULT '',
    old_value TEXT NOT NULL DEFAULT '',
    new_value TEXT NOT NULL DEFAULT '',
    old_hash TEXT NOT NULL DEFAULT '',
    new_hash TEXT NOT NULL DEFAULT '',
    detected_at TEXT NOT NULL,
    relevant INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(url, change_type, field, old_hash, new_hash)
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _parse_iso(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def notice_status(notice: Dict[str, Any], now: datetime) -> str:
    """active / expired / future。无截止时间视为 active。"""
    posted = _parse_iso(notice.get("posted_at"))
    if posted and posted > now:
        return "future"
    deadline = _parse_iso(notice.get("deadline"))
    if deadline and deadline < now:
        return "expired"
    return "active"


class NoticeStore:
    def __init__(self, path: str | Path = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """打开连接并在退出时提交/回滚后关闭。

        Windows 下未关闭的 SQLite 句柄会导致临时目录无法删除，因此这里
        显式管理事务与 close，而不是只依赖 ``with conn``（它不会关闭连接）。
        """
        conn = sqlite3.connect(str(self.path), timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def reset(self) -> None:
        if self.path.exists():
            try:
                self.path.unlink()
            except OSError:
                # Windows 下偶尔有句柄占用，退化为清空表。
                with self._connect() as conn:
                    conn.executescript("DROP TABLE IF EXISTS notices; DROP TABLE IF EXISTS snapshots;"
                                       "DROP TABLE IF EXISTS changes; DROP TABLE IF EXISTS meta;")
        self._init_schema()

    # ------------------------------------------------------------------
    # 通知 upsert（按 URL + 内容哈希幂等）
    # ------------------------------------------------------------------
    def upsert_notice(self, notice: Dict[str, Any], now: datetime) -> Dict[str, Any]:
        url = str(notice.get("url") or "")
        notice_id = str(notice.get("notice_id") or "")
        if not url or not notice_id:
            raise ValueError("notice.url 和 notice.notice_id 不能为空")
        fields_json = json.dumps(notice, ensure_ascii=False, sort_keys=True)
        content_hash = str(notice.get("content_hash") or "")
        status = notice_status(notice, now)
        now_iso = _iso(now)
        existing = self.get_notice(url)
        with self._connect() as conn:
            if existing is None:
                conn.execute(
                    """INSERT INTO notices(url, notice_id, title, category, organization,
                       source_file, posted_at, deadline, content_hash, status, fields_json,
                       first_seen, last_seen, updated_at)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (url, notice_id, notice.get("title", ""), notice.get("category", ""),
                     notice.get("organization", ""), notice.get("source_file", ""),
                     notice.get("posted_at"), notice.get("deadline"), content_hash, status,
                     fields_json, now_iso, now_iso, now_iso),
                )
                conn.execute(
                    """INSERT OR IGNORE INTO snapshots(url, notice_id, content_hash, fields_json,
                       captured_at, source_file) VALUES(?,?,?,?,?,?)""",
                    (url, notice_id, content_hash, fields_json, now_iso, notice.get("source_file", "")),
                )
                return {"created": True, "changed": True, "previous": None,
                        "current": notice, "hash": content_hash, "status": status}
            previous = existing
            if existing.get("content_hash") == content_hash:
                conn.execute(
                    "UPDATE notices SET last_seen=?, status=?, source_file=?, deadline=?, title=? WHERE url=?",
                    (now_iso, status, notice.get("source_file", ""), notice.get("deadline"),
                     notice.get("title", ""), url),
                )
                return {"created": False, "changed": False, "previous": previous,
                        "current": notice, "hash": content_hash, "status": status}
            conn.execute(
                """UPDATE notices SET notice_id=?, title=?, category=?, organization=?,
                   source_file=?, posted_at=?, deadline=?, content_hash=?, status=?,
                   fields_json=?, last_seen=?, updated_at=? WHERE url=?""",
                (notice_id, notice.get("title", ""), notice.get("category", ""),
                 notice.get("organization", ""), notice.get("source_file", ""),
                 notice.get("posted_at"), notice.get("deadline"), content_hash, status,
                 fields_json, now_iso, now_iso, url),
            )
            conn.execute(
                """INSERT OR IGNORE INTO snapshots(url, notice_id, content_hash, fields_json,
                   captured_at, source_file) VALUES(?,?,?,?,?,?)""",
                (url, notice_id, content_hash, fields_json, now_iso, notice.get("source_file", "")),
            )
            return {"created": False, "changed": True, "previous": previous,
                    "current": notice, "hash": content_hash, "status": status}

    def get_notice(self, key: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM notices WHERE url=? OR notice_id=?", (key, key)).fetchone()
        return self._row_to_notice(row) if row else None

    def all_notices(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM notices ORDER BY notice_id").fetchall()
        return [self._row_to_notice(r) for r in rows]

    def _row_to_notice(self, row: sqlite3.Row) -> Dict[str, Any]:
        try:
            notice = json.loads(row["fields_json"])
        except (json.JSONDecodeError, TypeError):
            notice = {}
        notice["notice_id"] = row["notice_id"]
        notice["url"] = row["url"]
        notice["content_hash"] = row["content_hash"]
        notice["status"] = row["status"]
        notice["first_seen"] = row["first_seen"]
        notice["last_seen"] = row["last_seen"]
        notice["updated_at"] = row["updated_at"]
        return notice

    def count_notices(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM notices").fetchone()[0])

    # ------------------------------------------------------------------
    # 变化事件
    # ------------------------------------------------------------------
    def insert_change(self, url: str, notice_id: str, change_type: str,
                      field: str = "", old_value: str = "", new_value: str = "",
                      old_hash: str = "", new_hash: str = "", detected_at: Optional[str] = None,
                      relevant: bool = False, payload: Optional[Dict[str, Any]] = None) -> bool:
        row = (
            url, notice_id, change_type, field or "", str(old_value or ""),
            str(new_value or ""), old_hash or "", new_hash or "",
            detected_at or datetime.now().isoformat(timespec="seconds"),
            1 if relevant else 0,
            json.dumps(payload or {}, ensure_ascii=False, sort_keys=True),
        )
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT OR IGNORE INTO changes(url, notice_id, change_type, field, old_value,
                   new_value, old_hash, new_hash, detected_at, relevant, payload_json)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?)""", row,
            )
            return cur.rowcount > 0

    def get_changes(self, relevant_only: bool = False) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM changes"
        if relevant_only:
            sql += " WHERE relevant=1"
        sql += " ORDER BY id"
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["relevant"] = bool(item["relevant"])
            try:
                item["payload"] = json.loads(item["payload_json"])
            except (json.JSONDecodeError, TypeError):
                item["payload"] = {}
            out.append(item)
        return out

    def changes_for(self, url: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM changes WHERE url=? ORDER BY id", (url,)).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["relevant"] = bool(item["relevant"])
            try:
                item["payload"] = json.loads(item["payload_json"])
            except (json.JSONDecodeError, TypeError):
                item["payload"] = {}
            out.append(item)
        return out

    def count_changes(self, relevant_only: bool = False) -> int:
        sql = "SELECT COUNT(*) FROM changes" + (" WHERE relevant=1" if relevant_only else "")
        with self._connect() as conn:
            return int(conn.execute(sql).fetchone()[0])

    # ------------------------------------------------------------------
    # 元信息
    # ------------------------------------------------------------------
    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute("INSERT INTO meta(key, value) VALUES(?,?) "
                         "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def get_meta(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            snapshots = int(conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0])
            by_status = {r["status"]: r["n"] for r in conn.execute(
                "SELECT status, COUNT(*) AS n FROM notices GROUP BY status").fetchall()}
            by_category = {r["category"]: r["n"] for r in conn.execute(
                "SELECT category, COUNT(*) AS n FROM notices GROUP BY category").fetchall()}
        return {
            "notices": self.count_notices(),
            "snapshots": snapshots,
            "changes": self.count_changes(),
            "relevant_changes": self.count_changes(relevant_only=True),
            "by_status": by_status,
            "by_category": by_category,
            "last_sync": self.get_meta("last_sync", ""),
        }
