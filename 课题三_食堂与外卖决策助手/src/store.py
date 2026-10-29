# -*- coding: utf-8 -*-
"""业务状态存储（SQLite）。

知识图谱由 Semantica 保存在 data/knowledge/；这里只保存随时间变化的业务状态：
评分、窗口黑名单、推荐历史、用户偏好与审计日志。SQLite 不替代知识图。
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AppStore:
    """SQLite 业务状态仓库。每次操作使用短连接，避免长事务锁文件。"""

    def __init__(self, db_path: Path, raw_ratings_path: Optional[Path] = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        if raw_ratings_path is not None:
            self._import_raw_ratings(Path(raw_ratings_path))

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ratings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    target_type TEXT NOT NULL CHECK(target_type IN ('dish','venue')),
                    target_id TEXT NOT NULL,
                    stars INTEGER NOT NULL CHECK(stars BETWEEN 1 AND 5),
                    comment TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ratings_target
                    ON ratings(target_type, target_id, created_at);
                CREATE TABLE IF NOT EXISTS blacklist (
                    venue_id TEXT PRIMARY KEY,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS recommendation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    query TEXT NOT NULL DEFAULT '',
                    preferences_json TEXT NOT NULL,
                    constraints_json TEXT NOT NULL,
                    recommendations_json TEXT NOT NULL,
                    notes_json TEXT NOT NULL DEFAULT '[]'
                );
                CREATE TABLE IF NOT EXISTS preferences (
                    user_id TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    action TEXT NOT NULL,
                    detail_json TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def _import_raw_ratings(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(rows, list) or not rows:
            return
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) AS n FROM ratings").fetchone()["n"]
            if count:
                return
            for row in rows:
                if not isinstance(row, dict):
                    continue
                target_type = row.get("target_type")
                target_id = str(row.get("target_id", "")).strip()
                stars = row.get("stars")
                if target_type not in ("dish", "venue") or not target_id:
                    continue
                if not isinstance(stars, int) or isinstance(stars, bool) or not 1 <= stars <= 5:
                    continue
                conn.execute(
                    "INSERT INTO ratings(target_type,target_id,stars,comment,created_at) "
                    "VALUES(?,?,?,?,?)",
                    (target_type, target_id, stars, str(row.get("comment", ""))[:500],
                     str(row.get("created_at") or utc_now())),
                )
            conn.commit()

    # ------------------------------------------------------------------
    # 评分
    # ------------------------------------------------------------------
    def add_rating(self, target_type: str, target_id: str, stars: int,
                   comment: str = "") -> Dict[str, Any]:
        if target_type not in ("dish", "venue"):
            raise ValueError("target_type 必须是 dish 或 venue")
        target_id = str(target_id or "").strip()
        if not target_id:
            raise ValueError("target_id 不能为空")
        if isinstance(stars, bool) or not isinstance(stars, int) or not 1 <= stars <= 5:
            raise ValueError("评分必须是 1-5 的整数")
        if comment is None:
            comment = ""
        if not isinstance(comment, str):
            raise ValueError("comment 必须是字符串")
        created_at = utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO ratings(target_type,target_id,stars,comment,created_at) "
                "VALUES(?,?,?,?,?)",
                (target_type, target_id, stars, comment.strip()[:500], created_at),
            )
            conn.commit()
            rating_id = int(cur.lastrowid)
        return {
            "id": rating_id,
            "target_type": target_type,
            "target_id": target_id,
            "stars": stars,
            "comment": comment.strip()[:500],
            "created_at": created_at,
        }

    def recent_venue_ratings(self, venue_id: str, dish_ids: Sequence[str],
                             limit: int = 5) -> List[Dict[str, Any]]:
        dish_ids = [str(x) for x in dish_ids]
        clauses = ["(target_type='venue' AND target_id=?)"]
        params: List[Any] = [str(venue_id)]
        if dish_ids:
            placeholders = ",".join("?" for _ in dish_ids)
            clauses.append(f"(target_type='dish' AND target_id IN ({placeholders}))")
            params.extend(dish_ids)
        params.append(int(limit))
        sql = (
            "SELECT * FROM ratings WHERE " + " OR ".join(clauses) +
            " ORDER BY created_at DESC, id DESC LIMIT ?"
        )
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def ratings_for_target(self, target_type: str, target_id: str,
                           limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM ratings WHERE target_type=? AND target_id=? "
                "ORDER BY created_at DESC, id DESC LIMIT ?",
                (target_type, str(target_id), int(limit)),
            ).fetchall()
        return [dict(row) for row in rows]

    def rating_stats(self, target_type: str, target_id: str) -> Dict[str, float]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n, AVG(stars) AS avg FROM ratings "
                "WHERE target_type=? AND target_id=?",
                (target_type, str(target_id)),
            ).fetchone()
        return {
            "count": int(row["n"] or 0),
            "avg": round(float(row["avg"]), 3) if row["n"] else 0.0,
        }

    def dish_rating_summary(self, dish_id: str) -> Dict[str, float]:
        stats = self.rating_stats("dish", dish_id)
        return {"avg": stats["avg"], "count": stats["count"]}

    def venue_rating_summary(self, venue_id: str, dish_ids: Sequence[str]) -> Dict[str, float]:
        dish_ids = [str(x) for x in dish_ids]
        if not dish_ids:
            return self.rating_stats("venue", venue_id)
        placeholders = ",".join("?" for _ in dish_ids)
        sql = (
            "SELECT COUNT(*) AS n, AVG(stars) AS avg FROM ratings WHERE "
            "(target_type='venue' AND target_id=?) OR "
            f"(target_type='dish' AND target_id IN ({placeholders}))"
        )
        with self._connect() as conn:
            row = conn.execute(sql, [str(venue_id), *dish_ids]).fetchone()
        return {
            "count": int(row["n"] or 0),
            "avg": round(float(row["avg"]), 3) if row["n"] else 0.0,
        }

    def all_dish_rating_summary(self) -> Dict[str, Dict[str, float]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT target_id, COUNT(*) AS n, AVG(stars) AS avg FROM ratings "
                "WHERE target_type='dish' GROUP BY target_id"
            ).fetchall()
        return {
            str(row["target_id"]): {
                "avg": round(float(row["avg"]), 3),
                "count": int(row["n"]),
            }
            for row in rows
        }

    def recent_ratings(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM ratings ORDER BY created_at DESC, id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # 黑名单
    # ------------------------------------------------------------------
    def blacklist_venue(self, venue_id: str, reason: str) -> Dict[str, Any]:
        venue_id = str(venue_id)
        created_at = utc_now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO blacklist(venue_id,reason,created_at) VALUES(?,?,?) "
                "ON CONFLICT(venue_id) DO UPDATE SET reason=excluded.reason, "
                "created_at=excluded.created_at",
                (venue_id, str(reason)[:1000], created_at),
            )
            conn.commit()
        return {"venue_id": venue_id, "reason": str(reason)[:1000], "created_at": created_at}

    def is_blacklisted(self, venue_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM blacklist WHERE venue_id=?", (str(venue_id),)
            ).fetchone()
        return row is not None

    def blacklist(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM blacklist ORDER BY created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def clear_blacklist(self, venue_id: Optional[str] = None) -> int:
        """仅供人工显式恢复或测试使用；Agent 不会自动调用。"""
        with self._connect() as conn:
            if venue_id is None:
                cur = conn.execute("DELETE FROM blacklist")
            else:
                cur = conn.execute("DELETE FROM blacklist WHERE venue_id=?", (str(venue_id),))
            conn.commit()
            return int(cur.rowcount)

    # ------------------------------------------------------------------
    # 推荐历史
    # ------------------------------------------------------------------
    def save_recommendation(self, query: str, preferences: Dict[str, Any],
                            constraints: Dict[str, Any],
                            recommendations: List[Dict[str, Any]],
                            notes: Iterable[str] = ()) -> int:
        created_at = utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO recommendation_history("
                "created_at,query,preferences_json,constraints_json,recommendations_json,notes_json"
                ") VALUES(?,?,?,?,?,?)",
                (
                    created_at,
                    str(query or "")[:2000],
                    json.dumps(preferences, ensure_ascii=False),
                    json.dumps(constraints, ensure_ascii=False),
                    json.dumps(recommendations, ensure_ascii=False),
                    json.dumps(list(notes), ensure_ascii=False),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def recommendation_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM recommendation_history ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            for key in ("preferences_json", "constraints_json", "recommendations_json", "notes_json"):
                try:
                    item[key.replace("_json", "")] = json.loads(item.pop(key))
                except (json.JSONDecodeError, TypeError):
                    item[key.replace("_json", "")] = None
            out.append(item)
        return out

    def latest_recommendation(self) -> Optional[Dict[str, Any]]:
        rows = self.recommendation_history(limit=1)
        return rows[0] if rows else None

    # ------------------------------------------------------------------
    # 偏好
    # ------------------------------------------------------------------
    def get_preferences(self) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data_json FROM preferences ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        try:
            data = json.loads(row["data_json"])
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None

    def save_preferences(self, preferences: Dict[str, Any]) -> None:
        user_id = str(preferences.get("user_id") or "demo-user")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO preferences(user_id,data_json,updated_at) VALUES(?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET data_json=excluded.data_json, "
                "updated_at=excluded.updated_at",
                (user_id, json.dumps(preferences, ensure_ascii=False), utc_now()),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # 审计
    # ------------------------------------------------------------------
    def log_audit(self, action: str, detail: Dict[str, Any]) -> int:
        created_at = utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO audit_log(created_at,action,detail_json) VALUES(?,?,?)",
                (created_at, str(action)[:200],
                 json.dumps(detail, ensure_ascii=False, default=str)[:8000]),
            )
            conn.commit()
            return int(cur.lastrowid)

    def audit_log(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            try:
                item["detail"] = json.loads(item.pop("detail_json"))
            except (json.JSONDecodeError, TypeError):
                item["detail"] = None
            out.append(item)
        return out
