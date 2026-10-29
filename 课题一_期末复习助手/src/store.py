# -*- coding: utf-8 -*-
"""业务状态存储：只保存作答记录与错题本，不保存知识图谱。

知识图谱、实体、关系、图查询与溯源全部由 Semantica 负责，SQLite 不替代图。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class ReviewStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _db(self):
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._db() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question_id TEXT NOT NULL,
                    question_type TEXT NOT NULL,
                    concept TEXT NOT NULL,
                    user_answer TEXT NOT NULL,
                    correct_answer TEXT NOT NULL,
                    score REAL NOT NULL,
                    correct INTEGER NOT NULL,
                    source TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_attempts_concept ON attempts(concept);
                CREATE TABLE IF NOT EXISTS wrongbook (
                    concept TEXT PRIMARY KEY,
                    wrong_count INTEGER NOT NULL DEFAULT 0,
                    last_wrong_at TEXT NOT NULL,
                    last_question_id TEXT,
                    last_user_answer TEXT,
                    last_correct_answer TEXT,
                    last_source TEXT
                );
                """
            )

    def record_attempt(self, question: Dict[str, Any], user_answer: str,
                       result: Dict[str, Any]) -> int:
        created_at = _now_iso()
        concept = str(question.get("concept") or result.get("concept") or "未标注")
        qid = str(question.get("id") or "unknown")
        qtype = str(question.get("type") or "unknown")
        correct_answer = str(question.get("answer") or "")
        score = float(result.get("score", 0.0))
        correct = 1 if result.get("correct") else 0
        source = str(question.get("source") or "")
        with self._db() as conn:
            cur = conn.execute(
                """
                INSERT INTO attempts
                (question_id, question_type, concept, user_answer, correct_answer,
                 score, correct, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (qid, qtype, concept, user_answer, correct_answer,
                 score, correct, source, created_at),
            )
            attempt_id = int(cur.lastrowid)
            if not correct:
                conn.execute(
                    """
                    INSERT INTO wrongbook
                    (concept, wrong_count, last_wrong_at, last_question_id,
                     last_user_answer, last_correct_answer, last_source)
                    VALUES (?, 1, ?, ?, ?, ?, ?)
                    ON CONFLICT(concept) DO UPDATE SET
                        wrong_count = wrong_count + 1,
                        last_wrong_at = excluded.last_wrong_at,
                        last_question_id = excluded.last_question_id,
                        last_user_answer = excluded.last_user_answer,
                        last_correct_answer = excluded.last_correct_answer,
                        last_source = excluded.last_source
                    """,
                    (concept, created_at, qid, user_answer, correct_answer, source),
                )
        return attempt_id

    def wrongbook(self) -> List[Dict[str, Any]]:
        with self._db() as conn:
            rows = conn.execute(
                """
                SELECT concept, wrong_count, last_wrong_at, last_question_id,
                       last_user_answer, last_correct_answer, last_source
                FROM wrongbook
                ORDER BY wrong_count DESC, last_wrong_at DESC, concept
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def attempts(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._db() as conn:
            rows = conn.execute(
                """
                SELECT * FROM attempts ORDER BY id DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def summary(self) -> Dict[str, Any]:
        with self._db() as conn:
            attempt_count = conn.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
            wrong_concepts = conn.execute("SELECT COUNT(*) FROM wrongbook").fetchone()[0]
            wrong_attempts = conn.execute("SELECT COUNT(*) FROM attempts WHERE correct=0").fetchone()[0]
        return {
            "attempts": int(attempt_count),
            "wrong_concepts": int(wrong_concepts),
            "wrong_attempts": int(wrong_attempts),
        }

    def reset_business(self) -> None:
        """仅清空作答/错题业务状态，不触碰 Semantica 知识图谱。"""
        with self._db() as conn:
            conn.execute("DELETE FROM attempts")
            conn.execute("DELETE FROM wrongbook")
