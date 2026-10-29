# -*- coding: utf-8 -*-
"""SQLite 状态层与幂等性测试。"""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.extract import hash_sender
from src.store import ChatStore

SALT = "unit-test-salt"


def make_record(message_id: str = "m1", text: str = "出台灯，20元，138****8000"):
    ts = "2026-09-03 18:00"
    return {
        "message_id": message_id,
        "timestamp": ts,
        "sender_hash": hash_sender("陈同学", SALT),
        "sender_alias": "用户A",
        "text": text,
        "text_hash": hash_sender(text, SALT),
        "source_file": "chat.txt",
        "line_no": 1,
        "category": "二手物品",
        "is_listing": 1,
        "status_intent": "",
        "items_json": [{"canonical": "台灯", "price": 20.0}],
    }


class TestChatStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "state.db"
        self.store = ChatStore(self.db, SALT)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sender_alias_stable(self):
        h1, a1 = self.store.ensure_sender("陈同学", "2026-09-03 10:00")
        h2, a2 = self.store.ensure_sender("陈同学", "2026-09-03 11:00")
        self.assertEqual(h1, h2)
        self.assertEqual(a1, a2)
        self.assertEqual(a1, "用户A")

    def test_message_insert_and_idempotency(self):
        self.assertTrue(self.store.add_message(make_record()))
        self.assertFalse(self.store.add_message(make_record()))
        self.assertFalse(self.store.add_message(make_record(message_id="different-id")))
        self.assertEqual(self.store.count_messages(), 1)

    def test_status_event_and_pending_queue(self):
        self.store.add_message(make_record())
        self.store.add_status_event(
            message_id="m1", timestamp="2026-09-03 18:00", sender_alias="用户A",
            status="sold", target_item_id="item:uA:1", target_item_title="台灯（用户A）",
            method="mention", confidence=0.95, applied=True,
        )
        self.store.add_pending(
            message_id="m2", timestamp="2026-09-04 10:00", sender_alias="用户B",
            text="已出", reason="无法唯一匹配", candidates=[{"item_id": "item:uB:1"}],
        )
        events = self.store.list_status_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["status"], "sold")
        pending = self.store.list_pending()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["reason"], "无法唯一匹配")
        self.assertIsInstance(pending[0]["candidates_json"], list)

    def test_database_stores_only_masked_text(self):
        self.store.add_message(make_record(text="台灯20元，电话138****8000"))
        conn = sqlite3.connect(self.db)
        try:
            row = conn.execute("SELECT text, sender_alias FROM messages").fetchone()
            columns = [r[1] for r in conn.execute("PRAGMA table_info(messages)").fetchall()]
        finally:
            conn.close()
        self.assertEqual(row[0], "台灯20元，电话138****8000")
        self.assertEqual(row[1], "用户A")
        self.assertNotIn("sender_name", columns)
        self.assertNotIn("13800138000", row[0])

    def test_reset_clears_business_state(self):
        self.store.add_message(make_record())
        self.store.add_pending("m2", "2026-09-04 10:00", "用户B", "已出", "no match")
        self.store.reset()
        self.assertEqual(self.store.count_messages(), 0)
        self.assertEqual(self.store.list_pending(), [])


if __name__ == "__main__":
    unittest.main()
