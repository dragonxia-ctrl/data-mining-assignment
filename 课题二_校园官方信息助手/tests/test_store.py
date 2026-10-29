# -*- coding: utf-8 -*-
import tempfile
import unittest
from pathlib import Path

from tests.helpers import PAGES_DIR, extract_pages

from src.config import parse_now
from src.extract import extract_notice
from src.store import NoticeStore, notice_status


class TestNoticeStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "store.db"
        self.store = NoticeStore(self.path)
        self.now = parse_now()
        self.p01 = extract_notice(
            PAGES_DIR / "p01_undergrad_contest.html",
            url="https://www.example.edu.cn/undergraduate/notice/2026/1008-programming-contest.html",
            source_id="p01", category="竞赛", publisher="本科生院",
            source_file="data/raw/pages/p01_undergrad_contest.html",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_upsert_is_idempotent_by_hash(self):
        first = self.store.upsert_notice(self.p01.to_dict(), self.now)
        second = self.store.upsert_notice(self.p01.to_dict(), self.now)
        self.assertTrue(first["created"])
        self.assertTrue(first["changed"])
        self.assertFalse(second["created"])
        self.assertFalse(second["changed"])
        self.assertEqual(1, self.store.count_notices())

    def test_changed_content_keeps_previous_snapshot(self):
        original = self.p01.to_dict()
        self.store.upsert_notice(original, self.now)
        changed = dict(original)
        changed["title"] = "关于举办2026年校园程序设计竞赛的补充通知"
        changed["content_hash"] = "changed-hash"
        result = self.store.upsert_notice(changed, self.now)
        self.assertTrue(result["changed"])
        self.assertEqual(original["title"], result["previous"]["title"])
        self.assertEqual(2, self.store.stats()["snapshots"])
        self.assertEqual(1, self.store.stats()["notices"])

    def test_get_notice_by_id_or_url(self):
        self.store.upsert_notice(self.p01.to_dict(), self.now)
        self.assertEqual("p01", self.store.get_notice("p01")["notice_id"])
        self.assertEqual("p01", self.store.get_notice(self.p01.url)["notice_id"])
        self.assertIsNone(self.store.get_notice("不存在"))

    def test_change_events_are_deduplicated(self):
        self.store.upsert_notice(self.p01.to_dict(), self.now)
        first = self.store.insert_change(
            url=self.p01.url, notice_id="p01", change_type="deadline_changed",
            field="deadline", old_value="2026-11-15 17:00",
            new_value="2026-11-22 17:00", old_hash="a", new_hash="b",
            relevant=True,
        )
        second = self.store.insert_change(
            url=self.p01.url, notice_id="p01", change_type="deadline_changed",
            field="deadline", old_value="2026-11-15 17:00",
            new_value="2026-11-22 17:00", old_hash="a", new_hash="b",
            relevant=True,
        )
        self.assertTrue(first)
        self.assertFalse(second)
        self.assertEqual(1, self.store.count_changes())
        self.assertEqual(1, self.store.count_changes(relevant_only=True))
        self.assertEqual("deadline_changed", self.store.get_changes()[0]["change_type"])

    def test_status_active_expired_future(self):
        notices = {n.notice_id: n.to_dict() for n in extract_pages()}
        self.assertEqual("active", notice_status(notices["p01"], self.now))
        self.assertEqual("expired", notice_status(notices["p07"], self.now))
        future = dict(notices["p01"])
        future["posted_at"] = "2026-12-01T00:00:00"
        self.assertEqual("future", notice_status(future, self.now))


if __name__ == "__main__":
    unittest.main()
