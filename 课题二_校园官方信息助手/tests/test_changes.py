# -*- coding: utf-8 -*-
import tempfile
import unittest
from pathlib import Path

from tests.helpers import (PAGES_DIR, PAGES_V2_DIR, SOURCES_PATH,
                           SOURCES_V2_PATH)

from src.config import PROFILE_PATH, PROJECT_ROOT, parse_now
from src.semantica_kb import SemanticaKB
from src.services import CampusService, Profile
from src.store import NoticeStore


class TestChangeMonitoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.now = parse_now()
        cls.kb = SemanticaKB(root / "kbroot")
        cls.store = NoticeStore(root / "changes.db")
        cls.service = CampusService(PROJECT_ROOT, cls.kb, cls.store,
                                    Profile.load(PROFILE_PATH), cls.now)
        cls.build = cls.service.build_knowledge(PAGES_DIR, SOURCES_PATH, reset=True)
        cls.sync = cls.service.sync(PAGES_V2_DIR, SOURCES_V2_PATH)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_v1_and_v2_graphs_are_built(self):
        self.assertEqual(9, self.build["extracted"])
        self.assertEqual(5, self.sync["extracted"])
        self.assertEqual("", self.sync.get("graph_error", ""))
        self.assertGreater(self.sync["graph"]["entities"],
                           self.build["graph"]["entities"])

    def test_changes_are_field_level_and_filtered(self):
        self.assertEqual(8, len(self.sync["changes"]))
        self.assertEqual(7, len(self.sync["alerts"]))
        self.assertEqual(1, len(self.sync["ignored"]))
        types = {c["change_type"] for c in self.sync["alerts"]}
        self.assertTrue({"deadline_changed", "materials_changed", "expired",
                         "new_notice"}.issubset(types))
        alert_ids = {c["notice_id"] for c in self.sync["alerts"]}
        self.assertEqual({"p01", "p02", "p05", "p10"}, alert_ids)
        self.assertEqual("p11", self.sync["ignored"][0]["notice_id"])
        for c in self.sync["changes"]:
            if c["change_type"] != "new_notice":
                self.assertTrue(c["old_hash"])
            self.assertTrue(c["new_hash"])
            self.assertTrue(c["description"])

    def test_deadline_material_and_new_notice_details(self):
        by_type = {}
        for c in self.sync["alerts"]:
            by_type.setdefault(c["change_type"], []).append(c)
        deadline_notices = {c["notice_id"] for c in by_type["deadline_changed"]}
        self.assertEqual({"p01", "p05"}, deadline_notices)
        p01 = [c for c in by_type["deadline_changed"] if c["notice_id"] == "p01"][0]
        self.assertEqual("2026-11-22 17:00", p01["new_value"])
        materials = by_type["materials_changed"]
        self.assertEqual("p02", materials[0]["notice_id"])
        self.assertIn("项目作品集", materials[0]["new_value"])
        new_ids = {c["notice_id"] for c in by_type["new_notice"]}
        self.assertEqual({"p10"}, new_ids)

    def test_relevant_set_after_v2(self):
        ids = {n["notice_id"] for n in self.service.list_relevant()}
        self.assertEqual({"p01", "p02", "p03", "p04", "p06", "p09", "p10"}, ids)
        all_ids = {n["notice_id"] for n in
                   self.service.list_relevant(include_expired=True)}
        self.assertIn("p05", all_ids)
        self.assertIn("p07", all_ids)
        self.assertNotIn("p08", all_ids)
        self.assertNotIn("p11", all_ids)
        self.assertEqual(7, len(self.service.make_todo(export=False)["items"]))

    def test_sync_is_idempotent(self):
        before = self.store.count_changes()
        again = self.service.sync(PAGES_V2_DIR, SOURCES_V2_PATH)
        self.assertEqual(0, len(again["changes"]))
        self.assertEqual([], again["alerts"])
        self.assertEqual(before, self.store.count_changes())

    def test_v2_has_one_deadline_node_per_notice(self):
        deadlines = [e for e in self.kb.kg["entities"] if e["type"] == "DEADLINE"]
        notices = [e for e in self.kb.kg["entities"] if e["type"] == "NOTICE"]
        self.assertEqual(11, len(notices))
        self.assertEqual(11, len(deadlines))
        self.assertEqual(11, len({e["id"] for e in deadlines}))
        for d in deadlines:
            self.assertFalse((d.get("metadata") or {}).get("provenance", {})
                             .get("merged_from"))


if __name__ == "__main__":
    unittest.main()
