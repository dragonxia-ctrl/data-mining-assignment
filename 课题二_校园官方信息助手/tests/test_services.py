# -*- coding: utf-8 -*-
import tempfile
import unittest
from pathlib import Path

from tests.helpers import (PAGES_V2_DIR, SOURCES_V2_PATH, extract_pages,
                           make_service)

from src.config import parse_now
from src.extract import format_datetime_cn
from src.services import (audience_matches, completeness, deadline_info,
                          diff_notice, score_notice, todo_to_ics,
                          todo_to_markdown)


class TestServices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.tmp.name)
        cls.notices = extract_pages()
        cls.service = make_service(cls.tmp_path, cls.notices)
        cls.now = parse_now()
        cls.profile = cls.service.profile
        cls.by_id = {n.notice_id: n for n in cls.notices}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_audience_match_and_mismatch(self):
        p01 = self.by_id["p01"].to_dict()
        p08 = self.by_id["p08"].to_dict()
        p06 = self.by_id["p06"].to_dict()
        self.assertTrue(audience_matches(p01, self.profile)["matched"])
        self.assertTrue(audience_matches(p06, self.profile)["matched"])
        mismatch = audience_matches(p08, self.profile)
        self.assertFalse(mismatch["matched"])
        self.assertIn("汉语言文学", mismatch["reason"])

    def test_list_relevant_filters_expired_and_other_major(self):
        items = self.service.list_relevant()
        ids = {n["notice_id"] for n in items}
        self.assertEqual({"p01", "p02", "p03", "p04", "p05", "p06", "p09"}, ids)
        self.assertEqual(7, len(items))
        self.assertNotIn("p07", ids)  # 已过期
        self.assertNotIn("p08", ids)  # 专业不匹配
        for n in items:
            self.assertTrue(n["evaluation"]["audience_matched"])
            self.assertFalse(n["is_expired"])

    def test_scoring_weights_and_reasons(self):
        p01 = score_notice(self.by_id["p01"].to_dict(), self.profile, self.now)
        p03 = score_notice(self.by_id["p03"].to_dict(), self.profile, self.now)
        self.assertAlmostEqual(0.88, p01["match_score"], places=2)
        self.assertLess(p03["match_score"], p01["match_score"])
        dims = {c["dimension"] for c in p01["components"]}
        self.assertTrue({"受众", "兴趣", "紧急度", "完整度"}.issubset(dims))
        self.assertIn("兴趣命中：竞赛", p01["reason_text"])
        self.assertIn("关键字段完整 7/7", p01["reason_text"])

    def test_deadline_urgency_and_expiry(self):
        p01 = deadline_info(self.by_id["p01"].to_dict(), self.now)
        p04 = deadline_info(self.by_id["p04"].to_dict(), self.now)
        p07 = deadline_info(self.by_id["p07"].to_dict(), self.now)
        self.assertEqual(20, p01["days_left"])
        self.assertAlmostEqual(0.40, p01["urgency"])
        self.assertEqual(13, p04["days_left"])
        self.assertAlmostEqual(0.65, p04["urgency"])
        self.assertTrue(p07["is_expired"])
        self.assertGreater(p07["overdue_days"], 0)

    def test_completeness(self):
        c = completeness(self.by_id["p01"].to_dict())
        self.assertEqual(7, len(c["present"]))
        self.assertEqual([], c["missing"])
        self.assertAlmostEqual(1.0, c["score"])

    def test_todo_sorted_by_deadline_with_materials(self):
        result = self.service.make_todo(export=False)
        items = result["items"]
        self.assertEqual(7, len(items))
        self.assertEqual("p09", items[0]["notice_id"])
        self.assertEqual("p03", items[-1]["notice_id"])
        deadlines = [it["deadline"] for it in items]
        self.assertEqual(sorted(deadlines), deadlines)
        for it in items:
            self.assertTrue(it["url"].startswith("https://www.example.edu.cn/"))
            self.assertTrue(it["materials"])
            self.assertIn(it["priority"], {"紧急", "高", "普通"})

    def test_markdown_and_ics_export(self):
        out = self.tmp_path / "exports"
        result = self.service.make_todo(export=True, output_dir=out)
        md_path = Path(result["markdown"])
        ics_path = Path(result["ics"])
        self.assertTrue(md_path.exists())
        self.assertTrue(ics_path.exists())
        md = md_path.read_text(encoding="utf-8")
        self.assertIn("校园通知待办清单", md)
        self.assertIn("程序设计竞赛", md)
        self.assertIn("https://www.example.edu.cn/", md)
        ics = ics_path.read_text(encoding="utf-8")
        self.assertTrue(ics.startswith("BEGIN:VCALENDAR"))
        self.assertIn("BEGIN:VEVENT", ics)
        self.assertIn("UID:p01@campus.example.edu.cn", ics)
        self.assertIn("DTSTART:20261115T170000", ics)
        self.assertIn("URL:https://www.example.edu.cn/", ics)
        self.assertTrue(ics.rstrip().endswith("END:VCALENDAR"))

    def test_todo_render_helpers(self):
        items = self.service.make_todo(export=False)["items"]
        md = todo_to_markdown(items, self.profile, self.now)
        ics = todo_to_ics(items, self.now)
        self.assertIn("| 1 | 2026-11-05 17:00 |", md)
        self.assertIn("按截止时间排序", md)
        self.assertIn("BEGIN:VALARM", ics)

    def test_diff_deadline_materials_and_expired(self):
        v2 = {n.notice_id: n.to_dict()
              for n in extract_pages(PAGES_V2_DIR, SOURCES_V2_PATH)}
        p01_changes = diff_notice(self.by_id["p01"].to_dict(), v2["p01"], self.now)
        self.assertIn("deadline_changed", {c["change_type"] for c in p01_changes})
        self.assertIn("2026-11-22 17:00", [c["new_value"] for c in p01_changes
                                           if c["change_type"] == "deadline_changed"][0])
        p02_changes = diff_notice(self.by_id["p02"].to_dict(), v2["p02"], self.now)
        mat = [c for c in p02_changes if c["change_type"] == "materials_changed"]
        self.assertEqual(1, len(mat))
        self.assertIn("项目作品集", mat[0]["new_value"])
        p05_changes = diff_notice(self.by_id["p05"].to_dict(), v2["p05"], self.now)
        types = {c["change_type"] for c in p05_changes}
        self.assertIn("deadline_changed", types)
        self.assertIn("expired", types)

    def test_diff_new_notice(self):
        v2 = {n.notice_id: n.to_dict()
              for n in extract_pages(PAGES_V2_DIR, SOURCES_V2_PATH)}
        changes = diff_notice(None, v2["p10"], self.now)
        self.assertEqual("new_notice", changes[0]["change_type"])
        self.assertIn("创新创业", changes[0]["description"])

    def test_format_datetime_cn_is_stable(self):
        self.assertEqual("2026-11-15 17:00", format_datetime_cn("2026-11-15T17:00:00"))


if __name__ == "__main__":
    unittest.main()
