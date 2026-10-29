# -*- coding: utf-8 -*-
import unittest
from pathlib import Path

from tests.helpers import PAGES_DIR, ROOT

from src.extract import (extract_notice, normalize_datetime, normalize_deadline,
                         notice_to_entities)


class TestTimeNormalization(unittest.TestCase):
    def test_chinese_date_deadline_is_end_of_day(self):
        self.assertEqual("2026-11-15T23:59:00", normalize_deadline("2026年11月15日"))
        self.assertEqual("2026-11-15T23:59:00", normalize_deadline("11月15日前"))

    def test_iso_and_chinese_datetime_keep_clock(self):
        self.assertEqual("2026-11-15T17:00:00", normalize_deadline("2026-11-15 17:00"))
        self.assertEqual("2026-11-15T17:00:00", normalize_deadline("2026年11月15日17:00"))
        self.assertEqual("2026-11-15T17:00:00", normalize_datetime("2026-11-15T17:00:00"))

    def test_range_takes_start_date(self):
        self.assertEqual("2026-12-21T00:00:00", normalize_datetime("2026-12-21至2027-01-08"))


class TestHtmlExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p01 = extract_notice(
            PAGES_DIR / "p01_undergrad_contest.html",
            url="https://www.example.edu.cn/undergraduate/notice/2026/1008-programming-contest.html",
            source_id="p01", category="竞赛", publisher="本科生院",
            source_file="data/raw/pages/p01_undergrad_contest.html",
        )
        cls.p02 = extract_notice(
            PAGES_DIR / "p02_college_internship.html",
            url="https://www.example.edu.cn/college/notice/2026/1010-internship.html",
            source_id="p02", category="实习", publisher="计算机学院",
            source_file="data/raw/pages/p02_college_internship.html",
        )

    def test_p01_core_fields(self):
        n = self.p01
        self.assertIn("程序设计竞赛", n.title)
        self.assertEqual("2026-10-08T00:00:00", n.posted_at)
        self.assertEqual("2026-11-15T17:00:00", n.deadline)
        self.assertEqual("创新创业楼A301", n.location)
        self.assertIn("李老师", n.contact)
        self.assertIn("010-00000001", n.contact)
        self.assertIn("软件工程", n.audience_text)
        self.assertIn("竞赛", n.topics)

    def test_p01_materials_are_structured(self):
        self.assertEqual(
            ["2026年校园程序设计竞赛报名表", "学生证复印件", "个人简历"],
            self.p01.materials,
        )

    def test_body_excludes_navigation_and_footer(self):
        self.assertNotIn("版权所有", self.p01.body_text)
        self.assertNotIn("项目申报 | 实践基地", self.p01.body_text)
        self.assertIn("报名截止时间", self.p01.body_text)

    def test_every_extracted_field_has_evidence(self):
        for field_name in ("title", "posted_at", "deadline", "audience",
                           "materials", "location", "contact", "organization"):
            self.assertIn(field_name, self.p01.evidence)
            self.assertTrue(self.p01.evidence[field_name])
            row = self.p01.evidence[field_name][0]
            self.assertTrue(row["url"].startswith("https://www.example.edu.cn/"))
            self.assertTrue(row["location"])
            self.assertTrue(row["quote"])

    def test_p02_materials_and_deadline(self):
        self.assertEqual("2026-11-20T17:00:00", self.p02.deadline)
        self.assertIn("本科成绩单", self.p02.materials)
        self.assertIn("实习意向表", self.p02.materials)

    def test_expired_page_still_extracts(self):
        n = extract_notice(
            PAGES_DIR / "p07_expired_practice.html",
            url="https://www.example.edu.cn/x/p07.html", source_id="p07",
            category="社会实践", publisher="创新创业学院",
            source_file="data/raw/pages/p07_expired_practice.html",
        )
        self.assertEqual("2026-10-10T17:00:00", n.deadline)
        self.assertEqual("社会实践", n.category)

    def test_entities_and_relations(self):
        entities, relationships = notice_to_entities(self.p01)
        types = {e["type"] for e in entities}
        self.assertTrue({"NOTICE", "DEADLINE", "AUDIENCE", "ORGANIZATION",
                         "MATERIAL", "TOPIC"}.issubset(types))
        deadline = [e for e in entities if e["type"] == "DEADLINE"][0]
        self.assertEqual("deadline:p01", deadline["id"])
        self.assertTrue(deadline["name"].startswith("p01 截止"))
        rels = {(r["type"], r["source"], r["target"]) for r in relationships}
        self.assertIn(("DUE_AT", "p01", "deadline:p01"), rels)
        self.assertIn(("FOR_AUDIENCE", "p01", "aud:软件工程"), rels)
        self.assertTrue(any(r[0] == "REQUIRES" for r in rels))


if __name__ == "__main__":
    unittest.main()
