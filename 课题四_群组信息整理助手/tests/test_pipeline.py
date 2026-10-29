# -*- coding: utf-8 -*-
"""流水线幂等性与脱敏产物测试。"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

from src.config import RAW_FILES
from support import get_env


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline, cls.summary = get_env()

    def test_reingesting_same_file_is_idempotent(self):
        before = self.pipeline.store.count_messages()
        summary = self.pipeline.ingest_incremental([RAW_FILES[0]])
        self.assertEqual(summary["ingest"]["new_messages"], 0)
        self.assertGreater(summary["ingest"]["duplicates"], 0)
        self.assertEqual(self.pipeline.store.count_messages(), before)
        self.assertEqual(summary["items"], 35)
        self.assertEqual(len({(it["canonical_title"], it["seller_alias"])
                              for it in self.pipeline.kb.items()}), 35)

    def test_masked_corpus_contains_no_raw_phone(self):
        masked_files = list(self.pipeline.masked_dir.glob("*_masked.txt"))
        self.assertEqual(len(masked_files), 3)
        joined = "\n".join(p.read_text(encoding="utf-8") for p in masked_files)
        self.assertNotRegex(joined, r"(?<!\d)1[3-9]\d{9}(?!\d)")
        self.assertIn("138****8000", joined)
        self.assertIn("用户A:", joined)

    def test_build_summary_and_exports(self):
        summary_path = self.pipeline.processed_dir / "build_summary.json"
        csv_path = self.pipeline.export_dir / "items.csv"
        md_path = self.pipeline.export_dir / "items.md"
        for p in (summary_path, csv_path, md_path):
            self.assertTrue(p.exists(), f"缺少 {p}")
        self.assertEqual(self.summary["messages"], 161)
        self.assertEqual(self.summary["status"]["applied"], 16)
        self.assertEqual(self.summary["status"]["pending"], 2)
        self.assertEqual(self.summary["dedupe"]["merged_groups"], 15)


if __name__ == "__main__":
    unittest.main()
