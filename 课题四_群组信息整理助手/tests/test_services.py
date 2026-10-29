# -*- coding: utf-8 -*-
"""领域服务集成测试：真实数据 + 真实 Semantica 图。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from support import get_env


class TestServices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline, cls.summary = get_env()
        cls.svc = cls.pipeline.service
        cls.items = cls.svc.kb.items()

    def test_item_count_and_no_duplicate_entries(self):
        self.assertEqual(len(self.items), 35)
        self.assertEqual(self.svc.duplicate_entry_rate(), 0.0)
        keys = {(it["canonical_title"], it["seller_alias"]) for it in self.items}
        self.assertEqual(len(keys), len(self.items))

    def test_same_seller_listings_merged(self):
        math = [it for it in self.items if "高等数学上册" in it["title"]]
        self.assertEqual(len(math), 2)
        self.assertEqual(sorted(it["merge_count"] for it in math), [1, 2])
        keyboards = [it for it in self.items if it["title"] == "键盘"]
        self.assertEqual(len(keyboards), 2)
        self.assertEqual(sum(it["merge_count"] for it in keyboards), 3)

    def test_different_sellers_same_book_not_merged(self):
        math = [it for it in self.items if "高等数学上册" in it["title"]]
        self.assertEqual(len({it["seller_alias"] for it in math}), 2)
        self.assertEqual(len({it["item_id"] for it in math}), 2)
        self.assertEqual({it["status"] for it in math}, {"available", "sold"})

    def test_status_matching_sold_and_active(self):
        math = [it for it in self.items if "高等数学上册" in it["title"]]
        sold = next(it for it in math if it["status"] == "sold")
        active = next(it for it in math if it["status"] == "available")
        self.assertEqual(sold["status_label"], "已出")
        self.assertEqual(active["status_label"], "在售")
        self.assertNotEqual(sold["seller_alias"], active["seller_alias"])

    def test_ambiguous_and_unmatched_status_stay_pending(self):
        pending = self.pipeline.store.list_pending()
        self.assertEqual(len(pending), 2)
        texts = {p["text"] for p in pending}
        self.assertIn("已经出了，谢谢大家", texts)
        self.assertIn("已出", texts)
        ambiguous = next(p for p in pending if "已经出了" in p["text"])
        self.assertIn("间隔不足", ambiguous["reason"])
        self.assertGreaterEqual(len(ambiguous["candidates_json"]), 2)
        sender_items = [it for it in self.items if it["seller_alias"] == ambiguous["sender_alias"]]
        self.assertGreaterEqual(len(sender_items), 2)
        self.assertTrue(all(it["status"] == "available" for it in sender_items))
        unmatched = next(p for p in pending if p["text"] == "已出")
        self.assertFalse([it for it in self.items if it["seller_alias"] == unmatched["sender_alias"]])

    def test_active_list_excludes_closed_statuses(self):
        active = self.svc.list_items()
        self.assertEqual(len(active), 19)
        self.assertTrue(all(it["status"] == "available" for it in active))
        self.assertEqual(
            {c: sum(1 for it in active if it["category"] == c) for c in
             ("二手书", "二手物品", "招聘", "活动", "拼单")},
            {"二手书": 4, "二手物品": 7, "招聘": 3, "活动": 3, "拼单": 2},
        )

    def test_filters_by_category_status_price_time(self):
        books = self.svc.list_items(category="二手书")
        self.assertEqual(len(books), 4)
        self.assertTrue(all(it["category"] == "二手书" for it in books))
        sold = self.svc.list_items(status="已出")
        self.assertEqual(len(sold), 9)
        self.assertTrue(all(it["status"] == "sold" for it in sold))
        cheap = self.svc.list_items(max_price=20)
        self.assertTrue(cheap)
        self.assertTrue(all(it["price"] is not None and it["price"] <= 20 for it in cheap))
        recent = self.svc.list_items(since="2026-09-10 00:00")
        self.assertTrue(recent)
        self.assertTrue(all(it["first_seen"] >= "2026-09-10 00:00" for it in recent))
        all_items = self.svc.list_items(status="all", include_sold=True)
        self.assertEqual(len(all_items), 35)

    def test_alias_search_respects_status(self):
        active = self.svc.search_items("高数上")
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["status"], "available")
        both = self.svc.search_items("高数上", include_sold=True)
        self.assertEqual(len(both), 2)
        self.assertEqual({it["status"] for it in both}, {"available", "sold"})

    def test_fuzzy_search_returns_only_unsold_bicycle(self):
        results = self.svc.search_items("有没有人出自行车")
        self.assertTrue(results)
        self.assertTrue(all("自行车" in it["title"] for it in results))
        self.assertTrue(all(it["status"] == "available" for it in results))
        self.assertEqual(len(results), 1)
        all_results = self.svc.search_items("自行车", include_sold=True)
        self.assertEqual(len(all_results), 2)

    def test_category_search_via_graph(self):
        results = self.svc.search_items("招聘")
        self.assertTrue(results)
        self.assertTrue(all(it["category"] == "招聘" for it in results))
        self.assertTrue(all(it["status"] == "available" for it in results))

    def test_detail_has_neighbors_and_provenance(self):
        sold = next(it for it in self.items if "高等数学上册" in it["title"] and it["status"] == "sold")
        detail = self.svc.item_detail(sold["item_id"])
        self.assertIsNotNone(detail)
        types = {n["type"] for n in detail["neighbors"]}
        self.assertIn("Seller", types)
        self.assertIn("Status", types)
        self.assertIn("Item", types)
        self.assertEqual(detail["status_via_context_graph"], "已出")
        self.assertGreaterEqual(len(detail["provenance_chain"]), 4)
        self.assertTrue(any("高数上已出" in (e.get("source_quote") or "")
                            for e in detail["provenance_chain"]))

    def test_drafts(self):
        bicycle = self.svc.search_items("有没有人出自行车")[0]
        inquiry = self.svc.draft_message(bicycle["item_id"], "inquiry")
        self.assertIn("还在吗", inquiry["text"])
        self.assertIn("自行车", inquiry["text"])
        detail = self.svc.draft_message(bicycle["item_id"], "detail")
        self.assertIn("成色", detail["text"])
        activity = self.svc.list_items(category="活动")[0]
        signup = self.svc.draft_message(activity["item_id"], "signup")
        self.assertIn("报名", signup["text"])
        with self.assertRaises(ValueError):
            self.svc.draft_message(bicycle["item_id"], "signup")

    def test_stats(self):
        stats = self.svc.stats()
        self.assertEqual(stats["items_total"], 35)
        self.assertEqual(stats["active_total"], 19)
        self.assertEqual(stats["status_counts"]["sold"], 9)
        self.assertEqual(stats["pending_status"], 2)
        self.assertAlmostEqual(stats["sold_rate_second_hand"], 9 / 21, places=3)
        self.assertEqual(stats["price_distribution"]["count"], 21)
        self.assertIsNotNone(stats["price_distribution"]["median"])
        self.assertGreater(stats["graph"]["entities"], 100)

    def test_csv_and_markdown_export(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = self.svc.export_items_csv(Path(td) / "items.csv")
            md_path = self.svc.export_items_markdown(Path(td) / "items.md")
            csv_text = Path(csv_path).read_text(encoding="utf-8-sig")
            md_text = Path(md_path).read_text(encoding="utf-8")
        self.assertIn("item_id,title,category", csv_text)
        self.assertIn("高等数学上册", csv_text)
        self.assertIn("| 条目 | 类别 |", md_text)
        self.assertEqual(len(md_text.strip().splitlines()), 37)


if __name__ == "__main__":
    unittest.main()
