# -*- coding: utf-8 -*-
"""业务层硬约束、软打分、MMR、理由、点单与反馈学习测试。"""
from __future__ import annotations

import unittest

from support import make_service
from src.services import ConstraintResolver, SoftScorer, parse_query_constraints


class TestHardConstraints(unittest.TestCase):
    def setUp(self):
        self.service = make_service(self._testMethodName)

    def test_default_preferences_are_safe(self):
        prefs = self.service.get_preferences()
        self.assertEqual(prefs["allergens"], ["花生"])
        self.assertEqual(prefs["avoid_ingredients"], ["香菜"])
        self.assertEqual(prefs["spicy_tolerance"], 1)
        self.assertEqual(prefs["budget"], 15.0)
        self.assertFalse(prefs["allow_unknown_allergens"])

    def test_recommendations_never_contain_allergen_or_avoid(self):
        data = self.service.recommend("想吃点清淡的，15 块以内", count=3)
        self.assertTrue(data["ok"])
        self.assertEqual(len(data["recommendations"]), 3)
        for rec in data["recommendations"]:
            evidence = rec["safety_evidence"]
            self.assertTrue(evidence["graph_verified"])
            self.assertNotIn("花生", evidence["allergens"])
            self.assertFalse(any("花生" in ing for ing in evidence["ingredients"]))
            self.assertFalse(any("香菜" in ing for ing in evidence["ingredients"]))
            self.assertLessEqual(rec["price"], 15.0 + 1e-9)
            self.assertLessEqual(rec["spicy"], 1)

    def test_peanut_cilantro_and_unknown_statistics(self):
        data = self.service.recommend("", count=3)
        excluded = data["excluded_summary"]
        self.assertGreaterEqual(excluded["allergen_conflict"], 6)
        self.assertGreaterEqual(excluded["avoid_conflict"], 5)
        self.assertEqual(excluded["unknown_allergen"], 2)
        rec_ids = {r["dish_id"] for r in data["recommendations"]}
        self.assertNotIn("D22", rec_ids)
        self.assertNotIn("D04", rec_ids)
        self.assertNotIn("D05", rec_ids)
        self.assertNotIn("D36", rec_ids)
        self.assertNotIn("D37", rec_ids)
        self.assertTrue(any("未知" in note and "人工确认" in note for note in data["notes"]))

    def test_unknown_allergen_excluded_by_default(self):
        constraints = ConstraintResolver(self.service.preferences).resolve("", None)
        candidates, summary, notes = self.service.filter.apply(constraints)
        ids = {c["dish"]["id"] for c in candidates}
        self.assertNotIn("D36", ids)
        self.assertNotIn("D37", ids)
        self.assertEqual(summary["unknown_allergen"], 2)
        self.assertIn("D36", self.service.explain_dish("D36")["dish_id"])
        self.assertFalse(self.service.explain_dish("D36")["eligible_for_safe_recommendation"])
        allowed = ConstraintResolver(self.service.preferences).resolve(
            "", {"allow_unknown_allergens": True},
        )
        candidates2, _, _ = self.service.filter.apply(allowed)
        self.assertIn("D36", {c["dish"]["id"] for c in candidates2})

    def test_budget_boundary_is_inclusive(self):
        constraints = ConstraintResolver(self.service.preferences).resolve("", {"budget": 15.0})
        candidates, summary, _ = self.service.filter.apply(constraints)
        ids = {c["dish"]["id"] for c in candidates}
        self.assertIn("D23", ids, "价格恰为 15 元的玉米排骨汤应保留")
        self.assertTrue(all(float(c["dish"]["price"]) <= 15.0 + 1e-9 for c in candidates))
        self.assertNotIn("D22", ids)
        self.assertGreater(summary["over_budget"], 0)

    def test_spice_tolerance_filters_hot_dishes(self):
        constraints = ConstraintResolver(self.service.preferences).resolve("", {"spicy_tolerance": 0})
        candidates, summary, _ = self.service.filter.apply(constraints)
        self.assertTrue(candidates)
        self.assertTrue(all(int(c["dish"]["spicy"]) == 0 for c in candidates))
        self.assertNotIn("D04", {c["dish"]["id"] for c in candidates})
        self.assertGreater(summary["too_spicy"], 0)

    def test_avoid_cilantro_uses_graph_ingredients(self):
        constraints = ConstraintResolver(self.service.preferences).resolve(
            "", {"avoid_ingredients": ["香菜"]},
        )
        candidates, summary, _ = self.service.filter.apply(constraints)
        self.assertTrue(candidates)
        for candidate in candidates:
            self.assertFalse(any("香菜" in ing for ing in candidate["safety"]["ingredients"]))
        self.assertNotIn("D05", {c["dish"]["id"] for c in candidates})
        self.assertGreater(summary["avoid_conflict"], 0)

    def test_query_parser_extracts_constraints(self):
        parsed = parse_query_constraints("预算10元，不要辣，花生过敏，不吃香菜，想吃清淡的")
        self.assertEqual(parsed["budget"], 10.0)
        self.assertEqual(parsed["spicy_tolerance"], 0)
        self.assertIn("花生", parsed["allergens"])
        self.assertIn("香菜", parsed["avoid_ingredients"])
        self.assertIn("清淡", parsed["goals"])

    def test_no_result_does_not_relax_constraints(self):
        data = self.service.recommend("", count=3, overrides={"budget": 1.0})
        self.assertTrue(data["ok"])
        self.assertTrue(data["no_result"])
        self.assertEqual(data["recommendations"], [])
        self.assertIn("不会自动放宽", data["message"])
        self.assertEqual(data["constraints"]["allergens"], ["花生"])
        self.assertEqual(data["constraints"]["avoid_ingredients"], ["香菜"])


class TestScoringAndFeedback(unittest.TestCase):
    def setUp(self):
        self.service = make_service(self._testMethodName)

    def test_reasons_cite_actual_values(self):
        data = self.service.recommend("想吃点清淡的，15 块以内", count=3)
        for rec in data["recommendations"]:
            text = "\n".join(rec["reasons"])
            self.assertIn(f"¥{rec['price']:.1f}", text)
            self.assertIn(f"预算 ¥{data['constraints']['budget']:.1f}", text)
            self.assertIn(f"综合得分 {rec['score']:.3f}", text)
            self.assertIn(f"{len(rec['safety_evidence']['ingredients'])} 种配料", text)
            self.assertIn(rec["venue_name"], text)
            self.assertIn("Semantica", text)
            self.assertGreaterEqual(rec["score_breakdown"]["taste"], 0.0)
            self.assertLessEqual(rec["score_breakdown"]["taste"], 1.0)

    def test_mmr_selects_diverse_venues(self):
        data = self.service.recommend("", count=3)
        recs = data["recommendations"]
        self.assertEqual(len(recs), 3)
        self.assertGreaterEqual(len({r["venue_id"] for r in recs}), 2)
        self.assertLessEqual(data["diversity"]["max_pairwise_similarity"], 1.0)
        self.assertEqual(data["diversity"]["unique_venues"], len({r["venue_id"] for r in recs}))
        for rec in recs:
            self.assertGreaterEqual(rec["score"], 0.0)
            self.assertLessEqual(rec["score"], 1.0)

    def test_configurable_soft_scoring_weights(self):
        scorer = SoftScorer({
            "taste": 2.0, "price": 1.0, "bayesian": 1.0,
            "nutrition": 1.0, "freshness": 1.0, "feedback": 1.0,
        })
        self.assertAlmostEqual(sum(scorer.weights.values()), 1.0, places=6)
        self.assertGreater(scorer.weights["taste"], scorer.weights["price"])

    def test_blacklist_after_low_ratings_and_venue_removed(self):
        venue_id = "V2"
        dish_ids = self.service.dish_ids_for_venue(venue_id)
        self.assertGreaterEqual(len(dish_ids), 2)
        first = self.service.rate_dish(dish_ids[0], 1, "测试一星", sync_graph=False)
        self.assertFalse(first["feedback"]["blacklisted"])
        second = self.service.rate_dish(dish_ids[1], 1, "测试一星", sync_graph=False)
        self.assertTrue(second["feedback"]["newly_blacklisted"])
        self.assertTrue(second["feedback"]["blacklisted"])
        self.assertEqual(second["feedback"]["recent_low_count"], 2)
        data = self.service.recommend("", count=3)
        self.assertNotIn(venue_id, {r["venue_id"] for r in data["recommendations"]})
        self.assertGreaterEqual(data["excluded_summary"]["blacklisted_venue"], 1)
        self.assertTrue(any("黑名单" in note for note in data["notes"]))
        self.assertEqual(self.service.get_preferences()["allergens"], ["花生"])

    def test_feedback_never_removes_allergens_or_avoid(self):
        self.service.rate_venue("V3", 1, "测试差评", sync_graph=False)
        updated = self.service.update_preferences({
            "allergens": ["芝麻"], "avoid_ingredients": ["牛奶"],
            "budget": 20.0, "spicy_tolerance": 2,
        })
        self.assertIn("花生", updated["allergens"])
        self.assertIn("芝麻", updated["allergens"])
        self.assertIn("香菜", updated["avoid_ingredients"])
        self.assertIn("牛奶", updated["avoid_ingredients"])
        after_empty = self.service.update_preferences({"allergens": []})
        self.assertIn("花生", after_empty["allergens"])
        self.assertIn("芝麻", after_empty["allergens"])

    def test_order_slip_blocks_allergen_and_unknown(self):
        with self.assertRaises(ValueError):
            self.service.make_order_slip(["D04"])
        with self.assertRaises(ValueError):
            self.service.make_order_slip(["D36"])
        with self.assertRaises(ValueError):
            self.service.make_order_slip(["D05"])

    def test_order_slip_totals_and_notes(self):
        data = self.service.recommend("", count=3)
        safe_ids = [r["dish_id"] for r in data["recommendations"][:2]]
        slip = self.service.make_order_slip(dish_ids=safe_ids, note="少盐")
        self.assertGreater(len(slip["items"]), 0)
        self.assertAlmostEqual(
            slip["total"], round(slip["food_total"] + slip["delivery_fee_total"], 2), places=2,
        )
        self.assertIn("少盐", slip["notes"])
        self.assertTrue(any("花生" in note and "香菜" in note for note in slip["notes"]))
        self.assertEqual(slip["preferences_snapshot"]["allergens"], ["花生"])


if __name__ == "__main__":
    unittest.main()
