# -*- coding: utf-8 -*-
"""答案自校验：重算、页码、引文、拒答与结构。"""
from __future__ import annotations

import copy
import unittest

from src.services import AssistantService
from src.verify import ManualVerifier, verify_response


class TestVerify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = AssistantService()
        cls.verifier = ManualVerifier()

    def test_quote_in_page(self):
        self.assertTrue(self.verifier.quote_in_page(3, "EV = log₂(N² / t)"))
        self.assertFalse(self.verifier.quote_in_page(3, "不存在的引文"))

    def test_answer_ok(self):
        r = self.service.answer("使用 N=8、t=1/125 s，求 EV100。")
        self.assertTrue(r["verification"]["ok"])
        self.assertIn("重算一致", "；".join(r["verification"]["checks"]))

    def test_tampered_value_fails(self):
        r = self.service.answer("使用 N=8、t=1/125 s，求 EV100。")
        tampered = copy.deepcopy(r)
        tampered["calculation"]["output"]["value"] = 99.0
        tampered["calculation"]["output"]["raw_value"] = 99.0
        v = verify_response(tampered, self.service.by_id, self.verifier)
        self.assertFalse(v["ok"])

    def test_refusal_with_page_fails(self):
        r = self.service.answer("如何用 Photoshop 给人像磨皮？")
        self.assertTrue(r["verification"]["ok"])
        tampered = copy.deepcopy(r)
        tampered["source_pages"] = [3]
        v = verify_response(tampered, self.service.by_id, self.verifier)
        self.assertFalse(v["ok"])

    def test_missing_response(self):
        r = self.service.answer("f=50 mm、光圈 f/8，求超焦距 H。")
        self.assertTrue(r["verification"]["ok"])
        tampered = copy.deepcopy(r)
        tampered["missing"] = []
        v = verify_response(tampered, self.service.by_id, self.verifier)
        self.assertFalse(v["ok"])

    def test_formula_response(self):
        r = self.service.answer("超焦距的公式是什么？")
        self.assertTrue(r["verification"]["ok"])

    def test_concept_response(self):
        r = self.service.answer("什么是超焦距？")
        self.assertTrue(r["verification"]["ok"])

    def test_invalid_response(self):
        r = self.service.answer("N=0、t=1/125 s，求 EV100。")
        self.assertTrue(r["verification"]["ok"])


if __name__ == "__main__":
    unittest.main()
