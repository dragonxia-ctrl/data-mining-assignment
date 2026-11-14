# -*- coding: utf-8 -*-
"""LLM 客户端与基线解析（不发起网络请求）。"""
from __future__ import annotations

import unittest

from src.llm import LLMClient, LLMBaseline, extract_json
from eval.run_llm_baseline import _coerce_formula, _coerce_page, _coerce_unit, _coerce_value, _llm_response


class TestLLMUtils(unittest.TestCase):
    def test_extract_json_plain(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_extract_json_fence(self):
        text = '```json\n{"response_type":"answer","value":1.5}\n```'
        self.assertEqual(extract_json(text)["value"], 1.5)

    def test_extract_json_with_prefix(self):
        text = '说明：\n{"a":{"b":2}}\n结束'
        self.assertEqual(extract_json(text), {"a": {"b": 2}})

    def test_extract_json_invalid(self):
        self.assertIsNone(extract_json("not json"))
        self.assertIsNone(extract_json(""))

    def test_client_unavailable(self):
        client = LLMClient(base_url="http://x", api_key="x", model="m")
        client.api_key = ""
        client.model = ""
        self.assertFalse(client.available())
        self.assertFalse(LLMBaseline(client).answer("x").get("ok"))

    def test_client_anthropic_detection(self):
        client = LLMClient(base_url="https://api.deepseek.com/anthropic", api_key="x", model="m")
        self.assertTrue(client._is_anthropic())
        client = LLMClient(base_url="https://api.example.com/v1", api_key="x", model="m",
                           provider="openai-compatible")
        self.assertFalse(client._is_anthropic())

    def test_coerce_value(self):
        self.assertEqual(_coerce_value("0.008"), 0.008)
        self.assertAlmostEqual(_coerce_value("1/125"), 0.008)
        self.assertEqual(_coerce_value("12.5 EV"), 12.5)
        self.assertIsNone(_coerce_value(None))

    def test_coerce_page(self):
        self.assertEqual(_coerce_page(3), 3)
        self.assertEqual(_coerce_page("第 16 页"), 16)
        self.assertIsNone(_coerce_page(None))

    def test_coerce_unit(self):
        self.assertEqual(_coerce_unit("f/8"), "f-number")
        self.assertEqual(_coerce_unit("档"), "EV")
        self.assertEqual(_coerce_unit("毫米"), "mm")

    def test_coerce_formula(self):
        from src.extract import load_formulas
        cards = {c["id"]: c for c in load_formulas()}
        self.assertEqual(_coerce_formula("EV100", cards), "ev100")
        self.assertEqual(_coerce_formula("ev100", cards), "ev100")
        self.assertIsNone(_coerce_formula("nope", cards))

    def test_llm_response_mapping(self):
        from src.extract import load_formulas
        cards = {c["id"]: c for c in load_formulas()}
        r = _llm_response({"response_type": "answer", "formula_id": "EV100",
                           "value": "12.97", "unit": "EV", "page": 3}, "raw", cards)
        self.assertEqual(r["response_type"], "answer")
        self.assertEqual(r["formula_id"], "ev100")
        self.assertAlmostEqual(r["result_value"], 12.97)
        self.assertEqual(r["source_pages"], [3])

    def test_llm_response_unparsed(self):
        r = _llm_response(None, "raw", {})
        self.assertEqual(r["response_type"], "error")
        self.assertIsNone(r["result_value"])


if __name__ == "__main__":
    unittest.main()
