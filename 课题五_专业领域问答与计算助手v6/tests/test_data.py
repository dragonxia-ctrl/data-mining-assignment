# -*- coding: utf-8 -*-
"""数据一致性：公式卡、页码、引文、示例、来源元数据。

这是“资料与公式卡同步”的回归测试；如果修改了汇编正文而忘了同步
`source.quote`，这里会失败。
"""
from __future__ import annotations

import json
import unittest

from src.calc import evaluate_card
from src.config import MANUAL_PATH, SOURCES_PATH
from src.extract import load_formulas, split_manual_pages, validate_against_manual


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = load_formulas()
        cls.by_id = {c["id"]: c for c in cls.cards}
        cls.manual = MANUAL_PATH.read_text(encoding="utf-8")
        cls.pages = split_manual_pages(cls.manual)

    def test_counts(self):
        """32 张公式卡、30 页且页码连续。"""
        self.assertEqual(len(self.cards), 32)
        self.assertEqual(len(self.pages), 30)
        self.assertEqual(sorted(self.pages), list(range(1, 31)))

    def test_all_required_fields(self):
        """每张卡都必须有展示式、变量、条件、来源 URL 与修订号。"""
        required = {"id", "name", "category", "display", "expression", "output_symbol",
                    "variables", "conditions", "source", "example", "keywords", "aliases"}
        for card in self.cards:
            with self.subTest(formula=card["id"]):
                self.assertTrue(required.issubset(card.keys()))
                self.assertTrue(card["display"])
                self.assertTrue(card["variables"])
                self.assertTrue(card["conditions"])
                self.assertTrue(card["source"]["url"])
                self.assertTrue(card["source"]["revision"])

    def test_quotes_in_corresponding_pages(self):
        """每张卡的引文必须在其声明的页码逐字出现。"""
        validate_against_manual(self.cards, MANUAL_PATH)
        for card in self.cards:
            with self.subTest(formula=card["id"]):
                page = int(card["source"]["page"])
                self.assertIn(card["source"]["quote"], self.pages[page])

    def test_examples(self):
        """每张卡的示例输出都能由求值器复现。"""
        for card in self.cards:
            with self.subTest(formula=card["id"]):
                result = evaluate_card(card, card["example"]["inputs"], self.by_id)
                expected = card["example"]["output"]["value"]
                self.assertAlmostEqual(result["output"]["value"], expected,
                                       delta=max(1e-9, abs(expected) * 1e-9))

    def test_dependencies_valid(self):
        """depends_on 指向的公式与 input_map 符号都必须存在。"""
        for card in self.cards:
            for symbol, dep in (card.get("depends_on") or {}).items():
                with self.subTest(formula=card["id"], symbol=symbol):
                    self.assertIn(dep["formula_id"], self.by_id)
                    for key, value in dep["input_map"].items():
                        self.assertIn(key, {v["symbol"] for v in self.by_id[dep["formula_id"]]["variables"]})
                        self.assertIn(value, {v["symbol"] for v in card["variables"]})

    def test_sources_metadata(self):
        """来源元数据版本、数量、URL 与修订号。"""
        data = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["version"], "2.0")
        self.assertGreaterEqual(len(data["sources"]), 20)
        ids = {s["id"] for s in data["sources"]}
        self.assertIn("wiki-ev", ids)
        self.assertIn("wiki-hyperfocal", ids)
        for s in data["sources"]:
            self.assertTrue(s["url"].startswith("https://en.wikipedia.org/"))
            self.assertTrue(s["revision"])

    def test_categories(self):
        """公式类别集合固定为 8 类。"""
        cats = {c["category"] for c in self.cards}
        self.assertEqual(cats, {"曝光", "滤镜", "闪光", "拍摄", "景深", "微距", "画幅", "衍射"})

    def test_manual_not_synthetic(self):
        """汇编不应残留“合成示例”字样，并应包含第 30 页。"""
        self.assertNotIn("合成示例", self.manual)
        self.assertIn("第 30 页", self.manual)


if __name__ == "__main__":
    unittest.main()
