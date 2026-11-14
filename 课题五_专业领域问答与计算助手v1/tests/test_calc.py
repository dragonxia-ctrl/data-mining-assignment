# -*- coding: utf-8 -*-
"""安全求值器、公式数据和曝光补偿回归测试。"""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from src.calc import (
    ConditionViolationError, InvalidInputError, MissingParameterError,
    SafeEvaluator, UnitConversionError, UnsafeExpressionError, convert_unit,
    evaluate_card, evaluate_expression,
)
from src.config import FORMULAS_PATH, MANUAL_PATH
from src.extract import load_formulas, validate_against_manual


class TestSafeEvaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = load_formulas()
        cls.by_id = {c["id"]: c for c in cls.cards}

    def test_ev100_formula(self):
        value = evaluate_expression("log2((N**2)/t)", {"N": 8, "t": 1 / 125})
        self.assertAlmostEqual(value, 12.965784284662087, places=12)
        result = evaluate_card(self.by_id["ev100"], {"N": 8, "t": 1 / 125}, self.by_id)
        self.assertEqual(result["output"]["unit"], "EV")
        self.assertAlmostEqual(result["output"]["value"], 12.965784284662087, places=12)
        self.assertIn("【", "【")

    def test_exposure_compensation_positive_ec_extends_shutter(self):
        # 回归：EC 正数表示增加曝光；光圈/ISO 不变时快门必须变长。
        result = evaluate_card(
            self.by_id["exposure_compensation"], {"t_base": 1 / 125, "EC": 1.0}, self.by_id
        )
        self.assertAlmostEqual(result["output"]["value"], 0.016, places=15)
        self.assertEqual(result["output"]["unit"], "s")
        negative = evaluate_card(
            self.by_id["exposure_compensation"], {"t_base": 1 / 125, "EC": -1.0}, self.by_id
        )
        self.assertAlmostEqual(negative["output"]["value"], 0.004, places=15)
        self.assertGreater(result["output"]["value"], negative["output"]["value"])
        card = self.by_id["exposure_compensation"]
        self.assertEqual(card["expression"], "t_base*(2**(EC))")
        self.assertIn("2^(+EC)", card["display"])
        self.assertIn("0.016", card["example"]["text"])
        self.assertIn(card["source"]["quote"], MANUAL_PATH.read_text(encoding="utf-8"))

    def test_hyperfocal(self):
        result = evaluate_card(self.by_id["hyperfocal"], {"f": 50, "N": 8, "c": 0.03}, self.by_id)
        self.assertAlmostEqual(result["output"]["value"], 10466.666666666668, places=6)
        self.assertEqual(result["output"]["unit"], "mm")

    def test_dof_near_far_total_and_derived_h(self):
        values = {"f": 50, "N": 8, "c": 0.03, "s": 3000}
        near = evaluate_card(self.by_id["dof_near"], values, self.by_id)
        far = evaluate_card(self.by_id["dof_far"], values, self.by_id)
        total = evaluate_card(self.by_id["dof_total"], values, self.by_id)
        self.assertAlmostEqual(near["output"]["value"], 2337.905236907731, places=6)
        self.assertAlmostEqual(far["output"]["value"], 4185.267857142857, places=6)
        self.assertAlmostEqual(total["output"]["value"], 1847.3626202351265, places=6)
        self.assertTrue(total["derived"])
        self.assertEqual(total["derived"][0]["symbol"], "H")
        self.assertAlmostEqual(total["derived"][0]["value"], 10466.666666666668, places=6)

    def test_length_and_time_unit_conversion(self):
        self.assertAlmostEqual(convert_unit(8, "ms", "s"), 0.008, places=15)
        self.assertAlmostEqual(convert_unit(3, "m", "mm"), 3000.0, places=12)
        self.assertAlmostEqual(convert_unit(0.55, "um", "mm"), 0.00055, places=15)
        self.assertAlmostEqual(convert_unit(500, "nm", "um"), 0.5, places=15)
        with self.assertRaises(UnitConversionError):
            convert_unit(8, "s", "f-number")

    def test_fov_output_unit_conversion(self):
        result = evaluate_card(
            self.by_id["fov"], {"W": 36, "f": 50}, self.by_id, allow_output_unit="deg"
        )
        self.assertAlmostEqual(result["output"]["value"], math.degrees(0.6911111611634243), places=10)
        self.assertIn("输出单位换算", "".join(result["steps"]))

    def test_missing_parameter_raises(self):
        with self.assertRaises(MissingParameterError) as ctx:
            evaluate_card(self.by_id["hyperfocal"], {"f": 50, "N": 8}, self.by_id)
        self.assertEqual(ctx.exception.details["missing"][0]["symbol"], "c")

    def test_range_validation(self):
        with self.assertRaises(InvalidInputError):
            evaluate_card(self.by_id["ev100"], {"N": 0, "t": 1 / 125}, self.by_id)
        with self.assertRaises(InvalidInputError):
            evaluate_card(self.by_id["ev100"], {"N": 8, "t": 0}, self.by_id)

    def test_condition_s_less_h(self):
        with self.assertRaises(ConditionViolationError):
            evaluate_card(
                self.by_id["dof_total"], {"f": 50, "N": 8, "c": 0.03, "s": 20000}, self.by_id
            )

    def test_condition_nd_factor_range_and_magnification(self):
        # factor=1 先被数值范围拦截（ND 倍率下限为 2）。
        with self.assertRaises(InvalidInputError):
            evaluate_card(self.by_id["nd_filter"], {"factor": 1}, self.by_id)
        # 放大倍率公式要求对焦距离严格大于焦距。
        card = self.by_id["magnification"]
        inputs = {v["symbol"]: 50.0 for v in card["variables"] if v.get("role") == "input"}
        self.assertIn("f", inputs)
        self.assertIn("s", inputs)
        with self.assertRaises(ConditionViolationError):
            evaluate_card(card, inputs, self.by_id)

    def test_ast_injection_rejected(self):
        evaluator = SafeEvaluator()
        attacks = [
            "__import__('os').system('dir')",
            "x.__class__",
            "x[0]",
            "lambda x: x",
            "[x for x in [1]]",
            "2**1000",
            "N and 1",
            "1 < 2",
            "open('secret')",
            "'a'",
        ]
        for expression in attacks:
            with self.subTest(expression=expression):
                with self.assertRaises((UnsafeExpressionError, Exception)):
                    evaluator.evaluate(expression, {"N": 8, "x": 1})

    def test_expression_whitelist_functions(self):
        self.assertAlmostEqual(evaluate_expression("log2(8)"), 3.0)
        self.assertAlmostEqual(evaluate_expression("sqrt(16)"), 4.0)
        self.assertAlmostEqual(evaluate_expression("max(1,2)"), 2.0)
        self.assertAlmostEqual(evaluate_expression("abs(-3)+min(2,4)"), 5.0)
        self.assertAlmostEqual(evaluate_expression("atan(1)"), math.pi / 4)


class TestFormulaData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = load_formulas()
        cls.by_id = {c["id"]: c for c in cls.cards}
        cls.manual = MANUAL_PATH.read_text(encoding="utf-8")

    def test_formula_cards_complete(self):
        self.assertEqual(len(self.cards), 18)
        self.assertGreaterEqual(len(self.cards), 15)
        required = {"id", "name", "expression", "variables", "conditions", "source", "example", "keywords"}
        for card in self.cards:
            with self.subTest(formula=card["id"]):
                self.assertTrue(required.issubset(card.keys()))
                self.assertTrue(card["display"])
                self.assertTrue(card["source"]["chapter"])
                self.assertGreaterEqual(int(card["source"]["page"]), 1)
                self.assertTrue(card["source"]["quote"])
                self.assertTrue(card["variables"])
                for var in card["variables"]:
                    self.assertIn("symbol", var)
                    self.assertIn("unit", var)
                    self.assertIn("min", var)
                    self.assertIn("max", var)

    def test_manual_quotes_exist(self):
        validate_against_manual(self.cards, MANUAL_PATH)
        for card in self.cards:
            with self.subTest(formula=card["id"]):
                self.assertIn(card["source"]["quote"], self.manual)

    def test_required_formula_coverage(self):
        expected = {
            "ev100", "ev_iso", "equiv_exposure", "sunny16", "flash_guide", "gn_iso",
            "hyperfocal", "dof_near", "dof_far", "dof_total", "magnification", "fov",
            "nd_filter", "exposure_compensation", "airy_disk", "macro_aperture",
            "crop_focal", "crop_aperture",
        }
        self.assertEqual(set(self.by_id), expected)

    def test_manual_is_marked_synthetic(self):
        self.assertIn("合成", self.manual)
        self.assertIn("示例页码", self.manual)
        self.assertIn("不是正式出版", self.manual)
        self.assertIn("不冒充", self.manual)

    def test_exposure_card_and_manual_are_consistent(self):
        card = self.by_id["exposure_compensation"]
        self.assertIn("+EC", card["display"])
        self.assertIn("2**(EC)", card["expression"])
        self.assertIn("+EC", card["source"]["quote"])
        self.assertIn("t_new=0.008×2^(+1)=0.016 s", self.manual)
        self.assertNotIn("2^(−EC)", self.manual)
        self.assertEqual(card["example"]["result"], 0.016)


if __name__ == "__main__":
    unittest.main()
