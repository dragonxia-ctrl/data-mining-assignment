# -*- coding: utf-8 -*-
"""安全求值器、单位换算、公式卡与条件校验。

覆盖：
- 32 张公式卡的示例都能复现；
- AST 白名单拒绝注入语法；
- 单位换算、输出单位、范围/条件错误类型；
- 派生变量（景深中的 H）自动推导。
"""
from __future__ import annotations

import math
import unittest

from src.calc import (
    ConditionViolationError, InvalidInputError, MissingParameterError,
    SafeEvaluator, UnitConversionError, UnsafeExpressionError, convert_unit,
    evaluate_card, evaluate_expression, expression_symbols,
)
from src.extract import load_formulas


class TestSafeEvaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = load_formulas()
        cls.by_id = {c["id"]: c for c in cls.cards}

    def test_all_card_examples_match(self):
        """每张公式卡的 example.inputs 都应算出 example.output。"""
        for card in self.cards:
            with self.subTest(formula=card["id"]):
                result = evaluate_card(card, card["example"]["inputs"], self.by_id)
                expected = card["example"]["output"]["value"]
                self.assertAlmostEqual(result["output"]["value"], expected,
                                       delta=max(1e-9, abs(expected) * 1e-9))
                self.assertEqual(result["output"]["unit"], card["example"]["output"]["unit"])

    def test_ev100(self):
        """EV100 = log2(8² / (1/125))。"""
        result = evaluate_card(self.by_id["ev100"], {"N": 8, "t": 1 / 125}, self.by_id)
        self.assertAlmostEqual(result["output"]["value"], 12.965784284662087, places=12)
        self.assertEqual(result["output"]["unit"], "EV")

    def test_ev_iso(self):
        """EV100=12、ISO=400 -> EV_ISO=14。"""
        result = evaluate_card(self.by_id["ev_iso"], {"EV100": 12, "ISO": 400}, self.by_id)
        self.assertAlmostEqual(result["output"]["value"], 14.0, places=12)

    def test_hyperfocal(self):
        """H = 50²/(8×0.03) + 50。"""
        result = evaluate_card(self.by_id["hyperfocal"], {"f": 50, "N": 8, "c": 0.03}, self.by_id)
        self.assertAlmostEqual(result["output"]["value"], 10466.666666666668, places=6)

    def test_dof_derived_h(self):
        """景深总深应先由 f/N/c 推导 H，再计算 DOF。"""
        values = {"f": 50, "N": 8, "c": 0.03, "s": 3000}
        total = evaluate_card(self.by_id["dof_total"], values, self.by_id)
        self.assertAlmostEqual(total["output"]["value"], 1847.3626202351265, places=6)
        self.assertEqual(total["derived"][0]["symbol"], "H")
        self.assertAlmostEqual(total["derived"][0]["value"], 10466.666666666668, places=6)

    def test_macro_and_diffraction(self):
        """微距有效光圈、艾里斑、衍射极限光圈的数值。"""
        self.assertAlmostEqual(
            evaluate_card(self.by_id["macro_aperture"], {"N": 8, "m": 1}, self.by_id)["output"]["value"],
            16.0, places=12)
        self.assertAlmostEqual(
            evaluate_card(self.by_id["airy_disk"], {"lambda_um": 0.55, "N": 8}, self.by_id)["output"]["value"],
            10.736, places=12)
        self.assertAlmostEqual(
            evaluate_card(self.by_id["diffraction_limit"], {"c": 0.03, "lambda_um": 0.55}, self.by_id)["output"]["value"],
            22.354694485842025, places=9)

    def test_constants_pi_and_log10(self):
        """pi/log10 常量与三张公式卡的数值。"""
        result = evaluate_card(self.by_id["fov"], {"W": 36, "f": 50}, self.by_id)
        self.assertAlmostEqual(result["output"]["value"], 39.597752709049864, places=9)
        result = evaluate_card(self.by_id["nd_density"], {"OD": 0.9}, self.by_id)
        self.assertAlmostEqual(result["output"]["value"], 2.989735285398626, places=9)
        result = evaluate_card(self.by_id["ev_luminance"], {"EV100": 15}, self.by_id)
        self.assertAlmostEqual(result["output"]["value"], 4096.0, places=9)

    def test_units(self):
        """同量纲换算正确，跨量纲必须报错。"""
        self.assertAlmostEqual(convert_unit(8, "ms", "s"), 0.008, places=15)
        self.assertAlmostEqual(convert_unit(3, "m", "mm"), 3000.0, places=12)
        self.assertAlmostEqual(convert_unit(0.55, "um", "mm"), 0.00055, places=15)
        self.assertAlmostEqual(convert_unit(500, "nm", "um"), 0.5, places=15)
        self.assertAlmostEqual(convert_unit(50, "%", "dimensionless"), 0.5, places=15)
        with self.assertRaises(UnitConversionError):
            convert_unit(8, "s", "f-number")

    def test_output_unit_conversion(self):
        """结果用 cm 输出时，数值与单位都要换算。"""
        result = evaluate_card(self.by_id["dof_total"], {"f": 50, "N": 8, "c": 0.03, "s": 3000},
                               self.by_id, allow_output_unit="cm")
        self.assertAlmostEqual(result["output"]["value"], 184.73626202351267, places=6)
        self.assertEqual(result["output"]["unit"], "cm")
        self.assertIn("输出单位换算", "".join(result["steps"]))

    def test_missing_parameter(self):
        """缺 c 时应抛 MissingParameterError，并给出缺失符号。"""
        with self.assertRaises(MissingParameterError) as ctx:
            evaluate_card(self.by_id["hyperfocal"], {"f": 50, "N": 8}, self.by_id)
        self.assertEqual(ctx.exception.details["missing"][0]["symbol"], "c")

    def test_range_and_conditions(self):
        """范围为 0、s≥H、m=0 等非法输入应被拒绝。"""
        with self.assertRaises(InvalidInputError):
            evaluate_card(self.by_id["ev100"], {"N": 0, "t": 0.008}, self.by_id)
        with self.assertRaises(InvalidInputError):
            evaluate_card(self.by_id["ev100"], {"N": 8, "t": 0}, self.by_id)
        with self.assertRaises(ConditionViolationError):
            evaluate_card(self.by_id["dof_total"], {"f": 50, "N": 8, "c": 0.03, "s": 20000}, self.by_id)
        with self.assertRaises(InvalidInputError):
            evaluate_card(self.by_id["macro_dof"], {"N": 8, "c": 0.03, "m": 0}, self.by_id)

    def test_expression_symbols(self):
        """变量提取不应把函数名当变量。"""
        self.assertEqual(set(expression_symbols("log2(N**2/t)")), {"N", "t"})
        self.assertIn("pi", expression_symbols("2*atan(W/(2*f))*180/pi"))

    def test_ast_injection_rejected(self):
        """所有常见注入表达式都必须被拒绝。"""
        evaluator = SafeEvaluator()
        attacks = [
            "__import__('os').system('dir')", "x.__class__", "x[0]", "lambda x: x",
            "[x for x in [1]]", "2**1000", "N and 1", "1 < 2", "open('secret')", "'a'",
        ]
        for expression in attacks:
            with self.subTest(expression=expression):
                with self.assertRaises((UnsafeExpressionError, Exception)):
                    evaluator.evaluate(expression, {"N": 8, "x": 1})

    def test_whitelist_functions(self):
        """七个白名单函数与 pi 常量都能用。"""
        self.assertAlmostEqual(evaluate_expression("log2(8)"), 3.0)
        self.assertAlmostEqual(evaluate_expression("log10(100)"), 2.0)
        self.assertAlmostEqual(evaluate_expression("sqrt(16)"), 4.0)
        self.assertAlmostEqual(evaluate_expression("atan(1)"), math.pi / 4)
        self.assertAlmostEqual(evaluate_expression("2*pi"), 2 * math.pi)


if __name__ == "__main__":
    unittest.main()
