# -*- coding: utf-8 -*-
"""跨公式求解器：前向、反解、链式、缺参数与条件。"""
from __future__ import annotations

import unittest

from src.extract import load_formulas
from src.solver import FormulaSolver


class TestSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = load_formulas()
        cls.solver = FormulaSolver(cls.cards)

    def test_forward_hyperfocal(self):
        result = self.solver.solve("H", {"f": 50, "N": 8, "c": 0.03})
        self.assertTrue(result.ok)
        self.assertAlmostEqual(result.value, 10466.666666666668, places=6)
        self.assertEqual(result.unit, "mm")
        self.assertEqual(result.steps[0].formula_id, "hyperfocal")

    def test_inverse_ev100_shutter(self):
        result = self.solver.solve("t", {"EV100": 12, "N": 8})
        self.assertTrue(result.ok)
        self.assertAlmostEqual(result.value, 64 / 2 ** 12, places=9)
        self.assertEqual(result.steps[0].kind, "inverse")

    def test_chain_ev_iso_to_shutter(self):
        result = self.solver.solve("t", {"EV_ISO": 14, "ISO": 400, "N": 8},
                                   preferred_formula="ev_iso")
        self.assertTrue(result.ok)
        self.assertAlmostEqual(result.value, 0.015625, places=6)
        self.assertEqual([s.formula_id for s in result.steps], ["ev_iso", "ev100"])
        self.assertTrue(any(s.kind == "inverse" for s in result.steps))

    def test_inverse_dof_distance(self):
        result = self.solver.solve("s", {"DOF": 1847.3626202351265, "f": 50, "N": 8, "c": 0.03})
        self.assertTrue(result.ok)
        self.assertAlmostEqual(result.value, 3000.0, delta=0.5)

    def test_inverse_nd_factor(self):
        result = self.solver.solve("factor", {"stops": 3})
        self.assertTrue(result.ok)
        self.assertAlmostEqual(result.value, 8.0, places=3)
        self.assertEqual(result.steps[0].formula_id, "nd_filter")

    def test_inverse_exposure_compensation(self):
        result = self.solver.solve("EC", {"t_new": 0.016, "t_base": 0.008})
        self.assertTrue(result.ok)
        self.assertAlmostEqual(result.value, 1.0, places=4)

    def test_missing_parameter(self):
        result = self.solver.solve("H", {"f": 50, "N": 8})
        self.assertFalse(result.ok)
        self.assertIn("c", [m["symbol"] for m in result.missing])

    def test_invalid_condition_no_result(self):
        result = self.solver.solve("DOF", {"f": 50, "N": 8, "c": 0.03, "s": 20000})
        self.assertFalse(result.ok)

    def test_units_are_canonical(self):
        result = self.solver.solve("H", {"f": 0.05, "N": 8, "c": 0.03}, units={"f": "m", "N": "f-number", "c": "mm"})
        self.assertTrue(result.ok)
        self.assertAlmostEqual(result.value, 10466.666666666668, places=6)

    def test_describe_plan(self):
        result = self.solver.solve("t", {"EV100": 12, "N": 8})
        lines = self.solver.describe_plan(result)
        self.assertTrue(lines)
        self.assertIn("ev100", " ".join(lines).lower())


if __name__ == "__main__":
    unittest.main()
