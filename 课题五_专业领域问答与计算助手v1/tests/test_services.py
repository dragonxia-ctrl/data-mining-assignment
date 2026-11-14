# -*- coding: utf-8 -*-
"""业务层测试：检索、计算、单位陷阱、缺参数追问、拒答与出处。"""
from __future__ import annotations

import unittest

from src.config import MANUAL_PATH
from src.services import AssistantService


class TestAssistantService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = AssistantService()
        cls.cards = {c["id"]: c for c in cls.service.cards}

    def _answer(self, question):
        return self.service.answer(question)

    def test_ev100_numeric_answer_and_page(self):
        result = self._answer("使用 N=8、t=1/125 s，求 EV100。")
        self.assertEqual(result["response_type"], "answer")
        self.assertEqual(result["formula_id"], "ev100")
        self.assertAlmostEqual(result["result_value"], 12.965784284662087, places=12)
        self.assertEqual(result["result_unit"], "EV")
        self.assertEqual(result["source_pages"], [3])
        self.assertIn("第 3 页", result["text"])

    def test_ev_iso_numeric_answer(self):
        result = self._answer("EV100=12，ISO=400，求 EV_ISO。")
        self.assertEqual(result["response_type"], "answer")
        self.assertEqual(result["formula_id"], "ev_iso")
        self.assertAlmostEqual(result["result_value"], 14.0, places=12)
        self.assertEqual(result["source_pages"], [4])

    def test_equivalent_exposure(self):
        result = self._answer(
            "N1=8、t1=1/125 s、ISO1=100，改为 N2=4、ISO2=200，求等效曝光时间 t2。"
        )
        self.assertEqual(result["response_type"], "answer")
        self.assertEqual(result["formula_id"], "equiv_exposure")
        self.assertAlmostEqual(result["result_value"], 0.001, places=12)
        self.assertEqual(result["result_unit"], "s")
        self.assertEqual(result["source_pages"], [5])

    def test_sunny16(self):
        result = self._answer("阳光十六法则，ISO=200，求快门时间。")
        self.assertEqual(result["response_type"], "answer")
        self.assertEqual(result["formula_id"], "sunny16")
        self.assertAlmostEqual(result["result_value"], 0.005, places=12)
        self.assertEqual(result["source_pages"], [6])

    def test_flash_guide(self):
        result = self._answer("闪光指数 GN=40 m，拍摄距离 d=5 m，求光圈值 N。")
        self.assertEqual(result["formula_id"], "flash_guide")
        self.assertAlmostEqual(result["result_value"], 8.0, places=12)
        self.assertEqual(result["result_unit"], "f-number")
        self.assertEqual(result["source_pages"], [7])

    def test_gn_iso_retrieval_does_not_pick_flash_guide(self):
        result = self._answer("GN1=40 m（ISO1=100），改到 ISO2=400，求 GN2。")
        self.assertEqual(result["formula_id"], "gn_iso")
        self.assertAlmostEqual(result["result_value"], 80.0, places=12)
        self.assertEqual(result["source_pages"], [8])
        ranked = self.service.search_formulas("GN1=40 m，ISO1=100，ISO2=400，求 GN2", top_k=3)
        self.assertEqual(ranked[0]["formula_id"], "gn_iso")

    def test_hyperfocal_numeric(self):
        result = self._answer("f=50 mm、N=8、c=0.03 mm，求超焦距 H。")
        self.assertEqual(result["formula_id"], "hyperfocal")
        self.assertAlmostEqual(result["result_value"], 10466.666666666668, places=6)
        self.assertEqual(result["source_pages"], [9])

    def test_dof_total_unit_trap_m_to_mm(self):
        result = self._answer("f=50 mm、N=8、c=0.03 mm、对焦距离 s=3 m，求景深总深。")
        self.assertEqual(result["response_type"], "answer")
        self.assertEqual(result["formula_id"], "dof_total")
        self.assertAlmostEqual(result["result_value"], 1847.3626202351265, places=6)
        self.assertEqual(result["result_unit"], "mm")
        self.assertEqual(result["source_pages"], [12])
        self.assertIn("用户输入 3 m", result["text"])
        self.assertIn("3000 mm", result["text"])

    def test_crop_focal_unit_trap_cm(self):
        result = self._answer("裁切系数 crop=1.5，物理焦距 f=5 cm，求等效焦距 f_eq。")
        self.assertEqual(result["formula_id"], "crop_focal")
        self.assertAlmostEqual(result["result_value"], 75.0, places=9)
        self.assertEqual(result["result_unit"], "mm")
        self.assertEqual(result["source_pages"], [19])

    def test_requested_output_unit_cm(self):
        result = self._answer(
            "f=50 mm、N=8、c=0.03 mm、s=3 m，求景深总深，结果用 cm。"
        )
        self.assertEqual(result["response_type"], "answer")
        self.assertEqual(result["result_unit"], "cm")
        self.assertAlmostEqual(result["result_value"], 184.73626202351267, places=6)
        self.assertIn("输出单位换算", result["text"])

    def test_exposure_compensation_positive_ec_end_to_end(self):
        result = self._answer("t_base=1/125 s，EC=+1 EV，求曝光补偿后的快门 t_new。")
        self.assertEqual(result["response_type"], "answer")
        self.assertEqual(result["formula_id"], "exposure_compensation")
        self.assertAlmostEqual(result["result_value"], 0.016, places=15)
        self.assertEqual(result["result_unit"], "s")
        self.assertEqual(result["source_pages"], [16])
        self.assertIn("t_new = t_base × 2^(+EC)", result["text"])
        negative = self._answer("t_base=1/125 s，EC=-1 EV，求曝光补偿后的快门 t_new。")
        self.assertAlmostEqual(negative["result_value"], 0.004, places=15)
        self.assertGreater(result["result_value"], negative["result_value"])

    def test_missing_focus_distance_follow_up(self):
        result = self._answer("f=50 mm、N=8、c=0.03 mm，求景深近界 Dn。")
        self.assertEqual(result["response_type"], "needs_clarification")
        self.assertEqual(result["formula_id"], "dof_near")
        self.assertIn("s", [m["symbol"] for m in result["missing"]])
        self.assertNotIn("result_value", result)
        self.assertNotIn("【结果】", result["text"])
        self.assertIn("不会为缺失参数填入默认值", result["text"])
        self.assertEqual(result["source_pages"], [10])

    def test_missing_coc_no_default(self):
        result = self._answer("f=50 mm、N=8、s=3000 mm，求景深远界 Df。")
        self.assertEqual(result["response_type"], "needs_clarification")
        self.assertEqual(result["formula_id"], "dof_far")
        self.assertIn("c", [m["symbol"] for m in result["missing"]])
        self.assertIn("CoC", result["text"])
        self.assertEqual(result["source_pages"], [11])

    def test_invalid_zero_aperture_refused(self):
        result = self._answer("N=0、t=1/125 s，求 EV100。")
        self.assertEqual(result["response_type"], "invalid")
        self.assertNotIn("result_value", result)
        self.assertEqual(result["error_code"], "invalid_input")
        self.assertIn("小于允许下限", result["text"])
        self.assertEqual(result["source_pages"], [3])

    def test_incompatible_unit_refused(self):
        result = self._answer("N=8 s、t=1/125 s，求 EV100。")
        self.assertEqual(result["response_type"], "invalid")
        self.assertIn("单位不兼容", result["text"])
        self.assertNotIn("result_value", result)

    def test_out_of_kb_refusal_has_no_fabricated_source(self):
        result = self._answer("如何用 Photoshop 给人像磨皮？")
        self.assertEqual(result["response_type"], "refusal")
        self.assertFalse(result["ok"])
        self.assertEqual(result["source_pages"], [])
        self.assertIsNone(result["formula_id"])
        self.assertIn("不能编造", result["text"])
        self.assertNotIn("【知识库原文】", result["text"])

    def test_formula_query_crop_aperture(self):
        result = self._answer("裁切等效光圈的公式是什么？")
        self.assertEqual(result["response_type"], "formula")
        self.assertEqual(result["formula_id"], "crop_aperture")
        self.assertEqual(result["source_pages"], [19])
        self.assertIn("N_eq = N × crop", result["text"])
        self.assertIn("Semantica 图谱", result["text"])

    def test_concept_answer_uses_manual_quote(self):
        result = self._answer("什么是超焦距？")
        self.assertEqual(result["response_type"], "concept")
        self.assertEqual(result["source_pages"], [9])
        self.assertIn("【知识库原文】", result["text"])
        self.assertIn("未使用模型扩写", result["text"])
        manual = MANUAL_PATH.read_text(encoding="utf-8")
        excerpt = result["text"].split("【知识库原文】", 1)[1].split("\n【出处】", 1)[0]
        self.assertTrue(any(part.strip() and part.strip() in manual for part in excerpt.split("…")))

    def test_answer_contains_required_sections(self):
        result = self._answer("使用 N=8、t=1/125 s，求 EV100。")
        for section in ("【结论】", "【公式】", "【变量】", "【代入】", "【过程】",
                        "【结果】", "【单位】", "【适用条件】", "【出处】", "【警告】"):
            with self.subTest(section=section):
                self.assertIn(section, result["text"])

    def test_list_and_compare_formulas(self):
        rows = self.service.list_formulas()
        self.assertEqual(len(rows), 18)
        self.assertEqual({r["id"] for r in rows}, set(self.cards))
        compared = self.service.compare_formulas(["ev100", "hyperfocal", "not_a_formula"])
        self.assertTrue(compared["ok"])
        self.assertEqual([r["id"] for r in compared["rows"]], ["ev100", "hyperfocal"])
        self.assertIn("not_a_formula", compared["unknown"])
        self.assertIn("第 3 页", compared["text"])

    def test_explain_variable(self):
        result = self.service.explain_variable("超焦距")
        self.assertTrue(result["ok"])
        self.assertEqual(result["symbol"], "H")
        self.assertEqual(result["unit"], "mm")
        self.assertIn("hyperfocal", result["formula_ids"])
        self.assertEqual(result["source_pages"], [9])
        missing = self.service.explain_variable("完全不存在的变量")
        self.assertFalse(missing["ok"])

    def test_formula_detail_graph_and_provenance(self):
        detail = self.service.get_formula_detail("ev100")
        self.assertEqual(detail["id"], "ev100")
        self.assertEqual(detail["page"], 3)
        self.assertEqual(detail["graph"]["formula_graph_id"], "FORMULA:ev100")
        self.assertGreater(detail["graph"]["neighbor_count"], 5)
        self.assertIn("SOURCE", detail["graph"]["types"])
        self.assertIn("VARIABLE", detail["graph"]["types"])
        self.assertIn("CONDITION", detail["graph"]["types"])
        self.assertTrue(detail["provenance"]["integrity_verified"])
        self.assertGreaterEqual(len(detail["provenance"]["chain"]), 1)
        self.assertTrue(
            any(item["source_location"] == "p3" for item in detail["provenance"]["chain"])
        )

    def test_every_formula_has_page_and_provenance(self):
        for formula_id, card in self.cards.items():
            with self.subTest(formula=formula_id):
                detail = self.service.get_formula_detail(formula_id)
                page = int(card["source"]["page"])
                self.assertEqual(detail["page"], page)
                chain = detail["provenance"]["chain"]
                self.assertTrue(chain)
                self.assertEqual(chain[0]["source_location"], f"p{page}")
                self.assertIn("摄影曝光与景深计算手册", detail["source"]["document"])
                self.assertTrue(detail["provenance"]["integrity_verified"])


if __name__ == "__main__":
    unittest.main()
