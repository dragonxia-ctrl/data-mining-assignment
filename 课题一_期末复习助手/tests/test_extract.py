# -*- coding: utf-8 -*-
"""规则抽取与别名词表测试（不构建 Semantica 图，跑得快）。"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ALIASES_PATH, RAW_DIR
from src.extract import ConceptLexicon, extract_corpus


class TestExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.extraction = extract_corpus(RAW_DIR, ALIASES_PATH)
        cls.lexicon = ConceptLexicon.from_json(ALIASES_PATH)
        cls.entities = {e["id"]: e for e in cls.extraction.entities}

    def test_raw_documents_and_lectures(self) -> None:
        self.assertEqual(len(self.extraction.documents), 7)
        lectures = [d for d in self.extraction.documents if d.kind == "lecture"]
        self.assertEqual(len(lectures), 5)
        self.assertEqual([d.page for d in lectures], [1, 2, 3, 4, 5])

    def test_lecture_chinese_length_range(self) -> None:
        for doc in self.extraction.documents:
            if doc.kind != "lecture":
                continue
            text = (RAW_DIR / doc.source).read_text(encoding="utf-8")
            count = len(re.findall(r"[一-鿿]", text))
            self.assertGreaterEqual(count, 800, f"{doc.source} 少于 800 汉字")
            self.assertLessEqual(count, 1500, f"{doc.source} 超过 1500 汉字")

    def test_alias_canonicalization(self) -> None:
        self.assertEqual(self.lexicon.canonicalize("堆栈"), "栈")
        self.assertEqual(self.lexicon.canonicalize("Binary Tree"), "二叉树")
        self.assertEqual(self.lexicon.canonicalize("高数上"), "高等数学")
        self.assertEqual(self.lexicon.canonicalize("快速排序"), "快速排序")

    def test_longest_alias_match(self) -> None:
        concepts = [m.concept for m in self.lexicon.detect("二叉树与二叉搜索树以及平衡二叉树")]
        self.assertIn("二叉树", concepts)
        self.assertIn("二叉搜索树", concepts)
        self.assertIn("平衡二叉树", concepts)
        self.assertNotIn("树", concepts)

    def test_entity_provenance_metadata(self) -> None:
        core = [
            "线性表", "栈", "队列", "二叉树", "二叉搜索树", "平衡二叉树",
            "堆", "图", "邻接矩阵", "深度优先搜索", "广度优先搜索",
            "最小生成树", "最短路径", "快速排序", "归并排序", "时间复杂度",
        ]
        for concept in core:
            self.assertIn(concept, self.entities)
            meta = self.entities[concept]["metadata"]
            self.assertTrue(meta.get("source"), concept)
            self.assertGreaterEqual(int(meta.get("page", 0)), 1)
            self.assertTrue(meta.get("section"), concept)
            self.assertTrue(meta.get("quote"), concept)
            self.assertTrue(Path(RAW_DIR / meta["source"]).exists())

    def test_relations_have_evidence_and_types(self) -> None:
        rels = self.extraction.relationships
        self.assertGreater(len(rels), 50)
        types = {r["type"] for r in rels}
        self.assertTrue({"IS_A", "CONTAINS", "PREREQUISITE_OF", "CO_OCCURS_WITH"} <= types)
        for rel in rels:
            meta = rel.get("metadata") or {}
            self.assertTrue(meta.get("source"), rel)
            self.assertTrue(meta.get("quote"), rel)
            self.assertGreaterEqual(float(rel.get("confidence", 0)), 0.0)

    def test_no_obvious_false_relations(self) -> None:
        pairs = {(r["source"], r["target"], r["type"]) for r in self.extraction.relationships}
        self.assertNotIn(("时间复杂度", "图", "IS_A"), pairs)
        self.assertNotIn(("空间复杂度", "栈", "IS_A"), pairs)
        self.assertNotIn(("循环队列", "顺序表", "IS_A"), pairs)
        self.assertNotIn(("栈", "深度优先搜索", "CONTAINS"), pairs)
        self.assertNotIn(("遍历", "二叉树", "CONTAINS"), pairs)

    def test_exam_hits(self) -> None:
        self.assertGreater(sum(self.extraction.exam_hits.values()), 20)
        self.assertGreaterEqual(self.extraction.exam_hits.get("时间复杂度", 0), 3)
        self.assertGreaterEqual(len(self.extraction.exam_hit_details), 10)

    def test_mention_sources_are_real(self) -> None:
        raw_names = {p.name for p in RAW_DIR.glob("*.md")}
        self.assertGreater(len(self.extraction.mentions), 300)
        for mention in self.extraction.mentions:
            self.assertIn(mention.source, raw_names)
            self.assertGreaterEqual(mention.page, 1)
            self.assertTrue(mention.quote)


if __name__ == "__main__":
    unittest.main()
