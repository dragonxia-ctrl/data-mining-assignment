# -*- coding: utf-8 -*-
"""Semantica 知识层测试：GraphBuilder、ContextGraph、ProvenanceManager、导出。"""
from __future__ import annotations

import unittest
from pathlib import Path

from support import get_env


class TestSemanticaKnowledge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline, cls.summary = get_env()
        cls.kb = cls.pipeline.kb

    def test_five_knowledge_files_exist(self):
        names = ["kg.json", "context_graph.json", "provenance.db",
                 "chunks.jsonl", "build_report.json"]
        for name in names:
            path = self.kb.knowledge_dir / name
            self.assertTrue(path.exists(), f"缺少 {name}")
            self.assertGreater(path.stat().st_size, 0)

    def test_graph_scale_and_entity_types(self):
        self.assertEqual(len(self.kb.kg["entities"]), 230)
        self.assertEqual(len(self.kb.kg["relationships"]), 343)
        types = {e["type"] for e in self.kb.kg["entities"]}
        self.assertEqual(types, {"Item", "Seller", "Message", "Category", "Status"})

    def test_required_relationship_types(self):
        rel_types = {r["type"] for r in self.kb.kg["relationships"]}
        for required in ("POSTED_BY", "MENTIONED_IN", "HAS_STATUS", "SIMILAR_TO"):
            self.assertIn(required, rel_types)

    def test_similar_items_are_linked_not_merged(self):
        math = [it for it in self.kb.items() if "高等数学上册" in it["title"]]
        self.assertEqual(len(math), 2)
        ids = {it["item_id"] for it in math}
        similar = [
            r for r in self.kb.kg["relationships"]
            if r["type"] == "SIMILAR_TO" and {r["source"], r["target"]} == ids
        ]
        self.assertGreaterEqual(len(similar), 2)

    def test_context_graph_neighbors_and_status(self):
        sold = next(it for it in self.kb.items()
                    if "高等数学上册" in it["title"] and it["status"] == "sold")
        neighbors = self.kb.neighbors(sold["item_id"], hops=1)
        self.assertTrue(neighbors)
        contents = {n.get("content") for n in neighbors}
        self.assertIn("已出", contents)
        self.assertEqual(self.kb.status_from_neighbors(sold["item_id"]), "已出")
        brief = self.kb.graph_neighbors_brief(sold["item_id"])
        self.assertTrue(any(n["type"] == "Seller" for n in brief))

    def test_provenance_chain_from_multiple_mentions(self):
        sold = next(it for it in self.kb.items()
                    if "高等数学上册" in it["title"] and it["status"] == "sold")
        prov = self.kb.provenance(sold["item_id"])
        chain = prov.get("lineage_chain") or []
        self.assertGreaterEqual(len(chain), 4)
        quotes = " ".join((e.get("source_quote") or "") for e in chain)
        self.assertIn("高数上15元", quotes)
        self.assertIn("高数上已出", quotes)
        self.assertTrue(all(e.get("source_document") for e in chain))
        self.assertTrue(all(e.get("source_location") for e in chain))

    def test_seller_bucketed_dedupe_report(self):
        dedupe = self.kb.build_report.get("dedupe") or {}
        self.assertIn("DuplicateDetector", dedupe.get("method", ""))
        self.assertIn("EntityMerger", dedupe.get("method", ""))
        self.assertEqual(dedupe.get("input_listings"), 55)
        self.assertEqual(dedupe.get("output_listings"), 35)
        self.assertEqual(dedupe.get("merged_groups"), 15)
        self.assertEqual(dedupe.get("merged_listings"), 20)
        self.assertGreater(dedupe.get("detector_pairs", 0), 0)
        self.assertEqual(dedupe.get("rejected_pairs"), 0)

    def test_graphbuilder_report(self):
        report = self.kb.build_report
        self.assertEqual(report.get("input_entities"), 230)
        self.assertEqual(report.get("output_entities"), 230)
        self.assertEqual(report.get("graphbuilder_merged"), 0)
        self.assertIn("exact", report.get("entity_resolution_strategy", ""))

    def test_semantica_text_ingestion(self):
        self.assertEqual(len(self.kb.chunks), 12)
        self.assertTrue(all(c.text.strip() for c in self.kb.chunks))
        self.assertTrue(all(c.doc_id.endswith("_masked") for c in self.kb.chunks))

    def test_export_files_created_by_semantica_exporters(self):
        for name in ("kg_export.json", "kg.ttl", "kg.graphml"):
            p = self.kb.knowledge_dir / name
            self.assertTrue(p.exists(), f"缺少导出文件 {name}")
            self.assertGreater(p.stat().st_size, 0)
        self.assertIn("@prefix", (self.kb.knowledge_dir / "kg.ttl").read_text(encoding="utf-8")[:500])

    def test_semantica_package_version(self):
        import semantica
        self.assertTrue(hasattr(semantica, "__version__"))
        self.assertEqual(semantica.__version__.split(".")[0], "0")


if __name__ == "__main__":
    unittest.main()
