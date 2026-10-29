# -*- coding: utf-8 -*-
import tempfile
import unittest
from pathlib import Path

from tests.helpers import ROOT, extract_pages

from src.extract import build_all_entities
from src.semantica_kb import SemanticaKB


class TestSemanticaGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.kb = SemanticaKB(Path(cls.tmp.name) / "kbroot")
        cls.notices = extract_pages()
        for n in cls.notices:
            cls.kb.ingest_html_file(
                ROOT / n.source_file, doc_id=n.notice_id, title=n.title,
                url=n.url, display_source=n.source_file, category=n.category,
            )
        entities, relationships = build_all_entities(cls.notices)
        cls.entities = entities
        cls.relationships = relationships
        cls.kb.build(entities, relationships)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_graph_has_expected_types(self):
        stats = self.kb.stats()
        self.assertEqual(9, stats["chunks"])
        self.assertGreater(stats["entities"], 40)
        types = {e["type"] for e in self.kb.kg["entities"]}
        self.assertTrue({"NOTICE", "DEADLINE", "AUDIENCE", "ORGANIZATION",
                         "MATERIAL", "TOPIC"}.issubset(types))

    def test_each_notice_has_its_own_deadline_node(self):
        entities = self.kb.kg["entities"]
        notices = [e for e in entities if e["type"] == "NOTICE"]
        deadlines = [e for e in entities if e["type"] == "DEADLINE"]
        self.assertEqual(9, len(notices))
        self.assertEqual(9, len(deadlines))
        self.assertEqual({f"deadline:{n['id']}" for n in notices},
                         {e["id"] for e in deadlines})
        for d in deadlines:
            meta = d.get("metadata") or {}
            provenance = meta.get("provenance") or {}
            self.assertFalse(provenance.get("merged_from"), msg=d["id"])
            self.assertIn("截止", d["name"])

    def test_due_at_points_to_own_deadline(self):
        due = {}
        for r in self.kb.kg["relationships"]:
            if r.get("type") == "DUE_AT":
                due.setdefault(r["source"], []).append(r["target"])
        self.assertEqual(9, len(due))
        for notice_id in [f"p0{i}" for i in range(1, 10)]:
            self.assertEqual([f"deadline:{notice_id}"], due[notice_id])

    def test_context_graph_profile_candidates(self):
        found = self.kb.notices_for_audience_terms(["软件工程"])
        self.assertIn("p01", found)
        self.assertIn("p02", found)
        neighbors = self.kb.neighbors("p01", hops=1, relationship_types=["FOR_AUDIENCE"])
        names = {n.get("content") for n in neighbors}
        self.assertIn("软件工程", names)

    def test_provenance_source_is_original_url(self):
        chain = self.kb.provenance("p01")
        self.assertTrue(chain.get("lineage_chain"))
        row = chain["lineage_chain"][0]
        self.assertTrue(row["source_document"].startswith("https://www.example.edu.cn/"))
        self.assertTrue(row["source_quote"])
        deadline = self.kb.provenance("deadline:p01")
        self.assertTrue(deadline.get("lineage_chain"))
        self.assertIn("2026年11月15日", deadline["lineage_chain"][0]["source_quote"])
        self.assertTrue(deadline["lineage_chain"][0]["source_document"].startswith("http"))

    def test_search_uses_bm25_and_graph(self):
        results = self.kb.search("程序设计竞赛", top_k=3)
        self.assertTrue(results)
        self.assertEqual("p01", results[0]["doc_id"])
        grad = self.kb.search("推免", top_k=3)
        self.assertEqual("p06", grad[0]["doc_id"])
        lib = self.kb.search("图书馆讲座", top_k=3)
        self.assertEqual("p05", lib[0]["doc_id"])

    def test_exports_exist(self):
        for name in ("kg.json", "kg_export.json", "kg.ttl", "kg.graphml",
                     "context_graph.json", "provenance.db", "chunks.jsonl"):
            path = self.kb.knowledge_dir / name
            self.assertTrue(path.exists(), msg=name)
            self.assertGreater(path.stat().st_size, 0, msg=name)


if __name__ == "__main__":
    unittest.main()
