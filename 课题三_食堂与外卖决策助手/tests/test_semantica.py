# -*- coding: utf-8 -*-
"""Semantica 图构建、安全遍历、中心性、溯源与写回测试。"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from support import SHARED_KB, SHARED_ROOT, VALIDATION, copy_shared_project


class TestSemanticaGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats = SHARED_KB.stats()

    def test_graph_contains_required_entity_types(self):
        types = self.stats["node_types"]
        self.assertEqual(types.get("Dish"), 37)
        self.assertEqual(types.get("Venue"), 6)
        self.assertGreaterEqual(types.get("Ingredient", 0), 50)
        self.assertGreaterEqual(types.get("Allergen", 0), 5)
        self.assertGreaterEqual(types.get("Tag", 0), 6)
        rel_types = self.stats["relationship_types"]
        for relation in ("SERVED_AT", "CONTAINS", "HAS_ALLERGEN", "HAS_TAG"):
            self.assertGreater(rel_types.get(relation, 0), 0, relation)
        self.assertEqual(self.stats["entities"], 142)
        self.assertEqual(self.stats["relationships"], 317)

    def test_graph_builder_merged_duplicate_entities(self):
        raw = json.loads(
            (SHARED_ROOT / "data" / "knowledge" / "raw_extraction.json").read_text(encoding="utf-8")
        )
        self.assertGreater(raw["stats"]["raw_entity_entries"], self.stats["entities"])
        ids = [str(e["id"]) for e in SHARED_KB.kg["entities"]]
        self.assertEqual(len(ids), len(set(ids)), "GraphBuilder 合并后不应有重复实体 ID")
        ingredients = [e["id"] for e in SHARED_KB.kg["entities"] if e["type"] == "Ingredient"]
        self.assertEqual(len(ingredients), len(set(ingredients)))

    def test_relationship_direction_supports_outgoing_traversal(self):
        entities = {str(e["id"]): e["type"] for e in SHARED_KB.kg["entities"]}
        contains = [r for r in SHARED_KB.kg["relationships"] if r["type"] == "CONTAINS"]
        allergen_edges = [r for r in SHARED_KB.kg["relationships"] if r["type"] == "HAS_ALLERGEN"]
        self.assertTrue(contains)
        self.assertTrue(allergen_edges)
        for rel in contains:
            self.assertEqual(entities[str(rel["source"])], "Dish")
            self.assertEqual(entities[str(rel["target"])], "Ingredient")
        for rel in allergen_edges:
            self.assertEqual(entities[str(rel["source"])], "Ingredient")
            self.assertEqual(entities[str(rel["target"])], "Allergen")

    def test_peanut_dish_safety_traversal(self):
        safety = SHARED_KB.get_dish_safety("D04")
        self.assertTrue(safety["graph_verified"])
        self.assertEqual(safety["allergen_status"], "known")
        self.assertIn("花生米", safety["ingredients"])
        self.assertIn("花生", safety["allergens"])
        self.assertEqual(safety["source"], "semantica.context.ContextGraph.get_neighbors")
        self.assertTrue(any(t["hop"] == 2 and t["type"] == "Allergen" for t in safety["traversal"]))

    def test_cilantro_and_unknown_allergen_traversal(self):
        cilantro = SHARED_KB.get_dish_safety("D05")
        self.assertIn("香菜", cilantro["ingredients"])
        unknown = SHARED_KB.get_dish_safety("D36")
        self.assertTrue(unknown["graph_verified"])
        self.assertEqual(unknown["allergen_status"], "unknown")
        self.assertIn("D36", VALIDATION["unknown_allergen_dishes"])

    def test_validation_counts_and_synthetic_data(self):
        self.assertEqual(VALIDATION["dishes"], 37)
        self.assertEqual(VALIDATION["venues"], 6)
        self.assertEqual(VALIDATION["canteens"], 3)
        self.assertEqual(VALIDATION["delivery"], 3)
        self.assertGreaterEqual(len(VALIDATION["peanut_dishes"]), 3)
        self.assertGreaterEqual(len(VALIDATION["cilantro_dishes"]), 3)
        self.assertEqual(len(VALIDATION["unknown_allergen_dishes"]), 2)

    def test_centrality_and_graph_analyzer(self):
        self.assertEqual(self.stats["centrality_scope"], "CentralityCalculator.calculate_degree_centrality")
        self.assertEqual(self.stats["analysis_scope"], "GraphAnalyzer.analyze_graph")
        self.assertGreaterEqual(len(self.stats["top_nodes"]), 5)
        self.assertEqual(self.stats["metrics"]["num_nodes"], 142)
        self.assertGreater(self.stats["metrics"]["density"], 0)
        top = self.stats["top_nodes"][0]
        self.assertIn("TAG:", top["node"])
        self.assertGreater(top["score"], 0)

    def test_provenance_lineage_is_real(self):
        lineage = SHARED_KB.provenance("DISH:D04")
        self.assertEqual(lineage["entity_id"], "DISH:D04")
        self.assertIn("data/raw/menu.json", lineage["source_documents"])
        self.assertTrue(lineage["integrity_verified"])
        chain = lineage["lineage_chain"]
        self.assertGreaterEqual(len(chain), 1)
        self.assertEqual(chain[0]["source_location"], "dishes/D04")
        self.assertIn("花生", chain[0]["source_quote"])

    def test_semantica_search_graph_expansion(self):
        results = SHARED_KB.search("花生", top_k=3)
        self.assertTrue(results)
        debug = SHARED_KB.last_search_debug
        self.assertTrue(debug["graph_hit_nodes"])
        self.assertTrue(
            any(node in ("ALLERGEN:花生", "ING:花生", "ING:花生米") for node in debug["graph_hit_nodes"])
        )
        self.assertGreater(len(SHARED_KB.chunks), 40)

    def test_required_knowledge_files_and_exports(self):
        for name in ("kg.json", "kg.ttl", "kg.graphml", "context_graph.json",
                     "provenance.db", "chunks.jsonl"):
            path = SHARED_ROOT / "data" / "knowledge" / name
            self.assertTrue(path.exists(), name)
            self.assertGreater(path.stat().st_size, 0, name)
        ttl = (SHARED_ROOT / "data" / "knowledge" / "kg.ttl").read_text(encoding="utf-8")
        graphml = (SHARED_ROOT / "data" / "knowledge" / "kg.graphml").read_text(encoding="utf-8")
        self.assertIn("@prefix", ttl)
        self.assertIn("<graphml", graphml)

    def test_graph_metadata_writeback(self):
        root = copy_shared_project("writeback")
        from src.semantica_kb import SemanticaKB

        kb = SemanticaKB(root, namespace="writeback_test")
        self.assertTrue(kb.sync_entity_metadata(
            "DISH:D01", {"user_rating_avg": 4.75, "user_rating_count": 4},
        ))
        persisted = json.loads(
            (root / "data" / "knowledge" / "kg.json").read_text(encoding="utf-8")
        )
        dish = next(e for e in persisted["entities"] if e["id"] == "DISH:D01")
        self.assertEqual(dish["metadata"]["user_rating_avg"], 4.75)
        self.assertEqual(dish["metadata"]["user_rating_count"], 4)
        reloaded = SemanticaKB(root, namespace="writeback_test")
        reloaded_dish = next(e for e in reloaded.kg["entities"] if e["id"] == "DISH:D01")
        self.assertEqual(reloaded_dish["metadata"]["user_rating_avg"], 4.75)


if __name__ == "__main__":
    unittest.main()
