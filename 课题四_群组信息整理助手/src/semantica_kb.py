# -*- coding: utf-8 -*-
"""Semantica 知识层（课题四）。

分工：
* 领域中文抽取（extract.py）产出 Semantica 兼容的 entities / relationships；
* 实体去重：Semantica ``DuplicateDetector`` 找候选，``EntityMerger`` 执行同卖家合并；
* 建图：Semantica ``GraphBuilder(merge_entities=True)``；
* 图查询：Semantica ``ContextGraph.get_neighbors / find_nodes / record_decision``；
* 溯源：Semantica ``ProvenanceManager.get_lineage``；
* 分析：``CentralityCalculator`` / ``GraphAnalyzer``；
* 导出：``JSONExporter`` / ``RDFExporter`` / ``GraphExporter``。

本文件由 ``_build/semantica_kb_template.py`` 复制并裁剪而来。
"""
from __future__ import annotations

import json
import logging
import math
import re
import shutil
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# --- Semantica imports -----------------------------------------------------
from semantica.context import ContextGraph
from semantica.deduplication import DuplicateDetector, EntityMerger
from semantica.export import GraphExporter, JSONExporter, RDFExporter
from semantica.ingest import FileIngestor
from semantica.kg import CentralityCalculator, GraphAnalyzer, GraphBuilder
from semantica.provenance import ProvenanceManager
from semantica.split import TextSplitter

from .extract import edition_compatible

SEMANTICA_METADATA_TERMS = {
    "page": "https://semantica.dev/ns#page",
    "section": "https://semantica.dev/ns#section",
    "quote": "https://semantica.dev/ns#quote",
    "source": "https://semantica.dev/ns#sourceDocument",
    "url": "https://semantica.dev/ns#sourceUrl",
    "category": "https://semantica.dev/ns#category",
    "posted_at": "https://semantica.dev/ns#postedAt",
    "price": "https://semantica.dev/ns#price",
    "title": "https://semantica.dev/ns#title",
    "seller": "https://semantica.dev/ns#seller",
    "status": "https://semantica.dev/ns#status",
    "message_id": "https://semantica.dev/ns#messageId",
    "timestamp": "https://semantica.dev/ns#timestamp",
    "condition": "https://semantica.dev/ns#condition",
    "item_id": "https://semantica.dev/ns#itemId",
    "search_text": "https://semantica.dev/ns#searchText",
    "canonical_title": "https://semantica.dev/ns#canonicalTitle",
    "edition": "https://semantica.dev/ns#edition",
    "seller_alias": "https://semantica.dev/ns#sellerAlias",
    "status_label": "https://semantica.dev/ns#statusLabel",
    "price_min": "https://semantica.dev/ns#priceMin",
    "price_max": "https://semantica.dev/ns#priceMax",
    "prices": "https://semantica.dev/ns#prices",
    "location": "https://semantica.dev/ns#location",
    "contact": "https://semantica.dev/ns#contact",
    "listing_ids": "https://semantica.dev/ns#listingIds",
    "message_ids": "https://semantica.dev/ns#messageIds",
    "first_seen": "https://semantica.dev/ns#firstSeen",
    "last_seen": "https://semantica.dev/ns#lastSeen",
    "location_line": "https://semantica.dev/ns#sourceLocation",
    "aliases": "https://semantica.dev/ns#aliases",
    "merge_count": "https://semantica.dev/ns#mergeCount",
    "source_listing_ids": "https://semantica.dev/ns#sourceListingIds",
    "lineage": "https://semantica.dev/ns#lineage",
    "company": "https://semantica.dev/ns#company",
    "salary": "https://semantica.dev/ns#salary",
    "headcount": "https://semantica.dev/ns#headcount",
    "deadline": "https://semantica.dev/ns#deadline",
    "event_time": "https://semantica.dev/ns#eventTime",
    "event_location": "https://semantica.dev/ns#eventLocation",
    "missing": "https://semantica.dev/ns#missing",
    "job_title": "https://semantica.dev/ns#jobTitle",
}


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str
    source: str
    page: int = 1
    section: str = ""
    paragraph: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id, "doc_id": self.doc_id, "title": self.title,
            "text": self.text, "source": self.source, "page": self.page,
            "section": self.section, "paragraph": self.paragraph,
            "metadata": self.metadata,
        }


class SemanticaKB:
    """Semantica 支撑的知识库：GraphBuilder 建图，ContextGraph 查询，ProvenanceManager 溯源。"""

    def __init__(self, root: Path, namespace: str = "campus_chat"):
        self.root = Path(root)
        self.namespace = namespace
        self.knowledge_dir = self.root / "data" / "knowledge"
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.kg_path = self.knowledge_dir / "kg.json"
        self.cg_path = self.knowledge_dir / "context_graph.json"
        self.prov_path = self.knowledge_dir / "provenance.db"
        self.chunks_path = self.knowledge_dir / "chunks.jsonl"
        self.build_report_path = self.knowledge_dir / "build_report.json"
        self.kg: Dict[str, Any] = {"entities": [], "relationships": [], "metadata": {}}
        self.chunks: List[Chunk] = []
        self.cg: Optional[ContextGraph] = None
        self.prov: Optional[ProvenanceManager] = None
        self.centrality: Dict[str, Any] = {}
        self.analysis: Dict[str, Any] = {}
        self.build_report: Dict[str, Any] = {}
        self._bm25 = None
        self._load()

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def _load(self) -> None:
        if self.kg_path.exists():
            try:
                self.kg = json.loads(self.kg_path.read_text(encoding="utf-8"))
            except Exception:
                self.kg = {"entities": [], "relationships": [], "metadata": {}}
        if self.build_report_path.exists():
            try:
                self.build_report = json.loads(self.build_report_path.read_text(encoding="utf-8"))
            except Exception:
                self.build_report = {}
        if self.chunks_path.exists():
            try:
                rows = [json.loads(x) for x in self.chunks_path.read_text(encoding="utf-8").splitlines() if x.strip()]
                self.chunks = [Chunk(**row) for row in rows]
            except Exception:
                self.chunks = []
        self._build_bm25()
        self.prov = ProvenanceManager(storage_path=str(self.prov_path))
        self.cg = ContextGraph(advanced_analytics=True)
        if self.cg_path.exists():
            try:
                self.cg.load_from_file(self.cg_path)
            except Exception:
                self.cg = ContextGraph(advanced_analytics=True)
                if self.kg.get("entities"):
                    self._sync_context_graph()
        elif self.kg.get("entities"):
            self._sync_context_graph()
        if self.kg.get("entities"):
            self.analyze()

    def reset(self) -> None:
        for path in (self.kg_path, self.cg_path, self.prov_path, self.chunks_path,
                     self.knowledge_dir / "kg_export.json", self.knowledge_dir / "kg.ttl",
                     self.knowledge_dir / "kg.graphml", self.build_report_path):
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass
        self.kg = {"entities": [], "relationships": [], "metadata": {}}
        self.chunks = []
        self.cg = ContextGraph(advanced_analytics=True)
        self.prov = ProvenanceManager(storage_path=str(self.prov_path))
        self.centrality = {}
        self.analysis = {}
        self.build_report = {}
        self._bm25 = None

    def save(self) -> None:
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.kg_path.write_text(json.dumps(self.kg, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.cg is not None:
            self.cg.save_to_file(self.cg_path)
        if self.build_report:
            self.build_report_path.write_text(
                json.dumps(self.build_report, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    # ------------------------------------------------------------------
    # 摄入与切块（Semantica FileIngestor + TextSplitter）
    # ------------------------------------------------------------------
    def ingest_file(self, path: Path, doc_id: Optional[str] = None, title: Optional[str] = None,
                    page: int = 1, section: str = "") -> List[Chunk]:
        path = Path(path)
        text = ""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                file_obj = FileIngestor().ingest_file(str(path))
            text = getattr(file_obj, "text", "") or ""
        except Exception:
            text = ""
        if not text:
            text = path.read_text(encoding="utf-8", errors="replace")
        return self.ingest_text(
            text=text, doc_id=doc_id or path.stem, title=title or path.stem,
            source=str(path), page=page, section=section,
        )

    def ingest_text(self, text: str, doc_id: str, title: str, source: str,
                    page: int = 1, section: str = "",
                    metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        splitter = TextSplitter(method="recursive", chunk_size=600, chunk_overlap=60)
        try:
            pieces = splitter.split(text or "")
        except Exception:
            pieces = []
        out: List[Chunk] = []
        for i, c in enumerate(pieces):
            piece_text = getattr(c, "text", str(c))
            out.append(Chunk(
                id=f"{doc_id}:{page}:{i}", doc_id=doc_id, title=title, text=piece_text,
                source=source, page=page, section=section, paragraph=i + 1,
                metadata=dict(metadata or {}),
            ))
        self.chunks.extend(out)
        self.chunks_path.write_text(
            "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in self.chunks),
            encoding="utf-8",
        )
        self._build_bm25()
        return out

    # ------------------------------------------------------------------
    # 同卖家实体去重（Semantica DuplicateDetector + EntityMerger）
    # ------------------------------------------------------------------
    def dedupe_seller_listings(self, listings: Sequence[Dict[str, Any]],
                               threshold: float = 0.65) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """按卖家分桶后去重，避免不同卖家的同款商品被误合并。

        每个 listing 是一个待合并实体，metadata 至少包含 seller / canonical / edition。
        DuplicateDetector 负责产生候选对；领域校验只接受“规范名相同、版次兼容”的候选；
        EntityMerger.merge_entity_group 负责真正的合并。
        """
        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for ent in listings:
            meta = ent.get("metadata") or {}
            buckets[str(meta.get("seller", ""))].append(dict(ent))

        report: Dict[str, Any] = {
            "method": "DuplicateDetector + EntityMerger（按卖家分桶）",
            "similarity_threshold": threshold,
            "sellers": len(buckets),
            "input_listings": len(listings),
            "detector_pairs": 0,
            "confirmed_pairs": 0,
            "rejected_pairs": 0,
            "merged_groups": 0,
            "merged_listings": 0,
            "groups": [],
            "rejected_examples": [],
        }
        merged_entities: List[Dict[str, Any]] = []

        for seller, bucket in sorted(buckets.items()):
            if len(bucket) < 2:
                merged_entities.extend(bucket)
                continue
            detector = DuplicateDetector(similarity_threshold=threshold)
            try:
                candidates = detector.detect_duplicates(bucket, threshold=threshold)
            except Exception:
                candidates = []
            report["detector_pairs"] += len(candidates)

            # 领域校验：规范名必须一致，版次兼容
            confirmed: set = set()
            for cand in candidates:
                e1 = cand.entity1 if hasattr(cand, "entity1") else cand.get("entity1", {})
                e2 = cand.entity2 if hasattr(cand, "entity2") else cand.get("entity2", {})
                id1, id2 = str(e1.get("id")), str(e2.get("id"))
                m1, m2 = e1.get("metadata") or {}, e2.get("metadata") or {}
                if (m1.get("canonical") == m2.get("canonical")
                        and edition_compatible(m1.get("edition", ""), m2.get("edition", ""))):
                    confirmed.add(tuple(sorted((id1, id2))))
                else:
                    report["rejected_pairs"] += 1
                    if len(report["rejected_examples"]) < 10:
                        report["rejected_examples"].append({
                            "seller": seller,
                            "a": m1.get("canonical"), "b": m2.get("canonical"),
                            "reason": "规范名/版次不一致",
                        })
            # 对完全相同的规范名做精确补漏（Detector 仍已参与候选生成）
            for i in range(len(bucket)):
                for j in range(i + 1, len(bucket)):
                    a, b = bucket[i], bucket[j]
                    ma, mb = a.get("metadata") or {}, b.get("metadata") or {}
                    if (ma.get("canonical") == mb.get("canonical")
                            and edition_compatible(ma.get("edition", ""), mb.get("edition", ""))):
                        confirmed.add(tuple(sorted((str(a.get("id")), str(b.get("id"))))))

            report["confirmed_pairs"] += len(confirmed)
            if not confirmed:
                merged_entities.extend(bucket)
                continue

            # 并查集分组
            parent = {str(e.get("id")): str(e.get("id")) for e in bucket}
            by_id = {str(e.get("id")): e for e in bucket}

            def find(x: str) -> str:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def union(a: str, b: str) -> None:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

            for a, b in confirmed:
                if a in parent and b in parent:
                    union(a, b)
            groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for e in bucket:
                groups[find(str(e.get("id")))].append(e)

            for root, group in sorted(groups.items(), key=lambda kv: kv[0]):
                if len(group) < 2:
                    merged_entities.extend(group)
                    continue
                try:
                    op = EntityMerger(preserve_provenance=True).merge_entity_group(
                        group, strategy="keep_most_complete"
                    )
                    merged = dict(op.merged_entity)
                except Exception:
                    # 合并失败时保留原始条目，不中断整批构建
                    merged_entities.extend(group)
                    continue
                metas = [g.get("metadata") or {} for g in group]
                seller_alias = metas[0].get("seller", seller)
                canonical = metas[0].get("canonical", "")
                editions = [m.get("edition", "") for m in metas if m.get("edition")]
                edition = Counter(editions).most_common(1)[0][0] if editions else ""
                source_ids = [str(g.get("id")) for g in group]
                source_names = [str(g.get("name")) for g in group]
                merged["metadata"] = {
                    "seller": seller_alias,
                    "canonical": canonical,
                    "edition": edition,
                    "source_listing_ids": source_ids,
                    "merged_from": source_names,
                    "merge_count": len(group),
                    "dedupe_method": "Semantica.EntityMerger.merge_entity_group",
                }
                merged["type"] = "Item"
                merged_entities.append(merged)
                report["merged_groups"] += 1
                report["merged_listings"] += len(group) - 1
                report["groups"].append({
                    "seller": seller_alias, "canonical": canonical,
                    "edition": edition, "merged": len(group),
                    "source_ids": source_ids,
                })

        report["output_listings"] = len(merged_entities)
        return merged_entities, report

    # ------------------------------------------------------------------
    # 知识图谱构建：GraphBuilder 负责实体合并/关系构建
    # ------------------------------------------------------------------
    def build(self, entities: Sequence[Dict[str, Any]], relationships: Sequence[Dict[str, Any]],
              similarity_threshold: float = 0.95,
              dedupe_report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        input_entities = len(entities)
        input_relationships = len(relationships)
        self.kg = GraphBuilder(
            merge_entities=True,
            entity_resolution_strategy="exact",
            enable_temporal=True,
            entity_resolution={"similarity_threshold": similarity_threshold},
        ).build({"entities": list(entities), "relationships": list(relationships)})
        self._sync_context_graph()
        self._rebuild_provenance(entities)
        self.analyze()
        self.build_report = {
            "engine": "Semantica 0.7.0",
            "input_entities": input_entities,
            "input_relationships": input_relationships,
            "output_entities": len(self.kg.get("entities", [])),
            "output_relationships": len(self.kg.get("relationships", [])),
            "graphbuilder_merged": max(0, input_entities - len(self.kg.get("entities", []))),
            "entity_resolution_strategy": "exact (after DuplicateDetector/EntityMerger seller-bucket dedupe)",
            "dedupe": dedupe_report or {},
            "metrics": (self.analysis or {}).get("metrics", {}),
        }
        self.save()
        self.export_all()
        return self.kg

    def _sync_context_graph(self) -> None:
        self.cg = ContextGraph(advanced_analytics=True)
        nodes = []
        for e in self.kg.get("entities", []):
            nodes.append({
                "id": str(e.get("id") or e.get("name")),
                "type": e.get("type", "ENTITY"),
                "content": e.get("name") or e.get("id"),
                "metadata": e.get("metadata") or {},
            })
        try:
            self.cg.add_nodes(nodes)
        except Exception:
            for node in nodes:
                try:
                    self.cg.add_node(node)
                except Exception:
                    pass
        edges = []
        for r in self.kg.get("relationships", []):
            source = r.get("source") or r.get("source_id")
            target = r.get("target") or r.get("target_id")
            if not source or not target:
                continue
            edges.append({
                "source_id": str(source),
                "target_id": str(target),
                "type": r.get("type", "RELATED_TO"),
                "weight": float(r.get("confidence", 1.0) or 1.0),
                "properties": r.get("metadata") or {},
            })
        try:
            self.cg.add_edges(edges)
        except Exception:
            for edge in edges:
                try:
                    self.cg.add_edge(edge)
                except Exception:
                    pass

    def _rebuild_provenance(self, entities: Sequence[Dict[str, Any]]) -> None:
        if self.prov_path.exists():
            try:
                self.prov_path.unlink()
            except OSError:
                pass
        self.prov = ProvenanceManager(storage_path=str(self.prov_path))
        for e in entities:
            meta = e.get("metadata") or {}
            entries = meta.get("lineage") or []
            if entries:
                for entry in entries:
                    try:
                        self.prov.track_entity(
                            entity_id=str(e.get("id") or e.get("name")),
                            entity_type=e.get("type", "ENTITY"),
                            source=str(entry.get("source", meta.get("source", "unknown"))),
                            source_location=str(entry.get("location", "")),
                            source_quote=str(entry.get("quote", "")),
                            confidence=float(entry.get("confidence", e.get("confidence", 1.0))),
                            metadata={"message_id": entry.get("message_id", "")},
                        )
                    except Exception:
                        continue
            else:
                try:
                    self.prov.track_entity(
                        entity_id=str(e.get("id") or e.get("name")),
                        entity_type=e.get("type", "ENTITY"),
                        source=str(meta.get("source", "unknown")),
                        source_location=str(meta.get("location") or meta.get("page") or ""),
                        source_quote=str(meta.get("quote", "")),
                        confidence=float(e.get("confidence", 1.0)),
                    )
                except Exception:
                    continue

    # ------------------------------------------------------------------
    # 分析 / 查询 / 溯源
    # ------------------------------------------------------------------
    def analyze(self) -> Dict[str, Any]:
        if not self.kg.get("entities"):
            self.centrality, self.analysis = {}, {}
            return {}
        try:
            self.centrality = CentralityCalculator().calculate_degree_centrality(self.kg)
        except Exception:
            self.centrality = {}
        try:
            self.analysis = GraphAnalyzer().analyze_graph(self.kg)
        except Exception:
            self.analysis = {}
        return {"centrality": self.centrality, "analysis": self.analysis}

    def find_node(self, name: str) -> Optional[Dict[str, Any]]:
        if not self.cg:
            return None
        for node in self.cg.find_nodes():
            if node.get("content") == name or node.get("id") == name:
                return node
        return None

    def neighbors(self, node_id: str, hops: int = 1) -> List[Dict[str, Any]]:
        if not self.cg:
            return []
        try:
            return self.cg.get_neighbors(node_id, hops=hops)
        except Exception:
            return []

    def provenance(self, entity_id: str) -> Dict[str, Any]:
        if not self.prov:
            return {}
        try:
            return self.prov.get_lineage(entity_id)
        except Exception:
            return {}

    def record_decision(self, category: str, scenario: str, reasoning: str,
                        outcome: str, confidence: float, entities: List[str]) -> str:
        if not self.cg:
            return ""
        try:
            decision_id = self.cg.record_decision(
                category=category, scenario=scenario, reasoning=reasoning,
                outcome=outcome, confidence=float(confidence), entities=entities,
                decision_maker="semantica-agent",
            )
            # 让审计结果持久化到 context_graph.json
            self.cg.save_to_file(self.cg_path)
            return decision_id
        except Exception:
            return ""

    def stats(self) -> Dict[str, Any]:
        return {
            "entities": len(self.kg.get("entities", [])),
            "relationships": len(self.kg.get("relationships", [])),
            "top_nodes": (self.centrality.get("rankings") or [])[:10],
            "metrics": (self.analysis or {}).get("metrics", {}),
            "build_report": self.build_report,
        }

    # ------------------------------------------------------------------
    # 实体访问与物品查询（ContextGraph）
    # ------------------------------------------------------------------
    def entities_by_type(self, entity_type: str) -> List[Dict[str, Any]]:
        return [e for e in self.kg.get("entities", []) if e.get("type") == entity_type]

    @staticmethod
    def _norm_item(entity: Dict[str, Any]) -> Dict[str, Any]:
        meta = entity.get("metadata") or {}
        aliases = meta.get("aliases") or []
        if isinstance(aliases, str):
            try:
                aliases = json.loads(aliases)
            except Exception:
                aliases = [aliases]
        item = {
            "item_id": str(entity.get("id") or entity.get("name")),
            "name": entity.get("name") or entity.get("id"),
            "type": entity.get("type", "Item"),
            "title": meta.get("title") or entity.get("name") or "",
            "display_name": (
                f"{meta.get('title') or entity.get('name') or ''}"
                f"（{meta.get('seller') or meta.get('seller_alias') or ''}）"
                if (meta.get("seller") or meta.get("seller_alias"))
                else (meta.get("title") or entity.get("name") or "")
            ),
            "canonical_title": meta.get("canonical_title") or meta.get("canonical") or "",
            "edition": meta.get("edition", ""),
            "seller_alias": meta.get("seller") or meta.get("seller_alias") or "",
            "category": meta.get("category", ""),
            "status": meta.get("status", "available"),
            "status_label": meta.get("status_label", ""),
            "price": meta.get("price"),
            "price_min": meta.get("price_min"),
            "price_max": meta.get("price_max"),
            "condition": meta.get("condition", ""),
            "location": meta.get("location", ""),
            "listing_ids": meta.get("listing_ids") or [],
            "message_ids": meta.get("message_ids") or [],
            "first_seen": meta.get("first_seen", ""),
            "last_seen": meta.get("last_seen", ""),
            "aliases": aliases,
            "source": meta.get("source", ""),
            "quote": meta.get("quote", ""),
            "contact": meta.get("contact", ""),
            "job_title": meta.get("job_title", ""),
            "company": meta.get("company", ""),
            "salary": meta.get("salary", ""),
            "headcount": meta.get("headcount"),
            "deadline": meta.get("deadline", ""),
            "event_time": meta.get("event_time", ""),
            "event_location": meta.get("event_location", ""),
            "missing": meta.get("missing"),
            "merge_count": meta.get("merge_count", 0),
            "source_listing_ids": meta.get("source_listing_ids") or [],
            "metadata": meta,
        }
        return item

    def items(self) -> List[Dict[str, Any]]:
        return [self._norm_item(e) for e in self.entities_by_type("Item")]

    def get_item(self, key: str) -> Optional[Dict[str, Any]]:
        key = (key or "").strip()
        items = self.items()
        for it in items:
            if key in (it["item_id"], it["name"], it["title"]):
                return it
        # 模糊匹配标题
        matches = [it for it in items if key and (key in it["title"] or it["title"] in key)]
        if len(matches) == 1:
            return matches[0]
        return None

    def item_matches(self, key: str) -> List[Dict[str, Any]]:
        key = (key or "").strip()
        return [it for it in self.items() if key and key in it["title"]]

    def status_from_neighbors(self, item_id: str) -> str:
        """用 ContextGraph.get_neighbors 读取物品状态节点。"""
        for n in self.neighbors(item_id, hops=1):
            if n.get("type") == "Status":
                return n.get("content") or n.get("id") or ""
        return ""

    @staticmethod
    def _bigrams(text: str) -> set:
        text = re.sub(r"\s+", "", (text or "").lower())
        if len(text) <= 1:
            return {text} if text else set()
        return {text[i:i + 2] for i in range(len(text) - 1)}

    def _item_score(self, item: Dict[str, Any], terms: Sequence[str]) -> Tuple[float, List[str]]:
        text = " ".join([
            item.get("title", ""), item.get("canonical_title", ""), item.get("name", ""),
            " ".join(item.get("aliases") or []), item.get("seller_alias", ""),
            item.get("category", ""), item.get("status_label", ""),
            item.get("location", ""), item.get("company", ""), item.get("job_title", ""),
        ]).lower()
        score, hits = 0.0, []
        for term in terms:
            t = (term or "").strip().lower()
            if not t:
                continue
            if t == item.get("canonical_title", "").lower() or t == item.get("title", "").lower():
                s = 1.0
            elif t in text:
                s = 0.86 + min(len(t) / 40.0, 0.1)
            else:
                a, b = self._bigrams(t), self._bigrams(text[:120])
                j = len(a & b) / max(1, len(a | b))
                s = 0.55 * j if j >= 0.30 else 0.0
            if s > score:
                score = s
            if s > 0:
                hits.append(term)
        return score, hits

    def search_items(self, terms: Sequence[str], include_sold: bool = True,
                     top_k: int = 50) -> List[Dict[str, Any]]:
        """物品检索：ContextGraph.find_nodes 直接命中 + get_neighbors 图扩展。"""
        if not self.cg:
            return []
        try:
            nodes = self.cg.find_nodes(node_type="Item")
        except Exception:
            nodes = []
        if not nodes:
            return []
        norm = [self._norm_item(n) for n in nodes]
        scores: Dict[str, float] = {}
        hits_map: Dict[str, List[str]] = {}
        via: Dict[str, str] = {}
        direct_ids: List[str] = []
        for item in norm:
            s, hits = self._item_score(item, terms)
            if s > 0:
                scores[item["item_id"]] = s
                hits_map[item["item_id"]] = hits
                direct_ids.append(item["item_id"])
                via[item["item_id"]] = "direct"

        # 图扩展 1：物品节点的一跳邻居（同类、卖家、状态）
        for iid in sorted(direct_ids, key=lambda x: scores.get(x, 0), reverse=True)[:8]:
            for n in self.neighbors(iid, hops=1):
                nid = str(n.get("id"))
                if n.get("type") == "Item" and nid not in scores:
                    scores[nid] = 0.35
                    hits_map[nid] = []
                    via[nid] = f"graph_neighbor:{iid}"

        # 图扩展 2：查询命中 Category / Seller / Status 时扩展到相邻物品
        for node in self.cg.find_nodes():
            if node.get("type") not in ("Category", "Seller", "Status"):
                continue
            content = str(node.get("content") or "")
            if any((t and (t in content or content in t)) for t in terms):
                for n in self.neighbors(str(node.get("id")), hops=1):
                    nid = str(n.get("id"))
                    if n.get("type") == "Item":
                        scores[nid] = max(scores.get(nid, 0.0), 0.45)
                        hits_map.setdefault(nid, [])
                        via.setdefault(nid, f"graph_via:{content}")

        by_id = {it["item_id"]: it for it in norm}
        out: List[Dict[str, Any]] = []
        for iid, s in scores.items():
            item = by_id.get(iid)
            if not item:
                continue
            if not include_sold and item.get("status") != "available":
                continue
            item = dict(item)
            item["score"] = round(float(s), 4)
            item["match_terms"] = hits_map.get(iid, [])
            item["via_graph"] = via.get(iid, "")
            out.append(item)
        out.sort(key=lambda x: (-x["score"], x.get("first_seen", "")))
        return out[:top_k]

    def graph_neighbors_brief(self, item_id: str) -> List[Dict[str, Any]]:
        return [
            {"id": n.get("id"), "type": n.get("type"), "content": n.get("content"),
             "relationship": n.get("relationship"), "weight": n.get("weight")}
            for n in self.neighbors(item_id, hops=1)
        ]

    # ------------------------------------------------------------------
    # 导出：JSON / RDF / GraphML
    # ------------------------------------------------------------------
    def export_all(self) -> None:
        if not self.kg.get("entities"):
            return
        out = self.knowledge_dir
        try:
            JSONExporter(ensure_ascii=False).export_knowledge_graph(self.kg, out / "kg_export.json")
        except Exception:
            (out / "kg_export.json").write_text(json.dumps(self.kg, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            sem_logger = logging.getLogger("semantica")
            old_level = sem_logger.level
            sem_logger.setLevel(logging.ERROR)
            try:
                RDFExporter().export_knowledge_graph(
                    self.kg, out / "kg.ttl", format="turtle", metadata_terms=SEMANTICA_METADATA_TERMS,
                )
            finally:
                sem_logger.setLevel(old_level)
        except Exception:
            pass
        try:
            GraphExporter().export_knowledge_graph(self.kg, out / "kg.graphml", format="graphml")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 检索：BM25 + Semantica 图扩展
    # ------------------------------------------------------------------
    def _tokenize(self, text: str) -> List[str]:
        text = (text or "").lower()
        tokens = re.findall(r"[a-z0-9_./-]+", text)
        for run in re.findall(r"[一-鿿]+", text):
            tokens.extend(run[i:i + 2] for i in range(max(0, len(run) - 1)))
            if len(run) == 1:
                tokens.append(run)
        return tokens

    def _build_bm25(self) -> None:
        docs = [self._tokenize(c.text) for c in self.chunks]
        self._bm25 = _BM25(docs)

    def _candidate_nodes(self, query: str) -> List[Dict[str, Any]]:
        if not self.cg:
            return []
        q = (query or "").lower()
        found = []
        for node in self.cg.find_nodes():
            content = str(node.get("content") or "").lower()
            if content and (content in q or q in content):
                found.append(node)
        return found

    def search(self, query: str, top_k: int = 5, expand: bool = True) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []
        query_terms = self._tokenize(query)
        # Semantica 图扩展：命中节点本身 + 一跳邻居一起加入查询词
        if expand and self.cg:
            extra_terms = []
            for node in self._candidate_nodes(query):
                extra_terms.append(str(node.get("content") or ""))
                extra_terms.extend(str(n.get("content", "")) for n in self.neighbors(node["id"], hops=1))
            if extra_terms:
                query_terms.extend(self._tokenize(" ".join(extra_terms)))
        scores = self._bm25.scores(query_terms)
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)[:top_k]
        out = []
        for i in ranked:
            c = self.chunks[i]
            out.append({
                "score": round(float(scores[i]), 4), "text": c.text,
                "source": c.source, "title": c.title, "page": c.page,
                "section": c.section, "paragraph": c.paragraph, "chunk_id": c.id,
            })
        return out


class _BM25:
    """轻量 BM25（中文 bigram + 英文/数字 token）。"""

    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(1, self.n)
        self.freqs = [Counter(d) for d in docs]
        df = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: List[str]) -> List[float]:
        out = []
        for i, freq in enumerate(self.freqs):
            dl = len(self.docs[i])
            s = 0.0
            for t in query:
                if t not in freq:
                    continue
                tf = freq[t]
                s += self.idf.get(t, 0.0) * (tf * (self.k1 + 1)) / (
                    tf + self.k1 * (1 - self.b + self.b * dl / max(1e-9, self.avgdl))
                )
            out.append(s)
        return out
