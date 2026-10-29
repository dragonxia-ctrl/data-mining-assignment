# -*- coding: utf-8 -*-
"""Semantica 知识层：建图、校验、图查询、图分析、溯源与导出。

本文件保留 Semantica 作为唯一知识图谱实现：FileIngestor/TextSplitter 读入
汇编，GraphBuilder 建图并合并实体，GraphValidator 校验，CentralityCalculator /
GraphAnalyzer / CommunityDetector 做图分析，ContextGraph 负责邻居/路径查询与
Agent 决策审计，ProvenanceManager 负责“公式—变量—条件—页码—引文”血链，
JSON/RDF/GraphML/CSV 导出交给 Semantica 的 Exporter。
"""
from __future__ import annotations

import gc
import json
import logging
import math
import re
import time
import warnings
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from semantica.context import ContextGraph
from semantica.export import CSVExporter, GraphExporter, JSONExporter, RDFExporter
from semantica.ingest import FileIngestor
from semantica.kg import (
    CentralityCalculator, CommunityDetector, GraphAnalyzer, GraphBuilder, GraphValidator,
)
from semantica.provenance import ProvenanceManager
from semantica.split import TextSplitter

from .config import (
    MANUAL_DOC_ID, MANUAL_PATH, MANUAL_TITLE, NAMESPACE, SOURCES_PATH,
)
from .extract import (
    build_graph_payload, extraction_summary, load_formulas, split_manual_pages,
    validate_against_manual,
)
from .jsonutil import dumps as _json_dumps, write_json

logging.getLogger("semantica").setLevel(logging.ERROR)

SEMANTICA_METADATA_TERMS = {
    "page": "https://semantica.dev/ns#page",
    "section": "https://semantica.dev/ns#section",
    "chapter": "https://semantica.dev/ns#chapter",
    "quote": "https://semantica.dev/ns#quote",
    "source": "https://semantica.dev/ns#sourceDocument",
    "document": "https://semantica.dev/ns#documentTitle",
    "formula_id": "https://semantica.dev/ns#formulaId",
    "symbol": "https://semantica.dev/ns#symbol",
    "unit": "https://semantica.dev/ns#unit",
    "condition_id": "https://semantica.dev/ns#conditionId",
    "text": "https://semantica.dev/ns#conditionText",
    "confidence": "https://semantica.dev/ns#confidence",
    "alias": "https://semantica.dev/ns#alias",
    "label": "https://semantica.dev/ns#label",
    "min": "https://semantica.dev/ns#minimum",
    "max": "https://semantica.dev/ns#maximum",
    "description": "https://semantica.dev/ns#description",
    "name": "https://semantica.dev/ns#entityName",
    "display": "https://semantica.dev/ns#display",
    "expression": "https://semantica.dev/ns#expression",
    "output_symbol": "https://semantica.dev/ns#outputSymbol",
    "role": "https://semantica.dev/ns#role",
    "reason": "https://semantica.dev/ns#reason",
    "kind": "https://semantica.dev/ns#kind",
    "url": "https://semantica.dev/ns#sourceUrl",
    "revision": "https://semantica.dev/ns#revision",
    "license": "https://semantica.dev/ns#license",
    "category": "https://semantica.dev/ns#category",
}

PAGE_MARKER_RE = re.compile(r"<!--\s*page:\s*(\d+)\s*-->", re.IGNORECASE)
SOURCE_MARKER_RE = re.compile(r"<!--\s*source:\s*([^>]+?)\s*-->", re.IGNORECASE)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
PAGE_QUOTE_RE = re.compile(r"^>\s*示例页码：.*$", re.MULTILINE)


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
    """Semantica 支撑的知识库。"""

    def __init__(self, root: Path, namespace: str = NAMESPACE):
        self.root = Path(root)
        self.namespace = namespace
        self.knowledge_dir = self.root / "data" / "knowledge"
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.kg_path = self.knowledge_dir / "kg.json"
        self.cg_path = self.knowledge_dir / "context_graph.json"
        self.prov_path = self.knowledge_dir / "provenance.db"
        self.chunks_path = self.knowledge_dir / "chunks.jsonl"
        self.kg: Dict[str, Any] = {"entities": [], "relationships": [], "metadata": {}}
        self.chunks: List[Chunk] = []
        self.cg: Optional[ContextGraph] = None
        self.prov: Optional[ProvenanceManager] = None
        self.centrality: Dict[str, Any] = {}
        self.centrality_all: Dict[str, Any] = {}
        self.analysis: Dict[str, Any] = {}
        self.communities: Dict[str, Any] = {}
        self.validation: Dict[str, Any] = {}
        self.build_report: Dict[str, Any] = {}
        self._bm25: Optional["_BM25"] = None
        self._tfidf: Optional["_CharTfidf"] = None
        self._load()

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def _safe_unlink(self, path: Path) -> None:
        for attempt in range(4):
            try:
                path.unlink()
                return
            except FileNotFoundError:
                return
            except PermissionError:
                gc.collect()
                time.sleep(0.05 * (attempt + 1))
        try:
            path.unlink()
        except FileNotFoundError:
            pass

    def _load(self) -> None:
        if self.kg_path.exists():
            try:
                self.kg = json.loads(self.kg_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self.kg = {"entities": [], "relationships": [], "metadata": {}}
        if self.chunks_path.exists():
            try:
                rows = [json.loads(x) for x in self.chunks_path.read_text(encoding="utf-8").splitlines() if x.strip()]
                self.chunks = [Chunk(**row) for row in rows]
            except (json.JSONDecodeError, OSError, TypeError):
                self.chunks = []
        self._build_indexes()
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
        self.prov = None
        self.cg = None
        gc.collect()
        names = [
            "kg.json", "kg_export.json", "kg.ttl", "kg.graphml", "kg.csv",
            "kg_entities.csv", "kg_relationships.csv", "context_graph.json",
            "provenance.db", "provenance.db-wal", "provenance.db-shm", "chunks.jsonl",
            "extraction_backup.json", "build_report.json", "eval_index.json",
        ]
        for name in names:
            self._safe_unlink(self.knowledge_dir / name)
        self.kg = {"entities": [], "relationships": [], "metadata": {}}
        self.chunks = []
        self.cg = ContextGraph(advanced_analytics=True)
        self.prov = ProvenanceManager(storage_path=str(self.prov_path))
        self.centrality = {}
        self.centrality_all = {}
        self.analysis = {}
        self.communities = {}
        self.validation = {}
        self.build_report = {}
        self._bm25 = None
        self._tfidf = None

    def save(self) -> None:
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.kg_path, self.kg)
        if self.cg is not None:
            self.cg.save_to_file(self.cg_path)

    # ------------------------------------------------------------------
    # 摄入与切块（Semantica FileIngestor + TextSplitter）
    # ------------------------------------------------------------------
    def ingest_manual(self, path: Path | None = None, title: str = MANUAL_TITLE,
                      doc_id: str = MANUAL_DOC_ID, chunk_size: int = 650,
                      chunk_overlap: int = 70) -> List[Chunk]:
        """调用 FileIngestor 读汇编，按页标记切分后用 TextSplitter 分块。"""
        path = Path(path or MANUAL_PATH).resolve()
        text = ""
        ingest_meta: Dict[str, Any] = {}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                file_obj = FileIngestor().ingest_file(str(path))
            text = getattr(file_obj, "text", "") or ""
            ingest_meta = {
                "file_type": str(getattr(file_obj, "file_type", "") or ""),
                "metadata": dict(getattr(file_obj, "metadata", {}) or {}),
            }
        except Exception as exc:
            ingest_meta = {"ingestor_warning": f"{type(exc).__name__}: {exc}"}
        if not text.strip() or not PAGE_MARKER_RE.search(text):
            text = path.read_text(encoding="utf-8", errors="replace")
            ingest_meta["fallback"] = "FileIngestor 未返回可用 Markdown 文本，回退到 UTF-8 直接读取"

        try:
            source = str(path.relative_to(self.root)).replace("\\", "/")
        except ValueError:
            source = str(path)

        pages = split_manual_pages(text)
        splitter = TextSplitter(method="recursive", chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        out: List[Chunk] = []
        for page_no in sorted(pages):
            page_text = pages[page_no]
            clean = PAGE_QUOTE_RE.sub("", page_text).strip()
            source_ids = [s.strip() for s in SOURCE_MARKER_RE.findall(clean)]
            headings = [m.group(2).strip() for m in HEADING_RE.finditer(clean)]
            section = max(headings, key=lambda h: h.count(".")) if headings else ""
            pieces = splitter.split(clean) if clean else []
            for i, piece in enumerate(pieces):
                piece_text = getattr(piece, "text", str(piece)).strip()
                if not piece_text:
                    continue
                out.append(Chunk(
                    id=f"{doc_id}:p{page_no}:{i}", doc_id=doc_id, title=title,
                    text=piece_text, source=source, page=page_no, section=section,
                    paragraph=i + 1,
                    metadata={
                        "page_marker": page_no, "document": title,
                        "source_ids": source_ids, "section": section,
                        **ingest_meta,
                    },
                ))
        self.chunks = out
        self.chunks_path.write_text(
            "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in self.chunks),
            encoding="utf-8",
        )
        self._build_indexes()
        return out

    # ------------------------------------------------------------------
    # 建图与 Semantica 分析
    # ------------------------------------------------------------------
    def build(self, entities: Sequence[Dict[str, Any]], relationships: Sequence[Dict[str, Any]],
              similarity_threshold: float = 0.95) -> Dict[str, Any]:
        """使用 Semantica GraphBuilder 建图；失败时保留抽取结果。"""
        backup = {
            "entities": list(entities), "relationships": list(relationships),
            "metadata": {
                "extractor": "src.extract.build_graph_payload",
                "note": "Semantica GraphBuilder 前的领域抽取备份",
            },
        }
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.knowledge_dir / "extraction_backup.json", backup)
        try:
            self.kg = GraphBuilder(
                merge_entities=True,
                enable_temporal=True,
                entity_resolution={"similarity_threshold": similarity_threshold},
            ).build({"entities": list(entities), "relationships": list(relationships)})
        except Exception as exc:
            raise RuntimeError(
                "Semantica GraphBuilder 构建失败；原始抽取已保存到 "
                f"data/knowledge/extraction_backup.json。底层错误：{type(exc).__name__}: {exc}"
            ) from exc
        self._sync_context_graph()
        self._rebuild_provenance()
        self.analyze()
        self.save()
        self.export_all()
        self.build_report = {
            "semantica_version": _semantica_version(),
            "graph_builder": {
                "merge_entities": True, "enable_temporal": True,
                "entity_resolution": {"similarity_threshold": similarity_threshold},
            },
            "entities": len(self.kg.get("entities", [])),
            "relationships": len(self.kg.get("relationships", [])),
            "chunks": len(self.chunks),
            "entity_types": _count_by(self.kg.get("entities", []), "type"),
            "relationship_types": _count_by(self.kg.get("relationships", []), "type"),
            "centrality_top": (self.stats().get("top_nodes") or [])[:15],
            "centrality_all": self.centrality_all,
            "communities": self.communities,
            "validation": self.validation,
            "metrics": (self.analysis or {}).get("metrics", {}),
            "provenance": self.provenance_statistics(),
        }
        return self.kg

    def build_from_source(self) -> Dict[str, Any]:
        """完整重建：重置 -> 读汇编/公式卡 -> Semantica 建图 -> 导出。"""
        self.reset()
        cards = load_formulas()
        validate_against_manual(cards)
        chunks = self.ingest_manual()
        entities, relationships = build_graph_payload(cards)
        summary = extraction_summary(cards, entities, relationships)
        self.build(entities, relationships)
        self.build_report.update({
            "pipeline": (
                "FileIngestor -> TextSplitter -> rule extraction -> GraphBuilder -> "
                "GraphValidator -> ContextGraph -> ProvenanceManager -> exporters"
            ),
            "extraction": summary,
            "chunks": len(chunks),
            "knowledge_files": sorted(p.name for p in self.knowledge_dir.iterdir() if p.is_file()),
            "manual_pages": len(split_manual_pages(MANUAL_PATH.read_text(encoding="utf-8"))),
        })
        write_json(self.knowledge_dir / "build_report.json", self.build_report)
        return self.build_report

    def _sync_context_graph(self) -> None:
        self.cg = ContextGraph(advanced_analytics=True)
        nodes = []
        for e in self.kg.get("entities", []):
            eid = str(e.get("id") or e.get("name"))
            nodes.append({
                "id": eid, "type": e.get("type", "ENTITY"),
                "content": e.get("name") or eid,
                "metadata": e.get("metadata") or {},
            })
        if nodes:
            self.cg.add_nodes(nodes)
        edges = []
        for r in self.kg.get("relationships", []):
            src = str(r.get("source") or r.get("source_id"))
            tgt = str(r.get("target") or r.get("target_id"))
            if not src or not tgt:
                continue
            edges.append({
                "source_id": src, "target_id": tgt,
                "type": r.get("type", "RELATED_TO"),
                "weight": float(r.get("confidence", 1.0)),
                "properties": r.get("metadata") or {},
            })
        if edges:
            self.cg.add_edges(edges)
        self._sync_context_graph_timestamp = time.time()

    def _rebuild_provenance(self) -> None:
        self.prov = None
        gc.collect()
        for suffix in ("", "-wal", "-shm"):
            self._safe_unlink(Path(str(self.prov_path) + suffix))
        self.prov = ProvenanceManager(storage_path=str(self.prov_path))
        for e in self.kg.get("entities", []):
            meta = e.get("metadata") or {}
            source = str(meta.get("source") or "data/raw/library/摄影光学与曝光计算资料汇编.md")
            page = meta.get("page", "")
            location = f"p{page}" if page != "" else str(meta.get("section") or "")
            self.prov.track_entity(
                entity_id=str(e.get("id") or e.get("name")),
                entity_type=e.get("type", "ENTITY"),
                source=source,
                source_location=location,
                source_quote=str(meta.get("quote", "")),
                confidence=float(e.get("confidence", 0.95)),
                metadata={
                    "section": meta.get("section", ""), "chapter": meta.get("chapter", ""),
                    "formula_id": meta.get("formula_id", ""), "page": page,
                    "url": meta.get("url", ""), "revision": meta.get("revision", ""),
                },
            )
        # 关系级血链：重点记录 公式->来源、公式->变量、公式->条件、公式->类别
        for r in self.kg.get("relationships", []):
            rtype = str(r.get("type", ""))
            if rtype not in {"CITES", "HAS_VARIABLE", "APPLIES_WHEN", "BELONGS_TO", "USES_CONSTANT", "DEPENDS_ON"}:
                continue
            meta = r.get("metadata") or {}
            rid = f"{r.get('source')}->{r.get('target')}:{rtype}"
            try:
                self.prov.track_relationship(
                    relationship_id=rid,
                    source=str(meta.get("source") or "data/raw/library/摄影光学与曝光计算资料汇编.md"),
                    metadata={
                        "type": rtype, "source": r.get("source"), "target": r.get("target"),
                        "confidence": r.get("confidence", 0.9), **meta,
                    },
                )
            except Exception:
                continue

    def analyze(self) -> Dict[str, Any]:
        if not self.kg.get("entities"):
            self.centrality, self.centrality_all, self.analysis = {}, {}, {}
            return {}
        try:
            self.centrality = CentralityCalculator().calculate_degree_centrality(self.kg)
        except Exception:
            self.centrality = {}
        try:
            self.centrality_all = CentralityCalculator().calculate_all_centrality(
                self.kg, centrality_types=["degree", "betweenness", "closeness", "eigenvector", "pagerank"]
            )
        except Exception as exc:
            self.centrality_all = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            self.analysis = GraphAnalyzer().analyze_graph(self.kg)
        except Exception as exc:
            self.analysis = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            self.communities = CommunityDetector().detect_communities(self.kg, algorithm="louvain")
        except Exception as exc:
            self.communities = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            self.validation = GraphValidator().validate(self.kg).to_dict()
        except Exception as exc:
            self.validation = {"error": f"{type(exc).__name__}: {exc}"}
        return {"centrality": self.centrality, "centrality_all": self.centrality_all,
                "analysis": self.analysis, "communities": self.communities,
                "validation": self.validation}

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def find_node(self, name: str) -> Optional[Dict[str, Any]]:
        if not self.cg:
            return None
        needle = str(name).strip().lower()
        for node in self.cg.find_nodes():
            if str(node.get("content", "")).lower() == needle or str(node.get("id", "")).lower() == needle:
                return node
        for node in self.cg.find_nodes():
            if needle and needle in str(node.get("content", "")).lower():
                return node
        return None

    def neighbors(self, node_id: str, hops: int = 1,
                  relationship_types: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if not self.cg:
            return []
        try:
            return self.cg.get_neighbors(node_id, hops=hops, relationship_types=relationship_types)
        except Exception:
            return []

    def formula_graph_id(self, formula_id: str) -> str:
        if str(formula_id).startswith("FORMULA:"):
            return str(formula_id)
        return f"FORMULA:{formula_id}"

    def formula_neighbors(self, formula_id: str, hops: int = 1) -> List[Dict[str, Any]]:
        return self.neighbors(self.formula_graph_id(formula_id), hops=hops)

    def formula_context(self, formula_id: str) -> Dict[str, Any]:
        fid = self.formula_graph_id(formula_id)
        neigh = self.formula_neighbors(formula_id, hops=1)
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for item in neigh:
            grouped[str(item.get("type", "ENTITY"))].append(item)
        return {"formula_graph_id": fid, "neighbors": neigh, "grouped": dict(grouped)}

    def source_for_formula(self, formula_id: str) -> Dict[str, Any]:
        fid = self.formula_graph_id(formula_id)
        for item in self.neighbors(fid, hops=1, relationship_types=["CITES"]):
            if item.get("type") == "SOURCE":
                meta = item.get("metadata") or {}
                return {
                    "page": meta.get("page"), "section": meta.get("section", ""),
                    "chapter": meta.get("chapter", ""), "content": item.get("content", ""),
                    "url": meta.get("url", ""), "revision": meta.get("revision", ""),
                    "quote": meta.get("quote", ""),
                }
        entity = self.find_entity(fid)
        meta = (entity or {}).get("metadata", {})
        return {"page": meta.get("page"), "section": meta.get("section", ""),
                "chapter": meta.get("chapter", ""), "url": meta.get("url", ""),
                "revision": meta.get("revision", ""), "quote": meta.get("quote", "")}

    def find_entity(self, entity_id: str) -> Optional[Dict[str, Any]]:
        target = str(entity_id)
        for e in self.kg.get("entities", []):
            if str(e.get("id")) == target:
                return e
        return None

    def provenance(self, entity_id: str) -> Dict[str, Any]:
        if not self.prov:
            return {}
        eid = self.formula_graph_id(entity_id) if entity_id in self.formula_ids() else str(entity_id)
        try:
            return self.prov.get_lineage(eid)
        except Exception as exc:
            return {"entity_id": eid, "error": f"{type(exc).__name__}: {exc}", "lineage_chain": []}

    def provenance_statistics(self) -> Dict[str, Any]:
        if not self.prov:
            return {}
        try:
            stats = self.prov.get_statistics()
        except Exception as exc:
            stats = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            stats["integrity"] = self.prov.verify_chain()
        except Exception as exc:
            stats["integrity"] = {"error": f"{type(exc).__name__}: {exc}"}
        return stats

    def formula_ids(self) -> List[str]:
        return [str(e.get("metadata", {}).get("formula_id")) for e in self.kg.get("entities", [])
                if e.get("type") == "FORMULA" and e.get("metadata", {}).get("formula_id")]

    def graph_path(self, source: str, target: str, max_hops: int = 4) -> Dict[str, Any]:
        """在 ContextGraph 上做 BFS，返回两个节点之间的最短路径。"""
        if not self.cg:
            return {"ok": False, "error": "ContextGraph 未加载", "path": []}
        src = self.formula_graph_id(source) if source in self.formula_ids() else source
        dst = self.formula_graph_id(target) if target in self.formula_ids() else target
        if not self.cg.has_node(src) or not self.cg.has_node(dst):
            return {"ok": False, "error": "节点不存在", "path": []}
        queue = deque([(src, [src])])
        seen = {src}
        while queue:
            node, path = queue.popleft()
            if node == dst:
                return {"ok": True, "path": path, "hops": len(path) - 1}
            if len(path) - 1 >= max_hops:
                continue
            for n in self.neighbors(node, hops=1):
                nid = str(n.get("id"))
                if nid and nid not in seen:
                    seen.add(nid)
                    queue.append((nid, path + [nid]))
        return {"ok": False, "error": f"{max_hops} 跳内未找到路径", "path": []}

    def related_formulas(self, formula_id: str, limit: int = 8) -> List[Dict[str, Any]]:
        out = []
        for n in self.formula_neighbors(formula_id, hops=1):
            if n.get("type") == "FORMULA" and n.get("id") != self.formula_graph_id(formula_id):
                out.append({"id": n.get("id"), "name": n.get("content"), "relationship": n.get("relationship")})
        return out[:limit]

    def record_decision(self, category: str, scenario: str, reasoning: str,
                        outcome: str, confidence: float, entities: List[str],
                        metadata: Optional[Dict[str, Any]] = None) -> str:
        if not self.cg:
            return ""
        try:
            return self.cg.record_decision(
                category=category, scenario=scenario, reasoning=reasoning,
                outcome=outcome, confidence=float(confidence), entities=entities,
                decision_maker="semantica-agent", metadata=metadata or {},
            )
        except Exception:
            return ""

    def stats(self) -> Dict[str, Any]:
        entity_types = _count_by(self.kg.get("entities", []), "type")
        rel_types = _count_by(self.kg.get("relationships", []), "type")
        type_by_id = {str(e.get("id")): e.get("type") for e in self.kg.get("entities", [])}
        rankings = []
        for item in (self.centrality.get("rankings") or [])[:20]:
            rankings.append({
                "node": item.get("node"), "score": item.get("score"),
                "type": type_by_id.get(item.get("node"), "UNKNOWN"),
            })
        category_rows = []
        for e in self.kg.get("entities", []):
            if e.get("type") == "CATEGORY":
                category_rows.append({
                    "category": e.get("metadata", {}).get("category", ""),
                    "name": e.get("name"), "formula_count": len(e.get("metadata", {}).get("formula_ids", []) or []),
                })
        return {
            "entities": len(self.kg.get("entities", [])),
            "relationships": len(self.kg.get("relationships", [])),
            "entity_types": entity_types,
            "relationship_types": rel_types,
            "top_nodes": rankings,
            "metrics": (self.analysis or {}).get("metrics", {}),
            "centrality_all": self.centrality_all,
            "communities": self.communities,
            "validation": self.validation,
            "categories": sorted(category_rows, key=lambda x: x["category"]),
            "chunks": len(self.chunks),
            "manual_pages": len(split_manual_pages(MANUAL_PATH.read_text(encoding="utf-8"))) if MANUAL_PATH.exists() else 0,
            "centrality_method": "CentralityCalculator.calculate_all_centrality",
            "graph_analyzer": "GraphAnalyzer.analyze_graph",
            "community_detector": "CommunityDetector.detect_communities(louvain)",
            "graph_validator": "GraphValidator.validate",
        }

    # ------------------------------------------------------------------
    # 导出
    # ------------------------------------------------------------------
    def export_all(self) -> None:
        if not self.kg.get("entities"):
            return
        out = self.knowledge_dir
        write_json(self.kg_path, self.kg)
        JSONExporter(ensure_ascii=False).export_knowledge_graph(self.kg, out / "kg_export.json")
        RDFExporter().export_knowledge_graph(
            self.kg, out / "kg.ttl", format="turtle", metadata_terms=SEMANTICA_METADATA_TERMS,
        )
        GraphExporter().export_knowledge_graph(self.kg, out / "kg.graphml", format="graphml")
        try:
            CSVExporter().export_entities(self.kg.get("entities", []), out / "kg_entities.csv")
            CSVExporter().export_relationships(self.kg.get("relationships", []), out / "kg_relationships.csv")
        except Exception:
            pass
        if self.cg is not None:
            self.cg.save_to_file(self.cg_path)

    # ------------------------------------------------------------------
    # 检索：BM25 + 字符 TF-IDF + ContextGraph 图扩展
    # ------------------------------------------------------------------
    def _tokenize(self, text: str) -> List[str]:
        text = (text or "").lower()
        tokens = re.findall(r"[a-z0-9_./-]+", text)
        for run in re.findall(r"[一-鿿]+", text):
            tokens.extend(run[i:i + 2] for i in range(max(0, len(run) - 1)))
            if len(run) == 1:
                tokens.append(run)
        return tokens

    def _build_indexes(self) -> None:
        docs = [self._tokenize(c.text) for c in self.chunks]
        self._bm25 = _BM25(docs) if docs else None
        self._tfidf = _CharTfidf([c.text for c in self.chunks]) if self.chunks else None

    def _candidate_nodes(self, query: str) -> List[Dict[str, Any]]:
        if not self.cg:
            return []
        q = (query or "").lower()
        found = []
        for node in self.cg.find_nodes():
            content = str(node.get("content") or "").lower()
            if content and (content in q or q in content) and len(content) >= 2:
                found.append(node)
            else:
                meta = node.get("metadata") or {}
                for alias in _as_list(meta.get("aliases")):
                    if alias and alias.lower() in q:
                        found.append(node)
                        break
        seen = set()
        unique = []
        for n in found:
            if n["id"] not in seen:
                seen.add(n["id"])
                unique.append(n)
        return unique

    def graph_expansion_terms(self, query: str, hops: int = 1) -> List[str]:
        terms: List[str] = []
        for node in self._candidate_nodes(query):
            terms.append(str(node.get("content") or ""))
            for n in self.neighbors(str(node["id"]), hops=hops):
                terms.append(str(n.get("content") or ""))
        return terms

    def search(self, query: str, top_k: int = 5, expand: bool = True) -> List[Dict[str, Any]]:
        """BM25 + 字符 TF-IDF + 图扩展的混合分块检索。"""
        if not self.chunks or not self._bm25:
            return []
        query_terms = self._tokenize(query)
        if expand and self.cg:
            extra = self.graph_expansion_terms(query, hops=1)
            if extra:
                query_terms.extend(self._tokenize(" ".join(extra)))
        bm25 = self._bm25.scores(query_terms)
        tfidf = self._tfidf.scores(query) if self._tfidf else [0.0] * len(self.chunks)
        max_bm25 = max(bm25) or 1.0
        max_tfidf = max(tfidf) or 1.0
        graph_nodes = {str(n.get("content") or "").lower() for n in self._candidate_nodes(query)}
        combined = []
        for i, c in enumerate(self.chunks):
            graph_bonus = 0.0
            text_lower = c.text.lower()
            for term in graph_nodes:
                if len(term) >= 2 and term in text_lower:
                    graph_bonus += 0.05
            score = 0.62 * (bm25[i] / max_bm25) + 0.33 * (tfidf[i] / max_tfidf) + min(0.05, graph_bonus)
            combined.append(score)
        ranked = sorted(range(len(self.chunks)), key=lambda i: combined[i], reverse=True)[:top_k]
        out = []
        for i in ranked:
            c = self.chunks[i]
            out.append({
                "score": round(float(combined[i]), 4),
                "bm25": round(float(bm25[i]), 4),
                "tfidf": round(float(tfidf[i]), 4),
                "text": c.text, "source": c.source, "title": c.title,
                "page": c.page, "section": c.section, "paragraph": c.paragraph,
                "chunk_id": c.id, "source_ids": (c.metadata or {}).get("source_ids", []),
            })
        return out

    def formula_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """基于公式图节点的别名/关键词/邻居匹配，返回候选公式。"""
        if not self.cg:
            return []
        q = (query or "").lower()
        results = []
        for node in self.cg.find_nodes(node_type="FORMULA"):
            meta = node.get("metadata") or {}
            aliases = [str(node.get("content") or "")] + _as_list(meta.get("aliases"))
            keywords = _as_list(meta.get("keywords"))
            score = 0.0
            hits: List[str] = []
            for alias in aliases:
                a = str(alias).lower()
                if a and a in q:
                    score += 3.0 + min(len(a), 16) * 0.08
                    hits.append(str(alias))
            for kw in keywords:
                k = str(kw).lower()
                if k and k in q:
                    score += 1.2
                    hits.append(str(kw))
            if score <= 0:
                continue
            neighbors = self.neighbors(str(node["id"]), hops=1)
            neighbor_labels = [str(n.get("content") or "") for n in neighbors]
            for label in neighbor_labels:
                if len(label) >= 2 and label.lower() in q:
                    score += 0.25
            results.append({
                "formula_id": meta.get("formula_id"), "name": node.get("content"),
                "score": round(score, 4), "hits": _dedupe(hits),
                "graph_neighbors": len(neighbors), "page": meta.get("page"),
                "section": meta.get("section", ""), "graph_id": node.get("id"),
            })
        results.sort(key=lambda x: (x["score"], x.get("page") or 0), reverse=True)
        return results[:top_k]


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


class _CharTfidf:
    """字符 2–3 gram + 英文 token 的 TF-IDF 余弦检索（标准库实现）。"""

    def __init__(self, docs: List[str]):
        self.docs = docs
        self.doc_tokens = [self._tokens(d) for d in docs]
        df = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (f + 1)) + 1 for t, f in df.items()}
        self.vectors = [self._vector(toks) for toks in self.doc_tokens]
        self.norms = [math.sqrt(sum(v * v for v in vec.values())) or 1.0 for vec in self.vectors]

    @staticmethod
    def _tokens(text: str) -> List[str]:
        text = (text or "").lower()
        toks = re.findall(r"[a-z0-9_./-]+", text)
        for run in re.findall(r"[一-鿿]+", text):
            for n in (2, 3):
                toks.extend(run[i:i + n] for i in range(max(0, len(run) - n + 1)))
        return toks

    def _vector(self, toks: List[str]) -> Dict[str, float]:
        counts = Counter(toks)
        return {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in counts.items()}

    def scores(self, query: str) -> List[float]:
        qvec = self._vector(self._tokens(query))
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        out = []
        for vec, norm in zip(self.vectors, self.norms):
            dot = sum(v * vec.get(t, 0.0) for t, v in qvec.items())
            out.append(dot / (qnorm * norm))
        return out


def _semantica_version() -> str:
    try:
        import semantica
        return str(getattr(semantica, "__version__", "0.7.0"))
    except Exception:
        return "0.7.0"


def _count_by(items: Iterable[Dict[str, Any]], key: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for item in items:
        value = str(item.get(key, "UNKNOWN"))
        out[value] = out.get(value, 0) + 1
    return out


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value]
    if isinstance(value, str):
        if not value.strip():
            return []
        if value.startswith("[") and value.endswith("]"):
            try:
                parsed = json.loads(value.replace("'", '"'))
                if isinstance(parsed, list):
                    return [str(v) for v in parsed]
            except Exception:
                pass
        return [value]
    return [str(value)]


def _dedupe(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    for item in items:
        if item not in out:
            out.append(item)
    return out
