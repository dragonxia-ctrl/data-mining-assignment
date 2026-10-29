# -*- coding: utf-8 -*-
"""Semantica 知识层：建图、图查询、图分析、溯源与导出。

本文件由共享模板 `_build/semantica_kb_template.py` 复制后裁剪而成，保留
Semantica 作为唯一知识图谱实现：GraphBuilder 建图并合并实体，ContextGraph
负责邻居查询与 Agent 决策审计，ProvenanceManager 负责“公式—章节—页码—引文”
血链，JSON/RDF/GraphML 导出交给 Semantica 的 Exporter。
"""
from __future__ import annotations

import gc
import json
import logging
import math
import re
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from semantica.context import ContextGraph
from semantica.export import GraphExporter, JSONExporter, RDFExporter
from semantica.ingest import FileIngestor
from semantica.kg import CentralityCalculator, GraphAnalyzer, GraphBuilder
from semantica.provenance import ProvenanceManager
from semantica.split import TextSplitter

from .config import MANUAL_DOC_ID, MANUAL_PATH, MANUAL_TITLE, NAMESPACE, SYNTHETIC_NOTICE
from .extract import build_graph_payload, extraction_summary, load_formulas, validate_against_manual

# 导出器的“未映射 metadata/文件类型”提示属于已知非致命噪声；真正的构建异常
# 仍会以异常向上抛出，不会被这里吞掉。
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
}

PAGE_MARKER_RE = re.compile(r"<!--\s*page:\s*(\d+)\s*-->", re.IGNORECASE)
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
        self.analysis: Dict[str, Any] = {}
        self.build_report: Dict[str, Any] = {}
        self._bm25: Optional["_BM25"] = None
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
            rows = [json.loads(x) for x in self.chunks_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.chunks = [Chunk(**row) for row in rows]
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
        self.prov = None
        self.cg = None
        gc.collect()
        names = ["kg.json", "kg_export.json", "kg.ttl", "kg.graphml", "context_graph.json",
                 "provenance.db", "provenance.db-wal", "provenance.db-shm", "chunks.jsonl",
                 "extraction_backup.json"]
        for name in names:
            self._safe_unlink(self.knowledge_dir / name)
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

    # ------------------------------------------------------------------
    # 摄入与切块（Semantica FileIngestor + TextSplitter）
    # ------------------------------------------------------------------
    def ingest_manual(self, path: Path | None = None, title: str = MANUAL_TITLE,
                      doc_id: str = MANUAL_DOC_ID, chunk_size: int = 650,
                      chunk_overlap: int = 70) -> List[Chunk]:
        """调用 FileIngestor 读手册，按示例页码切分后用 TextSplitter 分块。"""
        path = Path(path or MANUAL_PATH)
        path = path.resolve()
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

        matches = list(PAGE_MARKER_RE.finditer(text))
        pages: List[Tuple[int, str]] = []
        if matches:
            for i, m in enumerate(matches):
                page_no = int(m.group(1))
                start = m.end()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                pages.append((page_no, text[start:end]))
        else:
            pages = [(1, text)]

        splitter = TextSplitter(method="recursive", chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        out: List[Chunk] = []
        last_section = ""
        for page_no, page_text in pages:
            clean = PAGE_QUOTE_RE.sub("", page_text).strip()
            headings = [m.group(2).strip() for m in HEADING_RE.finditer(clean)]
            if headings:
                # 使用页面中最深的标题作为该页分块的小节标签。
                deepest = max(headings, key=lambda h: h.count("."))
                last_section = deepest or headings[-1]
            section = last_section
            pieces = splitter.split(clean) if clean else []
            for i, piece in enumerate(pieces):
                piece_text = getattr(piece, "text", str(piece)).strip()
                if not piece_text:
                    continue
                out.append(Chunk(
                    id=f"{doc_id}:p{page_no}:{i}", doc_id=doc_id, title=title,
                    text=piece_text, source=source, page=page_no, section=section,
                    paragraph=i + 1,
                    metadata={"page_marker": page_no, "document": title, **ingest_meta},
                ))
        self.chunks = out
        self.chunks_path.write_text(
            "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in self.chunks),
            encoding="utf-8",
        )
        self._build_bm25()
        return out

    # ------------------------------------------------------------------
    # 建图与 Semantica 分析
    # ------------------------------------------------------------------
    def build(self, entities: Sequence[Dict[str, Any]], relationships: Sequence[Dict[str, Any]],
              similarity_threshold: float = 0.9) -> Dict[str, Any]:
        """使用 Semantica GraphBuilder 建图；失败时保留抽取结果。"""
        backup = {
            "entities": list(entities),
            "relationships": list(relationships),
            "metadata": {
                "extractor": "src.extract.build_graph_payload",
                "note": "Semantica GraphBuilder 前的领域抽取备份",
            },
        }
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        (self.knowledge_dir / "extraction_backup.json").write_text(
            json.dumps(backup, ensure_ascii=False, indent=2), encoding="utf-8"
        )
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
            "semantica_version": "0.7.0",
            "graph_builder": {
                "merge_entities": True,
                "enable_temporal": True,
                "entity_resolution": {"similarity_threshold": similarity_threshold},
            },
            "entities": len(self.kg.get("entities", [])),
            "relationships": len(self.kg.get("relationships", [])),
            "chunks": len(self.chunks),
            "centrality_top": (self.centrality.get("rankings") or [])[:10],
            "metrics": (self.analysis or {}).get("metrics", {}),
        }
        return self.kg

    def build_from_source(self) -> Dict[str, Any]:
        """完整重建：重置 -> 读手册/公式卡 -> Semantica 建图 -> 导出。"""
        self.reset()
        cards = load_formulas()
        validate_against_manual(cards)
        chunks = self.ingest_manual()
        entities, relationships = build_graph_payload(cards)
        summary = extraction_summary(cards, entities, relationships)
        self.build(entities, relationships)
        self.build_report.update({
            "pipeline": "FileIngestor -> TextSplitter -> rule extraction -> GraphBuilder -> ContextGraph -> ProvenanceManager -> exporters",
            "extraction": summary,
            "chunks": len(chunks),
            "knowledge_files": [p.name for p in self.knowledge_dir.iterdir() if p.is_file()],
        })
        (self.knowledge_dir / "build_report.json").write_text(
            json.dumps(self.build_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return self.build_report

    def _sync_context_graph(self) -> None:
        self.cg = ContextGraph(advanced_analytics=True)
        nodes = []
        for e in self.kg.get("entities", []):
            eid = str(e.get("id") or e.get("name"))
            nodes.append({
                "id": eid,
                "type": e.get("type", "ENTITY"),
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
                "source_id": src,
                "target_id": tgt,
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
            source = str(meta.get("source") or "data/raw/library/摄影曝光与景深计算手册.md")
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
                    "section": meta.get("section", ""),
                    "chapter": meta.get("chapter", ""),
                    "formula_id": meta.get("formula_id", ""),
                    "page": page,
                },
            )

    def analyze(self) -> Dict[str, Any]:
        if not self.kg.get("entities"):
            self.centrality, self.analysis = {}, {}
            return {}
        self.centrality = CentralityCalculator().calculate_degree_centrality(self.kg)
        try:
            self.analysis = GraphAnalyzer().analyze_graph(self.kg)
        except Exception:
            self.analysis = {}
        return {"centrality": self.centrality, "analysis": self.analysis}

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
        """从公式节点出发，用 ContextGraph.get_neighbors 取变量/条件/来源/相关公式。"""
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
                return {
                    "page": (item.get("metadata") or {}).get("page"),
                    "section": (item.get("metadata") or {}).get("section", ""),
                    "chapter": (item.get("metadata") or {}).get("chapter", ""),
                    "content": item.get("content", ""),
                }
        entity = self.find_entity(fid)
        meta = (entity or {}).get("metadata", {})
        return {"page": meta.get("page"), "section": meta.get("section", ""), "chapter": meta.get("chapter", "")}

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

    def formula_ids(self) -> List[str]:
        return [str(e.get("metadata", {}).get("formula_id")) for e in self.kg.get("entities", [])
                if e.get("type") == "FORMULA" and e.get("metadata", {}).get("formula_id")]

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
        entity_types: Dict[str, int] = Counter()
        for e in self.kg.get("entities", []):
            entity_types[str(e.get("type", "ENTITY"))] += 1
        rel_types: Dict[str, int] = Counter()
        for r in self.kg.get("relationships", []):
            rel_types[str(r.get("type", "RELATED_TO"))] += 1
        type_by_id = {str(e.get("id")): e.get("type") for e in self.kg.get("entities", [])}
        rankings = []
        for item in (self.centrality.get("rankings") or [])[:15]:
            rankings.append({
                "node": item.get("node"),
                "score": item.get("score"),
                "type": type_by_id.get(item.get("node"), "UNKNOWN"),
            })
        return {
            "entities": len(self.kg.get("entities", [])),
            "relationships": len(self.kg.get("relationships", [])),
            "entity_types": dict(entity_types),
            "relationship_types": dict(rel_types),
            "top_nodes": rankings,
            "metrics": (self.analysis or {}).get("metrics", {}),
            "chunks": len(self.chunks),
            "centrality_method": "CentralityCalculator.calculate_degree_centrality",
            "graph_analyzer": "GraphAnalyzer.analyze_graph",
        }

    # ------------------------------------------------------------------
    # 导出
    # ------------------------------------------------------------------
    def export_all(self) -> None:
        if not self.kg.get("entities"):
            return
        out = self.knowledge_dir
        self.kg_path.write_text(json.dumps(self.kg, ensure_ascii=False, indent=2), encoding="utf-8")
        JSONExporter(ensure_ascii=False).export_knowledge_graph(self.kg, out / "kg_export.json")
        RDFExporter().export_knowledge_graph(
            self.kg, out / "kg.ttl", format="turtle", metadata_terms=SEMANTICA_METADATA_TERMS,
        )
        GraphExporter().export_knowledge_graph(self.kg, out / "kg.graphml", format="graphml")
        if self.cg is not None:
            self.cg.save_to_file(self.cg_path)

    # ------------------------------------------------------------------
    # 检索：BM25 + ContextGraph 图扩展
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
        self._bm25 = _BM25(docs) if docs else None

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
        """命中的图节点及其一跳邻居，用于扩展 BM25 查询词。"""
        terms: List[str] = []
        for node in self._candidate_nodes(query):
            terms.append(str(node.get("content") or ""))
            for n in self.neighbors(str(node["id"]), hops=hops):
                terms.append(str(n.get("content") or ""))
        return terms

    def search(self, query: str, top_k: int = 5, expand: bool = True) -> List[Dict[str, Any]]:
        if not self.chunks or not self._bm25:
            return []
        query_terms = self._tokenize(query)
        if expand and self.cg:
            extra = self.graph_expansion_terms(query, hops=1)
            if extra:
                query_terms.extend(self._tokenize(" ".join(extra)))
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

    def formula_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """基于公式图节点的别名匹配，并用一跳邻居补强上下文。"""
        if not self.cg:
            return []
        q = (query or "").lower()
        results = []
        target_segment = ""
        for marker in ("求", "计算", "等于", "是多少", "公式"):
            pos = q.find(marker)
            if pos >= 0:
                target_segment = q[pos:]
                break
        for node in self.cg.find_nodes(node_type="FORMULA"):
            meta = node.get("metadata") or {}
            aliases = [str(node.get("content") or "")] + _as_list(meta.get("aliases"))
            keywords = _as_list(meta.get("keywords"))
            score = 0.0
            hits: List[str] = []
            for alias in aliases:
                a = str(alias).lower()
                if not a:
                    continue
                pos = q.find(a)
                if pos >= 0:
                    score += 3.0 + min(len(a), 12) * 0.08
                    hits.append(str(alias))
                    if target_segment and a in target_segment:
                        score += 2.0
            for kw in keywords:
                k = str(kw).lower()
                if k and k in q:
                    score += 1.2
                    hits.append(str(kw))
            if score <= 0:
                continue
            neighbors = self.neighbors(str(node["id"]), hops=1)
            neighbor_labels = [str(n.get("content") or "") for n in neighbors]
            # 图扩展：问题中若同时出现该公式的变量/条件/单位邻里，加一点上下文分。
            for label in neighbor_labels:
                if len(label) >= 2 and label.lower() in q:
                    score += 0.25
            results.append({
                "formula_id": meta.get("formula_id"),
                "name": node.get("content"),
                "score": round(score, 4),
                "hits": _dedupe(hits),
                "graph_neighbors": len(neighbors),
                "page": meta.get("page"),
                "section": meta.get("section", ""),
                "graph_id": node.get("id"),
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


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value]
    if isinstance(value, str):
        if not value.strip():
            return []
        # GraphBuilder 有时会把列表写回成字符串。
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
