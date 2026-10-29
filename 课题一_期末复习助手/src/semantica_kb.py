# -*- coding: utf-8 -*-
"""Semantica 知识层。

本模块是项目的知识底座：使用 FileIngestor 摄入原始讲义、TextSplitter 切块、
GraphBuilder 建图（实体合并 + 时序），ContextGraph 查询与审计，
CentralityCalculator/GraphAnalyzer 做图分析，ProvenanceManager 做溯源，
并使用 JSONExporter/RDFExporter/GraphExporter 导出知识产物。

中文概念与关系由 ``src.extract`` 的规则抽取器产出；这里不假装 Semantica 的
英文 NER 能直接处理中文。
"""
from __future__ import annotations

import json
import logging
import math
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from semantica.context import ContextGraph
from semantica.export import GraphExporter, JSONExporter, RDFExporter
from semantica.ingest import FileIngestor
from semantica.kg import CentralityCalculator, GraphAnalyzer, GraphBuilder
from semantica.provenance import ProvenanceManager
from semantica.split import TextSplitter

SEMANTICA_METADATA_TERMS = {
    "page": "https://semantica.dev/ns#page",
    "section": "https://semantica.dev/ns#section",
    "quote": "https://semantica.dev/ns#quote",
    "source": "https://semantica.dev/ns#sourceDocument",
    "url": "https://semantica.dev/ns#sourceUrl",
    "category": "https://semantica.dev/ns#category",
    "evidence": "https://semantica.dev/ns#evidence",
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
    """Semantica 支撑的知识库：建图、图查询、图分析、溯源与导出。"""

    def __init__(self, root: Path, namespace: str = "data_structures"):
        self.root = Path(root)
        self.namespace = namespace
        self.knowledge_dir = self.root / "data" / "knowledge"
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.kg_path = self.knowledge_dir / "kg.json"
        self.cg_path = self.knowledge_dir / "context_graph.json"
        self.prov_path = self.knowledge_dir / "provenance.db"
        self.chunks_path = self.knowledge_dir / "chunks.jsonl"
        self.raw_extraction_path = self.knowledge_dir / "extraction_raw.json"
        self.build_report_path = self.knowledge_dir / "build_report.json"
        self.kg: Dict[str, Any] = {"entities": [], "relationships": [], "metadata": {}}
        self.chunks: List[Chunk] = []
        self.cg: Optional[ContextGraph] = None
        self.prov: Optional[ProvenanceManager] = None
        self.centrality: Dict[str, Any] = {}
        self.analysis: Dict[str, Any] = {}
        self.export_errors: List[str] = []
        self.ingest_errors: List[Dict[str, str]] = []
        self._bm25: Optional[_BM25] = None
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
        if self.chunks_path.exists():
            rows = []
            for line in self.chunks_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            self.chunks = [Chunk(**row) for row in rows]
        self._build_bm25()
        self.prov = ProvenanceManager(storage_path=str(self.prov_path))
        self.cg = ContextGraph(advanced_analytics=True)
        if self.cg_path.exists():
            try:
                self.cg.load_from_file(self.cg_path)
            except Exception:
                self._sync_context_graph()
        elif self.kg.get("entities"):
            self._sync_context_graph()
        if self.kg.get("entities"):
            self.analyze()

    def reset(self) -> None:
        for path in (
            self.kg_path, self.cg_path, self.prov_path, self.chunks_path,
            self.raw_extraction_path, self.build_report_path,
            self.knowledge_dir / "kg_export.json",
        ):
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
        self.export_errors = []
        self.ingest_errors = []
        self._bm25 = None

    def save(self) -> None:
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.kg_path.write_text(
            json.dumps(self.kg, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        if self.cg is not None:
            self.cg.save_to_file(self.cg_path)
        if self.chunks:
            self.chunks_path.write_text(
                "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in self.chunks),
                encoding="utf-8",
            )

    # ------------------------------------------------------------------
    # 摄入与切块（Semantica FileIngestor + TextSplitter）
    # ------------------------------------------------------------------
    def _read_with_file_ingestor(self, path: Path) -> str:
        """真实调用 FileIngestor；若其文本解析受限则回退到 UTF-8 原文。"""
        path = Path(path)
        ingestor = FileIngestor()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                file_obj = ingestor.ingest_file(str(path))
            text = getattr(file_obj, "text", None) or ""
            if text.strip():
                return text
        except Exception as exc:
            self.ingest_errors.append({"file": path.name, "error": f"FileIngestor: {exc}"})
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            self.ingest_errors.append({"file": path.name, "error": f"read: {exc}"})
            return ""

    def ingest_text(self, text: str, doc_id: str, title: str, source: str,
                    page: int = 1, section: str = "",
                    metadata: Optional[Dict[str, Any]] = None,
                    persist: bool = True) -> List[Chunk]:
        splitter = TextSplitter(method="recursive", chunk_size=600, chunk_overlap=60)
        try:
            pieces = splitter.split(text or "")
        except Exception as exc:
            self.ingest_errors.append({"file": source, "error": f"TextSplitter: {exc}"})
            pieces = []
        out: List[Chunk] = []
        for i, piece in enumerate(pieces):
            chunk_text = getattr(piece, "text", "") or ""
            if not chunk_text.strip():
                continue
            out.append(Chunk(
                id=f"{doc_id}:p{page}:c{len(self.chunks) + len(out)}",
                doc_id=doc_id, title=title, text=chunk_text,
                source=source, page=page, section=section, paragraph=i + 1,
                metadata=dict(metadata or {}),
            ))
        self.chunks.extend(out)
        if persist:
            self.chunks_path.write_text(
                "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in self.chunks),
                encoding="utf-8",
            )
            self._build_bm25()
        return out

    def ingest_file(self, path: Path, doc_id: Optional[str] = None,
                    title: Optional[str] = None, page: int = 1,
                    section: str = "") -> List[Chunk]:
        path = Path(path)
        text = self._read_with_file_ingestor(path)
        return self.ingest_text(
            text=text, doc_id=doc_id or path.stem, title=title or path.stem,
            source=path.name, page=page, section=section,
            metadata={"doc_id": doc_id or path.stem, "file_type": path.suffix.lower()},
        )

    def ingest_document_sections(self, path: Path, doc_id: str, title: str, page: int,
                                 sections: Sequence[Tuple[str, str]]) -> List[Chunk]:
        """按讲义小节切块，保留 section 元数据；仍由 TextSplitter 切分。"""
        path = Path(path)
        text = self._read_with_file_ingestor(path)
        if not text.strip():
            return []
        before = len(self.chunks)
        for heading, body in sections:
            if not body.strip():
                continue
            self.ingest_text(
                text=body, doc_id=doc_id, title=title, source=path.name,
                page=page, section=heading,
                metadata={"doc_id": doc_id, "file_type": path.suffix.lower()},
                persist=False,
            )
        self.chunks_path.write_text(
            "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in self.chunks),
            encoding="utf-8",
        )
        self._build_bm25()
        return self.chunks[before:]

    # ------------------------------------------------------------------
    # 知识图谱构建：GraphBuilder 负责实体合并/关系构建
    # ------------------------------------------------------------------
    def build(self, entities: Sequence[Dict[str, Any]],
              relationships: Sequence[Dict[str, Any]],
              similarity_threshold: float = 0.85) -> Dict[str, Any]:
        if not entities:
            raise ValueError("entities 为空，无法构建 Semantica 知识图谱")
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        raw_snapshot = {
            "entities": list(entities),
            "relationships": list(relationships),
            "extracted_at": "deterministic-rule-extraction",
        }
        self.raw_extraction_path.write_text(
            json.dumps(raw_snapshot, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        try:
            self.kg = GraphBuilder(
                merge_entities=True,
                enable_temporal=True,
                entity_resolution={"similarity_threshold": similarity_threshold},
            ).build({"entities": list(entities), "relationships": list(relationships)})
        except Exception as exc:
            self.kg = {"entities": [], "relationships": [], "metadata": {"build_error": str(exc)}}
            raise RuntimeError(
                f"Semantica GraphBuilder 构建失败：{exc}。原始抽取结果已保存在 {self.raw_extraction_path}"
            ) from exc
        self._sync_context_graph()
        self._rebuild_provenance(entities)
        self.analyze()
        self.save()
        self.export_all()
        report = {
            "namespace": self.namespace,
            "entities_in": len(entities),
            "relationships_in": len(relationships),
            "entities_out": len(self.kg.get("entities", [])),
            "relationships_out": len(self.kg.get("relationships", [])),
            "chunks": len(self.chunks),
            "centrality_top": self.stats().get("top_nodes", [])[:10],
            "metrics": (self.analysis or {}).get("metrics", {}),
            "export_errors": self.export_errors,
            "ingest_errors": self.ingest_errors,
            "files": {
                "kg.json": self.kg_path.exists(),
                "kg.ttl": (self.knowledge_dir / "kg.ttl").exists(),
                "kg.graphml": (self.knowledge_dir / "kg.graphml").exists(),
                "context_graph.json": self.cg_path.exists(),
                "provenance.db": self.prov_path.exists(),
                "chunks.jsonl": self.chunks_path.exists(),
            },
        }
        self.build_report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        return self.kg

    def _sync_context_graph(self) -> None:
        self.cg = ContextGraph(advanced_analytics=True)
        nodes = []
        node_ids = set()
        for e in self.kg.get("entities", []):
            node_id = str(e.get("id") or e.get("name"))
            if not node_id:
                continue
            node_ids.add(node_id)
            nodes.append({
                "id": node_id,
                "type": e.get("type", "ENTITY"),
                "content": e.get("name") or node_id,
                "metadata": e.get("metadata") or {},
            })
        self.cg.add_nodes(nodes)
        edges = []
        for r in self.kg.get("relationships", []):
            source_id = str(r.get("source") or r.get("source_id") or "")
            target_id = str(r.get("target") or r.get("target_id") or "")
            if source_id not in node_ids or target_id not in node_ids:
                continue
            edges.append({
                "source_id": source_id,
                "target_id": target_id,
                "type": r.get("type", "RELATED_TO"),
                "weight": float(r.get("confidence", 1.0) or 1.0),
                "properties": r.get("metadata") or {},
            })
        if edges:
            self.cg.add_edges(edges)

    def _rebuild_provenance(self, entities: Sequence[Dict[str, Any]]) -> None:
        # 复用 SQLite 文件并清空历史记录，避免 Windows 上文件被占用时 unlink 失败
        self.prov = ProvenanceManager(storage_path=str(self.prov_path))
        try:
            self.prov.clear()
        except Exception:
            pass
        tracked = 0
        for e in entities:
            entity_id = str(e.get("id") or e.get("name"))
            meta = e.get("metadata") or {}
            occurrences = meta.get("occurrences") or [meta]
            for occ in occurrences:
                source = str(occ.get("source", meta.get("source", "unknown")))
                page = occ.get("page", meta.get("page", ""))
                section = str(occ.get("section", meta.get("section", "")))
                quote = str(occ.get("quote", meta.get("quote", "")))
                try:
                    self.prov.track_entity(
                        entity_id=entity_id,
                        entity_type=e.get("type", "ENTITY"),
                        source=source,
                        source_location=f"p{page} {section}".strip(),
                        source_quote=quote,
                        confidence=float(e.get("confidence", 1.0)),
                    )
                    tracked += 1
                except Exception as exc:
                    self.ingest_errors.append({
                        "file": source,
                        "error": f"provenance {entity_id}: {exc}",
                    })
        self.build_tracked_records = tracked

    # ------------------------------------------------------------------
    # 分析 / 查询 / 溯源
    # ------------------------------------------------------------------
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

    def find_node(self, name: str) -> Optional[Dict[str, Any]]:
        if not self.cg:
            return None
        needle = (name or "").strip().lower()
        if not needle:
            return None
        for node in self.cg.find_nodes():
            content = str(node.get("content") or "")
            node_id = str(node.get("id") or "")
            if needle in (content.lower(), node_id.lower()):
                return node
            aliases = (node.get("metadata") or {}).get("aliases") or []
            if any(needle == str(a).lower() for a in aliases):
                return node
        return None

    def node_names(self) -> List[str]:
        if not self.cg:
            return []
        return [str(n.get("content") or n.get("id")) for n in self.cg.find_nodes()]

    def neighbors(self, node_id: str, hops: int = 1) -> List[Dict[str, Any]]:
        if not self.cg:
            return []
        try:
            return self.cg.get_neighbors(node_id, hops=hops)
        except Exception:
            return []

    def relationships(self, node_id: Optional[str] = None,
                      rel_type: Optional[str] = None) -> List[Dict[str, Any]]:
        rows = list(self.kg.get("relationships", []))
        if node_id:
            rows = [r for r in rows
                    if r.get("source") == node_id or r.get("target") == node_id]
        if rel_type:
            rows = [r for r in rows if r.get("type") == rel_type]
        return rows

    def relation_between(self, source: str, target: str,
                         rel_type: Optional[str] = None) -> Optional[Dict[str, Any]]:
        for r in self.kg.get("relationships", []):
            if r.get("source") == source and r.get("target") == target:
                if rel_type and r.get("type") != rel_type:
                    continue
                return r
        return None

    def provenance(self, entity_id: str) -> Dict[str, Any]:
        if not self.prov:
            return {}
        try:
            return self.prov.get_lineage(entity_id)
        except Exception:
            return {}

    def provenance_summary(self, entity_id: str) -> Dict[str, Any]:
        lineage = self.provenance(entity_id)
        chain = lineage.get("lineage_chain", []) if isinstance(lineage, dict) else []
        sources = []
        for item in chain:
            source = item.get("source_document")
            if source and source not in sources:
                sources.append(source)
        return {
            "entity_id": entity_id,
            "lineage_chain_length": len(chain),
            "sources": sources,
            "lineage": lineage,
        }

    def record_decision(self, category: str, scenario: str, reasoning: str,
                        outcome: str, confidence: float,
                        entities: Optional[List[str]] = None) -> str:
        if not self.cg:
            return ""
        try:
            decision_id = self.cg.record_decision(
                category=category, scenario=scenario, reasoning=reasoning,
                outcome=outcome, confidence=float(confidence),
                entities=list(entities or []), decision_maker="semantica-agent",
            )
            # 将审计记录持久化到 context_graph.json
            self.save()
            return decision_id
        except Exception:
            return ""

    def stats(self) -> Dict[str, Any]:
        centrality_map = (self.centrality or {}).get("centrality", {})
        rankings = (self.centrality or {}).get("rankings", [])
        if not rankings and centrality_map:
            rankings = [
                {"node": k, "score": v}
                for k, v in sorted(centrality_map.items(), key=lambda kv: kv[1], reverse=True)
            ]
        metrics = (self.analysis or {}).get("metrics", {})
        return {
            "entities": len(self.kg.get("entities", [])),
            "relationships": len(self.kg.get("relationships", [])),
            "chunks": len(self.chunks),
            "top_nodes": rankings[:10],
            "centrality": centrality_map,
            "metrics": metrics,
            "density": metrics.get("density"),
            "avg_degree": metrics.get("avg_degree"),
            "semantica_ready": bool(self.kg.get("entities") and self.cg),
            "provenance_db": str(self.prov_path.name),
        }

    # ------------------------------------------------------------------
    # 导出：JSON / RDF / GraphML
    # ------------------------------------------------------------------
    def export_all(self) -> None:
        if not self.kg.get("entities"):
            return
        out = self.knowledge_dir
        self.export_errors = []
        try:
            JSONExporter(ensure_ascii=False).export_knowledge_graph(self.kg, out / "kg.json")
        except Exception as exc:
            self.export_errors.append(f"JSONExporter: {exc}")
            (out / "kg.json").write_text(
                json.dumps(self.kg, ensure_ascii=False, indent=2), encoding="utf-8",
            )
        try:
            RDFExporter().export_knowledge_graph(
                self.kg, out / "kg.ttl", format="turtle",
                metadata_terms=SEMANTICA_METADATA_TERMS,
            )
        except Exception as exc:
            self.export_errors.append(f"RDFExporter: {exc}")
        try:
            GraphExporter().export_knowledge_graph(
                self.kg, out / "kg.graphml", format="graphml",
            )
        except Exception as exc:
            self.export_errors.append(f"GraphExporter: {exc}")
        if self.cg is not None:
            try:
                self.cg.save_to_file(self.cg_path)
            except Exception as exc:
                self.export_errors.append(f"ContextGraph.save: {exc}")
        if not (out / "kg.json").exists():
            (out / "kg.json").write_text(
                json.dumps(self.kg, ensure_ascii=False, indent=2), encoding="utf-8",
            )

    # ------------------------------------------------------------------
    # 检索：BM25 + Semantica 图扩展
    # ------------------------------------------------------------------
    def _tokenize(self, text: str) -> List[str]:
        text = (text or "").lower()
        tokens = re.findall(r"[a-z0-9_./+#-]+", text)
        for run in re.findall(r"[㐀-鿿]+", text):
            if len(run) == 1:
                tokens.append(run)
            else:
                tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
        return tokens

    def _build_bm25(self) -> None:
        docs = [self._tokenize(c.text) for c in self.chunks]
        self._bm25 = _BM25(docs)

    def _candidate_nodes(self, query: str) -> List[Dict[str, Any]]:
        if not self.cg:
            return []
        q = (query or "").strip().lower()
        if not q:
            return []
        found = []
        for node in self.cg.find_nodes():
            content = str(node.get("content") or "").lower()
            node_id = str(node.get("id") or "").lower()
            aliases = [str(a).lower() for a in ((node.get("metadata") or {}).get("aliases") or [])]
            hit = False
            for name in [content, node_id, *aliases]:
                if not name:
                    continue
                if name in q or (len(q) >= 2 and q in name):
                    hit = True
                    break
            if hit:
                found.append(node)
        return found

    def _edge_neighbor_names(self, node_id: str) -> List[str]:
        out = []
        for neighbor in self.neighbors(node_id, hops=1):
            name = str(neighbor.get("content") or neighbor.get("id") or "")
            if name:
                out.append(name)
        return out

    def search(self, query: str, top_k: int = 5, expand: bool = True) -> List[Dict[str, Any]]:
        """BM25 检索 + ContextGraph 一跳图扩展。"""
        if not self.chunks:
            return []
        q = query or ""
        query_terms = self._tokenize(q)
        matched_nodes = self._candidate_nodes(q)
        matched_concepts = [str(n.get("content") or n.get("id")) for n in matched_nodes]
        extra_terms: List[str] = []
        if expand and self.cg and matched_nodes:
            for node in matched_nodes:
                extra_terms.append(str(node.get("content") or ""))
                extra_terms.extend(self._edge_neighbor_names(str(node.get("id"))))
        if extra_terms:
            query_terms.extend(self._tokenize(" ".join(extra_terms)))
        scores = self._bm25.scores(query_terms)
        # 对直接包含命中概念名的块给予很小加成，便于解释图扩展的来源
        if matched_concepts:
            for i, chunk in enumerate(self.chunks):
                bonus = sum(0.6 for c in matched_concepts if c and c in chunk.text)
                scores[i] += bonus
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)[:top_k]
        out = []
        for i in ranked:
            c = self.chunks[i]
            out.append({
                "score": round(float(scores[i]), 4), "text": c.text,
                "source": c.source, "title": c.title, "page": c.page,
                "section": c.section, "paragraph": c.paragraph, "chunk_id": c.id,
                "matched_concepts": matched_concepts,
                "graph_expanded": bool(extra_terms),
                "expanded_terms": sorted(set(extra_terms))[:20],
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
