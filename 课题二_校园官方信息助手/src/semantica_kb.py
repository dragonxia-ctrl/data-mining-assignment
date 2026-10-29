# -*- coding: utf-8 -*-
"""Semantica 知识层（从 _build/semantica_kb_template.py 复制并裁剪）。

分工：
- 领域中文抽取在 ``src/extract.py`` 用规则完成，输出 Semantica 兼容的
  entities / relationships；
- 图的构建、实体合并、中心性、图查询、溯源与导出全部调用 Semantica；
- ``ContextGraph`` 提供画像候选查询与 Agent 决策审计；
- ``ProvenanceManager`` 的 source 直接记录官网 URL，形成“实体 -> 原文链接”血链。

运行环境：conda activate sem（Python 3.12 + semantica 0.7.0）。
"""
from __future__ import annotations

import json
import math
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from semantica.context import ContextGraph
from semantica.export import GraphExporter, JSONExporter, RDFExporter
from semantica.ingest import FileIngestor
from semantica.kg import CentralityCalculator, GraphAnalyzer, GraphBuilder
from semantica.provenance import ProvenanceManager
from semantica.split import TextSplitter

from .extract import parse_html

SEMANTICA_METADATA_TERMS = {
    "page": "https://semantica.dev/ns#page",
    "section": "https://semantica.dev/ns#section",
    "quote": "https://semantica.dev/ns#quote",
    "source": "https://semantica.dev/ns#sourceDocument",
    "url": "https://semantica.dev/ns#sourceUrl",
    "category": "https://semantica.dev/ns#category",
    "posted_at": "https://semantica.dev/ns#postedAt",
    "deadline": "https://semantica.dev/ns#deadline",
    "location": "https://semantica.dev/ns#location",
    "file": "https://semantica.dev/ns#file",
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
    """Semantica 支撑的校园通知知识库。"""

    def __init__(self, root: str | Path, namespace: str = "campus"):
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
        self._bm25: Optional["_BM25"] = None
        self.build_error: str = ""
        self._load()

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def _load(self) -> None:
        if self.kg_path.exists():
            try:
                self.kg = json.loads(self.kg_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.kg = {"entities": [], "relationships": [], "metadata": {}}
        if self.chunks_path.exists():
            try:
                rows = [json.loads(x) for x in self.chunks_path.read_text(encoding="utf-8").splitlines() if x.strip()]
                self.chunks = [Chunk(**row) for row in rows]
            except (OSError, json.JSONDecodeError, TypeError):
                self.chunks = []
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
        for path in (self.kg_path, self.cg_path, self.prov_path, self.chunks_path,
                     self.knowledge_dir / "kg_export.json"):
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass
        self.kg = {"entities": [], "relationships": [], "metadata": {}}
        self.chunks = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.cg = ContextGraph(advanced_analytics=True)
            self.prov = ProvenanceManager(storage_path=str(self.prov_path))
        self.centrality = {}
        self.analysis = {}
        self.build_error = ""
        self._bm25 = None

    def save(self) -> None:
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.kg_path.write_text(json.dumps(self.kg, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.cg is not None:
            self.cg.save_to_file(self.cg_path)

    # ------------------------------------------------------------------
    # 摄入与切块：FileIngestor + 标准库 HTMLParser + TextSplitter
    # ------------------------------------------------------------------
    def ingest_html_file(self, path: str | Path, doc_id: str, title: str, url: str,
                         display_source: Optional[str] = None, category: str = "") -> List[Chunk]:
        path = Path(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                file_obj = FileIngestor().ingest_file(str(path))
            except Exception:
                file_obj = None
        html = path.read_text(encoding="utf-8-sig", errors="replace")
        parsed = parse_html(html)
        body = parsed.get("body_text") or ""
        if not body and file_obj is not None:
            body = getattr(file_obj, "text", "") or ""
        meta = getattr(file_obj, "metadata", {}) if file_obj is not None else {}
        metadata = {
            "url": url,
            "file": display_source or path.name,
            "file_type": getattr(file_obj, "file_type", "html") if file_obj is not None else "html",
            "size": getattr(file_obj, "size", path.stat().st_size) if file_obj is not None else path.stat().st_size,
            "ingestor": "semantica.ingest.FileIngestor",
            "category": category,
        }
        return self.ingest_text(
            text=body, doc_id=doc_id, title=title,
            source=display_source or path.as_posix(), page=1, section="通知正文",
            metadata=metadata,
        )

    def ingest_file(self, path: str | Path, doc_id: Optional[str] = None,
                    title: Optional[str] = None, page: int = 1, section: str = "") -> List[Chunk]:
        path = Path(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                file_obj = FileIngestor().ingest_file(str(path))
                text = file_obj.text or path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                text = path.read_text(encoding="utf-8", errors="replace")
        return self.ingest_text(
            text=text, doc_id=doc_id or path.stem, title=title or path.stem,
            source=path.as_posix(), page=page, section=section,
        )

    def ingest_text(self, text: str, doc_id: str, title: str, source: str,
                    page: int = 1, section: str = "",
                    metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        splitter = TextSplitter(method="recursive", chunk_size=640, chunk_overlap=60)
        raw_chunks = splitter.split(text or "")
        # 同一 doc 重新摄入时替换旧块，保证 sync 幂等。
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        out: List[Chunk] = []
        for i, c in enumerate(raw_chunks):
            chunk_text = getattr(c, "text", "") or ""
            if not chunk_text.strip():
                continue
            out.append(Chunk(
                id=f"{doc_id}:{page}:{i}", doc_id=doc_id, title=title, text=chunk_text,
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
    # 建图：GraphBuilder 负责实体合并/关系构建
    # ------------------------------------------------------------------
    def build(self, entities: Sequence[Dict[str, Any]], relationships: Sequence[Dict[str, Any]],
              similarity_threshold: float = 0.85) -> Dict[str, Any]:
        if not entities:
            raise ValueError("没有可构建的实体：请先抽取通知")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # 用 exact 策略只合并同名实体（AUDIENCE/MATERIAL/ORGANIZATION/
                # TOPIC 这类共享节点），避免 fuzzy 把不同通知的相近日期合并。
                # DEADLINE 的 name 另外带上 notice_id，双重保证逐通知独立。
                self.kg = GraphBuilder(
                    merge_entities=True,
                    entity_resolution_strategy="exact",
                    enable_temporal=True,
                    entity_resolution={"similarity_threshold": similarity_threshold},
                ).build({"entities": list(entities), "relationships": list(relationships)})
        except Exception as exc:  # 保留原始抽取结果，便于排查
            raw = {"entities": list(entities), "relationships": list(relationships)}
            raw_path = self.knowledge_dir / "kg_raw.json"
            raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
            self.build_error = f"{type(exc).__name__}: {exc}"
            raise RuntimeError(
                f"Semantica GraphBuilder 构建失败：{self.build_error}；"
                f"原始抽取结果已保存到 {raw_path}"
            ) from exc
        self.build_error = ""
        self._sync_context_graph()
        self._rebuild_provenance(entities)
        self.analyze()
        self.save()
        self.export_all()
        return self.kg

    def _sync_context_graph(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.cg = ContextGraph(advanced_analytics=True)
        nodes = []
        for e in self.kg.get("entities", []):
            nid = str(e.get("id") or e.get("name"))
            nodes.append({
                "id": nid,
                "type": e.get("type", "ENTITY"),
                "content": e.get("name") or nid,
                "metadata": e.get("metadata") or {},
            })
        if nodes:
            self.cg.add_nodes(nodes)
        node_ids = {n["id"] for n in nodes}
        edges = []
        for r in self.kg.get("relationships", []):
            source = str(r.get("source") or r.get("source_id") or "")
            target = str(r.get("target") or r.get("target_id") or "")
            if not source or not target or source not in node_ids or target not in node_ids:
                continue
            edges.append({
                "source_id": source, "target_id": target,
                "type": r.get("type", "RELATED_TO"),
                "weight": float(r.get("confidence", 1.0) or 1.0),
                "properties": r.get("metadata") or {},
            })
        if edges:
            try:
                self.cg.add_edges(edges)
            except Exception:
                for edge in edges:
                    try:
                        self.cg.add_edges([edge])
                    except Exception:
                        continue

    def _rebuild_provenance(self, entities: Sequence[Dict[str, Any]]) -> None:
        if self.prov_path.exists():
            try:
                self.prov_path.unlink()
            except OSError:
                pass
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.prov = ProvenanceManager(storage_path=str(self.prov_path))
        seen: set[str] = set()
        for e in entities:
            eid = str(e.get("id") or e.get("name") or "")
            if not eid or eid in seen:
                continue
            seen.add(eid)
            meta = e.get("metadata") or {}
            # source 直接记录官网 URL，保证 get_lineage() 能回溯到原文链接。
            source = str(meta.get("url") or meta.get("source") or "unknown")
            try:
                self.prov.track_entity(
                    entity_id=eid,
                    entity_type=e.get("type", "ENTITY"),
                    source=source,
                    source_location=str(meta.get("location") or meta.get("page") or ""),
                    source_quote=str(meta.get("quote", "")),
                    confidence=float(e.get("confidence", 1.0) or 1.0),
                )
            except TypeError:
                self.prov.track_entity(
                    entity_id=eid, source=source,
                    metadata={"entity_type": e.get("type", "ENTITY"),
                              "source_location": str(meta.get("location") or ""),
                              "source_quote": str(meta.get("quote", ""))},
                )

    # ------------------------------------------------------------------
    # 分析 / 图查询 / 溯源 / 审计
    # ------------------------------------------------------------------
    def analyze(self) -> Dict[str, Any]:
        if not self.kg.get("entities"):
            self.centrality, self.analysis = {}, {}
            return {}
        try:
            self.centrality = CentralityCalculator().calculate_degree_centrality(self.kg)
        except Exception as exc:
            self.centrality = {"error": f"{type(exc).__name__}: {exc}", "rankings": []}
        try:
            self.analysis = GraphAnalyzer().analyze_graph(self.kg)
        except Exception:
            self.analysis = {}
        return {"centrality": self.centrality, "analysis": self.analysis}

    def nodes_by_type(self, node_type: str) -> List[Dict[str, Any]]:
        if not self.cg:
            return []
        try:
            return self.cg.find_nodes(node_type=node_type)
        except Exception:
            return []

    def find_node(self, name: str) -> Optional[Dict[str, Any]]:
        if not self.cg:
            return None
        try:
            nodes = self.cg.find_nodes()
        except Exception:
            return None
        for node in nodes:
            if node.get("content") == name or node.get("id") == name:
                return node
        for node in nodes:
            if name and (name in str(node.get("content") or "") or str(node.get("content") or "") in name):
                return node
        return None

    def resolve_entity_id(self, name: str) -> Optional[str]:
        node = self.find_node(name)
        return node.get("id") if node else None

    def neighbors(self, node_id: str, hops: int = 1,
                  relationship_types: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if not self.cg:
            return []
        try:
            return self.cg.get_neighbors(node_id, hops=hops, relationship_types=relationship_types)
        except Exception:
            return []

    def notices_for_audience_terms(self, terms: Sequence[str]) -> List[str]:
        """ContextGraph 画像候选查询：NOTICE 节点的 FOR_AUDIENCE 邻居是否命中画像词。

        这是“图召回”步骤，返回候选 notice_id；业务层仍会做专业/年级的硬过滤。
        """
        if not self.cg:
            return []
        term_set = {str(t) for t in terms if t}
        found: List[str] = []
        for node in self.nodes_by_type("NOTICE"):
            nid = str(node.get("id"))
            neigh = self.neighbors(nid, hops=1, relationship_types=["FOR_AUDIENCE"])
            names = {str(n.get("content") or "") for n in neigh}
            if names & term_set:
                found.append(nid)
            elif any(t and (t in name or name in t) for t in term_set for name in names):
                found.append(nid)
        return sorted(set(found))

    def provenance(self, entity_id: str) -> Dict[str, Any]:
        if not self.prov:
            return {}
        eid = self.resolve_entity_id(entity_id) or entity_id
        try:
            lineage = self.prov.get_lineage(eid)
        except Exception as exc:
            return {"entity_id": eid, "error": f"{type(exc).__name__}: {exc}", "lineage_chain": []}
        if not lineage:
            return {"entity_id": eid, "lineage_chain": []}
        chain = lineage.get("lineage_chain") or []
        urls: List[str] = []
        for row in chain:
            src = str(row.get("source_document") or "")
            if src and src not in urls:
                urls.append(src)
        lineage["resolved_id"] = eid
        lineage["urls"] = urls
        return lineage

    def record_decision(self, category: str, scenario: str, reasoning: str,
                        outcome: str, confidence: float, entities: List[str]) -> str:
        if not self.cg:
            return ""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                decision_id = self.cg.record_decision(
                    category=category, scenario=scenario, reasoning=reasoning,
                    outcome=outcome, confidence=float(confidence), entities=entities,
                    decision_maker="semantica-campus-agent",
                )
            try:
                self.cg.save_to_file(self.cg_path)
            except Exception:
                pass
            return decision_id
        except Exception:
            return ""

    def stats(self) -> Dict[str, Any]:
        rankings = self.centrality.get("rankings") or []
        metrics = (self.analysis or {}).get("metrics", {}) or {}
        return {
            "entities": len(self.kg.get("entities", [])),
            "relationships": len(self.kg.get("relationships", [])),
            "chunks": len(self.chunks),
            "top_nodes": rankings[:10],
            "metrics": metrics,
            "build_error": self.build_error,
        }

    # ------------------------------------------------------------------
    # 导出：JSON / RDF / GraphML / ContextGraph / Provenance / chunks
    # ------------------------------------------------------------------
    def export_all(self) -> None:
        if not self.kg.get("entities"):
            return
        out = self.knowledge_dir
        out.mkdir(parents=True, exist_ok=True)
        try:
            JSONExporter(ensure_ascii=False).export_knowledge_graph(self.kg, out / "kg_export.json")
        except Exception:
            (out / "kg_export.json").write_text(json.dumps(self.kg, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            RDFExporter().export_knowledge_graph(
                self.kg, out / "kg.ttl", format="turtle", metadata_terms=SEMANTICA_METADATA_TERMS,
            )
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
        if not q:
            return []
        found = []
        try:
            nodes = self.cg.find_nodes()
        except Exception:
            return []
        for node in nodes:
            content = str(node.get("content") or "").lower()
            if content and len(content) >= 2 and (content in q or q in content):
                found.append(node)
        return found

    def search(self, query: str, top_k: int = 5, expand: bool = True) -> List[Dict[str, Any]]:
        if not self.chunks or not self._bm25:
            return []
        query_terms = self._tokenize(query)
        if expand and self.cg:
            extra_terms: List[str] = []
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
                "doc_id": c.doc_id,
                "url": (c.metadata or {}).get("url", ""),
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
