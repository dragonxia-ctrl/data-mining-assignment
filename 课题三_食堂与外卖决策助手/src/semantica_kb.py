# -*- coding: utf-8 -*-
"""Semantica 知识层：建图、图查询、安全遍历、中心性、溯源与导出。

本文件由 ``_build/semantica_kb_template.py`` 复制后裁剪而来。领域中文抽取
由 ``src/extract.py`` 完成；本模块负责所有 Semantica 调用：

* FileIngestor 读入原始菜单/偏好/评分文件；
* TextSplitter 对菜单说明做 recursive 分块；
* GraphBuilder(merge_entities=True) 建图并合并重复配料/标签实体；
* ContextGraph 保存可查询图，提供 get_neighbors / find_nodes / record_decision；
* CentralityCalculator 与 GraphAnalyzer 计算图指标；
* ProvenanceManager 记录每个实体的来源，get_lineage() 可追溯；
* JSONExporter / RDFExporter / GraphExporter 导出知识文件。
"""
from __future__ import annotations

import json
import math
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from semantica.context import ContextGraph
from semantica.export import GraphExporter, JSONExporter, RDFExporter
from semantica.ingest import FileIngestor
from semantica.kg import CentralityCalculator, GraphAnalyzer, GraphBuilder
from semantica.provenance import ProvenanceManager
from semantica.split import TextSplitter

from .config import relative_source

SEMANTICA_METADATA_TERMS = {
    "page": "https://semantica.dev/ns#page",
    "section": "https://semantica.dev/ns#section",
    "quote": "https://semantica.dev/ns#quote",
    "source": "https://semantica.dev/ns#sourceDocument",
    "url": "https://semantica.dev/ns#sourceUrl",
    "category": "https://semantica.dev/ns#category",
    "price": "https://semantica.dev/ns#price",
    "spicy": "https://semantica.dev/ns#spicy",
    "venue_type": "https://semantica.dev/ns#venueType",
    "allergen_status": "https://semantica.dev/ns#allergenStatus",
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
            "id": self.id,
            "doc_id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "source": self.source,
            "page": self.page,
            "section": self.section,
            "paragraph": self.paragraph,
            "metadata": self.metadata,
        }


class SemanticaKB:
    """Semantica 支撑的知识库。

    删除本文件后，项目无法构建知识图，安全过滤也没有配料/过敏原依据。
    """

    def __init__(self, root: Path, namespace: str = "canteen_delivery"):
        self.root = Path(root).resolve()
        self.namespace = namespace
        self.knowledge_dir = self.root / "data" / "knowledge"
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = self.root / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.kg_path = self.knowledge_dir / "kg.json"
        self.cg_path = self.knowledge_dir / "context_graph.json"
        self.prov_path = self.knowledge_dir / "provenance.db"
        self.chunks_path = self.knowledge_dir / "chunks.jsonl"
        self.decision_log_path = self.logs_dir / "semantica_decisions.jsonl"
        self.kg: Dict[str, Any] = {"entities": [], "relationships": [], "metadata": {}}
        self.chunks: List[Chunk] = []
        self.cg: Optional[ContextGraph] = None
        self.prov: Optional[ProvenanceManager] = None
        self.centrality: Dict[str, Any] = {}
        self.analysis: Dict[str, Any] = {}
        self.export_errors: List[str] = []
        self.last_search_debug: Dict[str, Any] = {}
        self._bm25 = None
        self._node_cache: Dict[str, Dict[str, Any]] = {}
        self._safety_cache: Dict[str, Dict[str, Any]] = {}
        self._load()

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def _load(self) -> None:
        if self.kg_path.exists():
            self.kg = json.loads(self.kg_path.read_text(encoding="utf-8"))
        if self.chunks_path.exists():
            rows = [
                json.loads(line)
                for line in self.chunks_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.chunks = [Chunk(**row) for row in rows]
        self._build_bm25()
        self.prov = ProvenanceManager(storage_path=str(self.prov_path))
        self.cg = ContextGraph(advanced_analytics=True)
        if self.cg_path.exists():
            try:
                self.cg.load_from_file(self.cg_path)
            except Exception:
                if self.kg.get("entities"):
                    self._sync_context_graph()
        elif self.kg.get("entities"):
            self._sync_context_graph()
        self._refresh_node_cache()
        if self.kg.get("entities"):
            self.analyze()

    def reset(self) -> None:
        """重建前清理知识产物，保证 build 幂等。"""
        self._safety_cache.clear()
        self._node_cache.clear()
        self.last_search_debug = {}
        for path in (
            self.kg_path,
            self.cg_path,
            self.prov_path,
            self.chunks_path,
            self.knowledge_dir / "kg_export.json",
            self.knowledge_dir / "kg.ttl",
            self.knowledge_dir / "kg.graphml",
        ):
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass
        self.kg = {"entities": [], "relationships": [], "metadata": {}}
        self.chunks = []
        self.prov = None
        self.cg = ContextGraph(advanced_analytics=True)
        self.prov = ProvenanceManager(storage_path=str(self.prov_path))
        self.centrality = {}
        self.analysis = {}
        self._bm25 = None
        self.export_errors = []

    def save(self) -> None:
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.kg_path.write_text(json.dumps(self.kg, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.cg is not None:
            self.cg.save_to_file(self.cg_path)
        self._refresh_node_cache()

    def knowledge_files(self) -> Dict[str, bool]:
        names = [
            "kg.json",
            "context_graph.json",
            "provenance.db",
            "chunks.jsonl",
            "kg.ttl",
            "kg.graphml",
            "kg_export.json",
            "raw_extraction.json",
        ]
        return {name: (self.knowledge_dir / name).exists() for name in names}

    # ------------------------------------------------------------------
    # 摄入与切块（FileIngestor + TextSplitter）
    # ------------------------------------------------------------------
    def ingest_file(
        self,
        path: Path,
        doc_id: Optional[str] = None,
        title: Optional[str] = None,
        page: int = 1,
        section: str = "",
    ) -> List[Chunk]:
        path = Path(path)
        source = relative_source(self.root, path)
        file_meta: Dict[str, Any] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                file_obj = FileIngestor().ingest_file(str(path))
                text = file_obj.text or path.read_text(encoding="utf-8", errors="replace")
                file_meta = {
                    "file_type": getattr(file_obj, "file_type", path.suffix),
                    "ingested_via": "semantica.ingest.FileIngestor",
                    "ingested_at": datetime.now(timezone.utc).isoformat(),
                }
            except Exception as exc:
                text = path.read_text(encoding="utf-8", errors="replace")
                file_meta = {"ingested_via": "fallback", "ingest_error": str(exc)}
        return self.ingest_text(
            text=text,
            doc_id=doc_id or path.stem,
            title=title or path.stem,
            source=source,
            page=page,
            section=section,
            metadata=file_meta,
        )

    def ingest_text(
        self,
        text: str,
        doc_id: str,
        title: str,
        source: str,
        page: int = 1,
        section: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Chunk]:
        splitter = TextSplitter(method="recursive", chunk_size=600, chunk_overlap=60)
        pieces = splitter.split(text or "")
        out: List[Chunk] = []
        for idx, chunk in enumerate(pieces):
            out.append(Chunk(
                id=f"{doc_id}:{page}:{idx}",
                doc_id=doc_id,
                title=title,
                text=getattr(chunk, "text", str(chunk)),
                source=source,
                page=page,
                section=section,
                paragraph=idx + 1,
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
    # 建图：GraphBuilder 负责实体合并与关系构建
    # ------------------------------------------------------------------
    def build(
        self,
        entities: Sequence[Dict[str, Any]],
        relationships: Sequence[Dict[str, Any]],
        similarity_threshold: float = 0.85,
    ) -> Dict[str, Any]:
        builder = GraphBuilder(
            merge_entities=True,
            enable_temporal=True,
            entity_resolution={"similarity_threshold": similarity_threshold},
        )
        self.kg = builder.build({
            "entities": list(entities),
            "relationships": list(relationships),
        })
        if not isinstance(self.kg, dict):
            raise RuntimeError("GraphBuilder 返回了非字典结果")
        self._sync_context_graph()
        self._rebuild_provenance(entities)
        self.analyze()
        self.save()
        self.export_all()
        self._safety_cache.clear()
        return self.kg

    def _sync_context_graph(self) -> None:
        self.cg = ContextGraph(advanced_analytics=True)
        nodes: List[Dict[str, Any]] = []
        for entity in self.kg.get("entities", []):
            node_id = str(entity.get("id") or entity.get("name"))
            nodes.append({
                "id": node_id,
                "type": entity.get("type", "ENTITY"),
                "content": entity.get("name") or node_id,
                "metadata": entity.get("metadata") or {},
            })
        self.cg.add_nodes(nodes)
        node_ids = {n["id"] for n in nodes}
        edges: List[Dict[str, Any]] = []
        for rel in self.kg.get("relationships", []):
            source_id = str(rel.get("source") or rel.get("source_id") or "")
            target_id = str(rel.get("target") or rel.get("target_id") or "")
            if not source_id or not target_id or source_id not in node_ids or target_id not in node_ids:
                continue
            edges.append({
                "source_id": source_id,
                "target_id": target_id,
                "type": rel.get("type", "RELATED_TO"),
                "weight": float(rel.get("confidence", 1.0)),
                "properties": rel.get("metadata") or {},
            })
        self.cg.add_edges(edges)
        self._refresh_node_cache()

    def _refresh_node_cache(self) -> None:
        self._node_cache = {}
        if not self.cg:
            return
        try:
            for node in self.cg.find_nodes():
                self._node_cache[str(node["id"])] = node
        except Exception:
            self._node_cache = {}

    def _rebuild_provenance(self, entities: Sequence[Dict[str, Any]]) -> None:
        """为每个唯一实体记录来源血链。重复配料实体只记录首次出现。"""
        self.prov = None
        try:
            if self.prov_path.exists():
                self.prov_path.unlink()
        except OSError:
            pass
        self.prov = ProvenanceManager(storage_path=str(self.prov_path))
        seen = set()
        for entity in entities:
            entity_id = str(entity.get("id") or entity.get("name"))
            if not entity_id or entity_id in seen:
                continue
            seen.add(entity_id)
            meta = entity.get("metadata") or {}
            try:
                self.prov.track_entity(
                    entity_id=entity_id,
                    entity_type=entity.get("type", "ENTITY"),
                    source=str(meta.get("source", "data/raw/menu.json")),
                    source_location=str(meta.get("section") or meta.get("page") or ""),
                    source_quote=str(meta.get("quote", "")),
                    confidence=float(entity.get("confidence", 0.99)),
                    metadata={"namespace": self.namespace, "synthetic": True},
                )
            except Exception:
                # 单个实体溯源失败不阻断整图；其余实体仍有血链。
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
        except Exception as exc:
            self.centrality = {"error": str(exc), "rankings": []}
        try:
            self.analysis = GraphAnalyzer().analyze_graph(self.kg)
        except Exception:
            self.analysis = {}
        return {"centrality": self.centrality, "analysis": self.analysis}

    def find_node(self, name: str) -> Optional[Dict[str, Any]]:
        if not self.cg:
            return None
        if name in self._node_cache:
            return self._node_cache[name]
        for node in self.cg.find_nodes():
            if node.get("content") == name or node.get("id") == name:
                return node
        return None

    def get_entity(self, entity_id: str) -> Optional[Dict[str, Any]]:
        node = self._node_cache.get(entity_id)
        if node:
            return node
        if not self.cg:
            return None
        for candidate in self.cg.find_nodes():
            if str(candidate.get("id")) == entity_id:
                return candidate
        return None

    def neighbors(
        self,
        node_id: str,
        hops: int = 1,
        relationship_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        if not self.cg:
            return []
        return self.cg.get_neighbors(
            node_id, hops=hops, relationship_types=relationship_types,
        )

    def get_dish_safety(self, dish_id: str) -> Dict[str, Any]:
        """通过 ContextGraph.get_neighbors 从 Dish 遍历配料与过敏原。

        路径：``DISH:<id> --CONTAINS--> ING:<name> --HAS_ALLERGEN--> ALLERGEN:<name>``。
        返回 ``graph_verified`` 只有在该菜至少有一条 CONTAINS 边时为 True。
        推荐器必须看到这个标志才会把菜纳入候选，避免图缺失时“默认安全”。
        """
        dish_id = str(dish_id)
        cache_key = dish_id
        if cache_key in self._safety_cache:
            return self._safety_cache[cache_key]
        node_id = dish_id if dish_id.startswith("DISH:") else f"DISH:{dish_id}"
        node = self.get_entity(node_id)
        result: Dict[str, Any] = {
            "dish_id": dish_id,
            "node_id": node_id,
            "found": False,
            "graph_verified": False,
            "ingredients": [],
            "allergens": [],
            "allergen_status": "unknown",
            "traversal": [],
            "source": "semantica.context.ContextGraph.get_neighbors",
            "error": None,
        }
        if node is None:
            result["error"] = "Semantica 图中找不到该菜品节点"
            self._safety_cache[cache_key] = result
            return result
        result["found"] = True
        meta = node.get("metadata") or {}
        result["allergen_status"] = str(meta.get("allergen_status", "unknown"))
        result["node_type"] = node.get("type")
        try:
            neighbors = self.cg.get_neighbors(
                node_id,
                hops=2,
                relationship_types=["CONTAINS", "HAS_ALLERGEN"],
            ) if self.cg else []
        except Exception as exc:
            result["error"] = f"图遍历失败：{exc}"
            self._safety_cache[cache_key] = result
            return result
        ingredients: List[str] = []
        allergens: List[str] = []
        traversal: List[Dict[str, Any]] = []
        for item in neighbors:
            ntype = str(item.get("type", "")).lower()
            content = str(item.get("content", ""))
            hop = int(item.get("hop", 0))
            traversal.append({
                "id": item.get("id"),
                "content": content,
                "type": item.get("type"),
                "relationship": item.get("relationship"),
                "hop": hop,
            })
            if ntype == "ingredient" and content and content not in ingredients:
                ingredients.append(content)
            elif ntype == "allergen" and content and content not in allergens:
                allergens.append(content)
        result.update({
            "ingredients": ingredients,
            "allergens": allergens,
            "traversal": traversal,
            "graph_verified": bool(ingredients),
        })
        if not ingredients:
            result["error"] = "图中没有可用的 CONTAINS 配料关系"
        self._safety_cache[cache_key] = result
        return result

    def provenance(self, entity_id: str) -> Dict[str, Any]:
        if not self.prov:
            return {}
        return self.prov.get_lineage(entity_id)

    def record_decision(
        self,
        category: str,
        scenario: str,
        reasoning: str,
        outcome: str,
        confidence: float,
        entities: List[str],
    ) -> str:
        """把一次决策写入 ContextGraph，并额外落盘为可审计 JSONL。"""
        category = (category or "decision")[:100]
        scenario = (scenario or "unspecified")[:5000]
        reasoning = (reasoning or "no reasoning")[:10000]
        outcome = (outcome or "unspecified")[:1000]
        confidence = max(0.0, min(1.0, float(confidence)))
        safe_entities = [str(x)[:200] for x in (entities or []) if str(x).strip()][:100]
        decision_id = ""
        error = None
        try:
            if self.cg is not None:
                decision_id = self.cg.record_decision(
                    category=category,
                    scenario=scenario,
                    reasoning=reasoning,
                    outcome=outcome,
                    confidence=confidence,
                    entities=safe_entities,
                    decision_maker="semantica-agent",
                )
                self.cg.save_to_file(self.cg_path)
        except Exception as exc:
            error = str(exc)
        record = {
            "decision_id": decision_id,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "category": category,
            "scenario": scenario,
            "reasoning": reasoning,
            "outcome": outcome,
            "confidence": confidence,
            "entities": safe_entities,
            "error": error,
        }
        try:
            with self.decision_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass
        return decision_id

    def sync_entity_metadata(self, entity_id: str, updates: Dict[str, Any]) -> bool:
        """把评分反馈写回实体 metadata，并同步 ContextGraph 与导出文件。"""
        found = False
        for entity in self.kg.get("entities", []):
            if str(entity.get("id")) == str(entity_id):
                metadata = entity.setdefault("metadata", {})
                metadata.update(updates)
                found = True
                break
        if not found:
            return False
        if self.cg is not None:
            try:
                self.cg.add_node_attribute(str(entity_id), dict(updates))
            except Exception:
                pass
        self.save()
        self.export_all()
        return True

    def stats(self) -> Dict[str, Any]:
        entities = self.kg.get("entities", [])
        relationships = self.kg.get("relationships", [])
        node_types = Counter(str(e.get("type", "ENTITY")) for e in entities)
        rel_types = Counter(str(r.get("type", "RELATED")) for r in relationships)
        raw_rankings = self.centrality.get("rankings") or []
        rankings = []
        for row in raw_rankings[:10]:
            node_id = str(row.get("node"))
            node = self._node_cache.get(node_id) or {}
            rankings.append({
                "node": node_id,
                "name": node.get("content", node_id),
                "score": round(float(row.get("score", 0.0)), 6),
            })
        metrics = (self.analysis or {}).get("metrics", {}) or {}
        context_nodes = len(self._node_cache)
        context_edges = 0
        if self.cg is not None:
            try:
                context_edges = len(self.cg.find_edges())
            except Exception:
                context_edges = 0
        return {
            "entities": len(entities),
            "relationships": len(relationships),
            "node_types": dict(node_types),
            "relationship_types": dict(rel_types),
            "top_nodes": rankings,
            "metrics": metrics,
            "context_graph_nodes": context_nodes,
            "context_graph_edges": context_edges,
            "chunks": len(self.chunks),
            "files": self.knowledge_files(),
            "export_errors": list(self.export_errors),
            "centrality_scope": "CentralityCalculator.calculate_degree_centrality",
            "analysis_scope": "GraphAnalyzer.analyze_graph",
        }

    # ------------------------------------------------------------------
    # 导出：JSON / RDF(Turtle) / GraphML
    # ------------------------------------------------------------------
    def export_all(self) -> None:
        if not self.kg.get("entities"):
            return
        out = self.knowledge_dir
        out.mkdir(parents=True, exist_ok=True)
        self.export_errors = []
        try:
            JSONExporter(ensure_ascii=False).export_knowledge_graph(
                self.kg, out / "kg_export.json",
            )
        except Exception as exc:
            self.export_errors.append(f"JSONExporter: {exc}")
            (out / "kg_export.json").write_text(
                json.dumps(self.kg, ensure_ascii=False, indent=2), encoding="utf-8",
            )
        try:
            # RDF 只导出标量元数据：list/dict 无法映射为单一 RDF 字面量，
            # 其语义已经由 HAS_TAG / HAS_ALLERGEN 等关系承载；完整元数据保留在 kg.json。
            def _scalar_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
                return {
                    str(key): value for key, value in (meta or {}).items()
                    if isinstance(value, (str, int, float, bool))
                }

            rdf_kg = {
                "entities": [
                    {**entity, "metadata": _scalar_meta(entity.get("metadata") or {})}
                    for entity in self.kg.get("entities", [])
                ],
                "relationships": [
                    {**relationship, "metadata": _scalar_meta(relationship.get("metadata") or {})}
                    for relationship in self.kg.get("relationships", [])
                ],
                "metadata": _scalar_meta(self.kg.get("metadata") or {}),
            }
            metadata_terms = dict(SEMANTICA_METADATA_TERMS)
            for entity in rdf_kg["entities"]:
                for key in (entity.get("metadata") or {}):
                    metadata_terms.setdefault(str(key), f"https://semantica.dev/ns#{key}")
            for relationship in rdf_kg["relationships"]:
                for key in (relationship.get("metadata") or {}):
                    metadata_terms.setdefault(str(key), f"https://semantica.dev/ns#{key}")
            RDFExporter().export_knowledge_graph(
                rdf_kg,
                out / "kg.ttl",
                format="turtle",
                metadata_terms=metadata_terms,
            )
        except Exception as exc:
            self.export_errors.append(f"RDFExporter: {exc}")
        try:
            GraphExporter().export_knowledge_graph(
                self.kg, out / "kg.graphml", format="graphml",
            )
        except Exception as exc:
            self.export_errors.append(f"GraphExporter: {exc}")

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
        """BM25 检索 + ContextGraph 一跳图扩展。

        ``last_search_debug`` 保留图命中节点和扩展词，便于验收“确实用了图”。
        """
        if not self.chunks or self._bm25 is None:
            self.last_search_debug = {"graph_hit_nodes": [], "expanded_terms": []}
            return []
        query_terms = self._tokenize(query)
        graph_hits: List[str] = []
        expanded_terms: List[str] = []
        if expand and self.cg:
            for node in self._candidate_nodes(query):
                node_id = str(node.get("id"))
                graph_hits.append(node_id)
                extra = [str(node.get("content") or "")]
                try:
                    for neighbor in self.cg.get_neighbors(node_id, hops=1):
                        extra.append(str(neighbor.get("content", "")))
                except Exception:
                    pass
                expanded_terms.extend(self._tokenize(" ".join(extra)))
            if expanded_terms:
                query_terms.extend(expanded_terms)
        scores = self._bm25.scores(query_terms)
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)[:top_k]
        out = []
        for i in ranked:
            chunk = self.chunks[i]
            out.append({
                "score": round(float(scores[i]), 4),
                "text": chunk.text,
                "source": chunk.source,
                "title": chunk.title,
                "page": chunk.page,
                "section": chunk.section,
                "paragraph": chunk.paragraph,
                "chunk_id": chunk.id,
            })
        self.last_search_debug = {
            "graph_hit_nodes": graph_hits,
            "expanded_terms": sorted(set(expanded_terms))[:40],
        }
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
        for doc in docs:
            df.update(set(doc))
        self.idf = {
            term: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def scores(self, query: List[str]) -> List[float]:
        out = []
        for idx, freq in enumerate(self.freqs):
            dl = len(self.docs[idx])
            score = 0.0
            for term in query:
                if term not in freq:
                    continue
                tf = freq[term]
                score += self.idf.get(term, 0.0) * (tf * (self.k1 + 1)) / (
                    tf + self.k1 * (1 - self.b + self.b * dl / max(1e-9, self.avgdl))
                )
            out.append(score)
        return out
