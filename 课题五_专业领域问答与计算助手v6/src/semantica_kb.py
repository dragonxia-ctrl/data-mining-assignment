# -*- coding: utf-8 -*-
"""Semantica 知识层：建图、校验、图查询、图分析、溯源与导出。

本文件保留 Semantica 作为唯一知识图谱实现：
- `FileIngestor` / `TextSplitter` 读入并切分资料汇编；
- `GraphBuilder` 建图并合并实体；
- `GraphValidator` 校验图结构；
- `CentralityCalculator` / `GraphAnalyzer` / `CommunityDetector` 做图分析；
- `ContextGraph` 负责邻居/路径查询与 Agent 决策审计；
- `ProvenanceManager` 负责“公式—变量—条件—页码—引文”血链；
- `RDFExporter` 负责 Turtle 导出。

设计原则：知识图谱的唯一真相是 `data/knowledge/` 下的 Semantica 导出；
业务层不维护第二套实体/关系副本。
"""
from __future__ import annotations

import ast
import gc
import json
import logging
import re
import time
import warnings
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from semantica.context import AgentContext, ContextGraph
from semantica.embeddings import EmbeddingGenerator
from semantica.export import RDFExporter
from semantica.ingest import FileIngestor
from semantica.kg import (
    CentralityCalculator, CommunityDetector, GraphAnalyzer, GraphBuilder, GraphValidator,
)
from semantica.normalize import TextNormalizer
from semantica.provenance import ProvenanceManager
from semantica.split import TextSplitter
from semantica.vector_store import VectorStore

from .config import MANUAL_DOC_ID, MANUAL_PATH, MANUAL_TITLE
from .extract import (
    build_graph_payload, extraction_summary, load_formulas, split_manual_pages,
    validate_against_manual,
)
from .jsonutil import write_json
from tools.common_utils import dedupe

# Semantica 内部日志很多，压到 ERROR，避免构建时刷屏（不影响功能）。
logging.getLogger("semantica").setLevel(logging.ERROR)

# 中文检索模型：Semantica 默认的 BAAI/bge-small-en-v1.5 对中文短查询效果差，
# 这里统一使用中文小模型，维度 512。
VECTOR_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
VECTOR_DIMENSION = 512
# 进程内缓存：同一路径 + 同一模型的 VectorStore 只加载一次，避免重复下载/加载模型。
_VECTOR_STORE_CACHE: Dict[str, VectorStore] = {}
_TEXT_NORMALIZER = TextNormalizer()

# RDF 导出时把 metadata 字段映射到可读的命名空间谓词。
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
    "category": "https://semantica.dev/ns#category",
}

# 资料汇编中的结构标记正则。
PAGE_MARKER_RE = re.compile(r"<!--\s*page:\s*(\d+)\s*-->", re.IGNORECASE)
SOURCE_MARKER_RE = re.compile(r"<!--\s*source:\s*([^>]+?)\s*-->", re.IGNORECASE)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
PAGE_QUOTE_RE = re.compile(r"^>\s*示例页码：.*$", re.MULTILINE)


@dataclass
class Chunk:
    """一个资料分块：保留页码、章节、段落号与来源 id，供检索与引用。"""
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
    """Semantica 支撑的知识库。

    构造时自动加载 `kg.json`、`chunks.jsonl`、向量库、ProvenanceManager 与
    ContextGraph；如果知识文件不存在，对象仍可用（只是 `kg` 为空），
    CLI 会提示先运行 `python main.py build`。
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.knowledge_dir = self.root / "data" / "knowledge"
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)

        # 知识文件路径
        self.kg_path = self.knowledge_dir / "kg.json"
        self.cg_path = self.knowledge_dir / "context_graph.json"
        self.prov_path = self.knowledge_dir / "provenance.db"
        self.chunks_path = self.knowledge_dir / "chunks.jsonl"
        self.vector_store_dir = self.knowledge_dir / "vector_store"

        # 运行期状态
        self.kg: Dict[str, Any] = {"entities": [], "relationships": [], "metadata": {}}
        self.chunks: List[Chunk] = []
        self.cg: Optional[ContextGraph] = None
        self.prov: Optional[ProvenanceManager] = None
        self.vector_store: Optional[VectorStore] = None
        self.vector_store_error = ""
        self.agent_context: Optional[AgentContext] = None
        self.agent_context_error = ""
        self.centrality: Dict[str, Any] = {}
        self.centrality_all: Dict[str, Any] = {}
        self.analysis: Dict[str, Any] = {}
        self.communities: Dict[str, Any] = {}
        self.validation: Dict[str, Any] = {}
        self.build_report: Dict[str, Any] = {}
        self._chunks_by_id: Dict[str, Chunk] = {}
        self._load()

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def _safe_unlink(self, path: Path) -> None:
        """尽量删除文件；Windows 上 SQLite/向量文件可能被占用，重试几次。"""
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

    def _init_agent_context(self) -> None:
        """用 Semantica AgentContext 统一承载决策记录与图上下文。"""
        if self.agent_context is not None:
            return
        if self.vector_store is None or self.cg is None:
            return
        try:
            self.agent_context = AgentContext(
                vector_store=self.vector_store,
                knowledge_graph=self.cg,
                graph_expansion=True,
                max_expansion_hops=1,
                hybrid_alpha=0.5,
                decision_tracking=True,
                advanced_analytics=False,
                kg_algorithms=False,
                vector_store_features=False,
            )
            self.agent_context_error = ""
        except Exception as exc:
            self.agent_context_error = f"{type(exc).__name__}: {exc}"

    def _new_vector_store(self) -> VectorStore:
        """创建配置了中文 FastEmbed 模型的 VectorStore。"""
        store = VectorStore(backend="inmemory", config={"dimension": VECTOR_DIMENSION})
        store.embedder = EmbeddingGenerator(config={
            "text": {"model_name": VECTOR_MODEL_NAME, "method": "fastembed"},
        })
        return store

    @staticmethod
    def _formula_text(card: Dict[str, Any]) -> str:
        """把一张公式卡拼成用于向量化的文本（id/名称/公式/变量/条件等）。"""
        parts = [
            card.get("id", ""), card.get("name", ""), card.get("display", ""),
            card.get("category", ""), " ".join(card.get("aliases", [])),
            " ".join(card.get("keywords", [])), " ".join(card.get("tags", [])),
        ]
        for var in card.get("variables", []):
            parts.extend([var.get("symbol", ""), var.get("name", ""),
                          " ".join(var.get("aliases", []))])
        for cond in card.get("conditions", []):
            parts.append(cond.get("text", ""))
        return " ".join(str(p) for p in parts if p)

    def _build_vector_store(self) -> VectorStore:
        """用 Semantica VectorStore 为分块与公式卡建索引并持久化。"""
        store = self._new_vector_store()
        documents: List[str] = []
        metadata: List[Dict[str, Any]] = []

        # 1) 资料分块
        for chunk in self.chunks:
            documents.append(chunk.text)
            metadata.append({
                "kind": "chunk", "chunk_id": chunk.id, "page": chunk.page,
                "section": chunk.section, "paragraph": chunk.paragraph,
                "title": chunk.title, "source": chunk.source,
                "source_ids": (chunk.metadata or {}).get("source_ids", []),
            })

        # 2) 公式卡文档
        for card in load_formulas():
            documents.append(self._formula_text(card))
            metadata.append({
                "kind": "formula", "formula_id": card["id"],
                "page": int(card["source"]["page"]),
                "section": card["source"].get("section", ""),
                "output_symbol": card["output_symbol"],
            })

        store.add_documents(documents, metadata, parallel=False)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        # 覆盖旧索引前先删掉旧文件，避免残留索引与新模型混用。
        for name in ("store_data.json", "index.bin", "model.json"):
            self._safe_unlink(self.vector_store_dir / name)
        store.save(str(self.vector_store_dir))
        write_json(self.vector_store_dir / "model.json",
                   {"model": VECTOR_MODEL_NAME, "dimension": VECTOR_DIMENSION})
        self.vector_store = store
        self.vector_store_error = ""
        _VECTOR_STORE_CACHE[f"{self.vector_store_dir}|{VECTOR_MODEL_NAME}"] = store
        self._init_agent_context()
        return store

    def _load_vector_store(self) -> None:
        """优先加载构建好的向量库；缺失时保持为 None，由首次检索惰性构建。"""
        self.vector_store = None
        self.vector_store_error = ""
        if not self.chunks or not self.vector_store_dir.exists():
            return
        model_path = self.vector_store_dir / "model.json"
        try:
            model_info = json.loads(model_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if model_info.get("model") != VECTOR_MODEL_NAME:
            return
        key = f"{self.vector_store_dir}|{VECTOR_MODEL_NAME}"
        cached = _VECTOR_STORE_CACHE.get(key)
        if cached is not None:
            self.vector_store = cached
            return
        try:
            store = self._new_vector_store()
            store.load(str(self.vector_store_dir))
            if store.count():
                self.vector_store = store
                _VECTOR_STORE_CACHE[key] = store
        except Exception as exc:
            self.vector_store_error = f"{type(exc).__name__}: {exc}"

    def _ensure_vector_store(self) -> Optional[VectorStore]:
        """确保向量库可用：内存 -> 磁盘 -> 现场重建；失败返回 None。"""
        if self.vector_store is not None:
            return self.vector_store
        self._load_vector_store()
        if self.vector_store is not None:
            return self.vector_store
        if not self.chunks:
            return None
        try:
            return self._build_vector_store()
        except Exception as exc:
            self.vector_store_error = f"{type(exc).__name__}: {exc}"
            return None

    def vector_store_stats(self) -> Dict[str, Any]:
        """向量库统计（用户展示与 build_report）。"""
        store = self.vector_store
        return {
            "backend": getattr(store, "backend", "") if store is not None else "",
            "documents": int(store.count()) if store is not None and hasattr(store, "count") else 0,
            "dimension": int(getattr(store, "dimension", 0) or 0) if store is not None else 0,
            "model": VECTOR_MODEL_NAME,
            "path": str(self.vector_store_dir.relative_to(self.root)).replace("\\", "/"),
            "loaded": store is not None,
            "error": self.vector_store_error,
        }

    def _graph_terms(self, query: str, limit: int = 40) -> List[str]:
        """用 ContextGraph.find_nodes/get_neighbors 生成图扩展词。

        思路：问题里出现某个图节点内容时，把该节点的一跳邻居标签也作为
        检索词，补充“问题没直说但图上有关系”的概念。
        """
        if not self.cg:
            return []
        q = (query or "").lower()
        if not q:
            return []
        terms: List[str] = []
        try:
            for node in self.cg.find_nodes():
                content = str(node.get("content") or "").strip()
                if len(content) < 2:
                    continue
                if content.lower() in q or q in content.lower():
                    terms.append(content)
                    node_id = node.get("id")
                    if node_id:
                        for neighbor in self.neighbors(str(node_id), hops=1):
                            label = str(neighbor.get("content") or "").strip()
                            if len(label) >= 2:
                                terms.append(label)
                if len(terms) >= limit:
                    break
        except Exception:
            return []
        return dedupe(terms)[:limit]

    def _load(self) -> None:
        """加载全部知识文件并初始化图/溯源/向量库/AgentContext。"""
        # 1) 规范图谱
        if self.kg_path.exists():
            try:
                self.kg = json.loads(self.kg_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self.kg = {"entities": [], "relationships": [], "metadata": {}}

        # 2) 分块
        if self.chunks_path.exists():
            try:
                rows = [json.loads(x) for x in self.chunks_path.read_text(encoding="utf-8").splitlines() if x.strip()]
                self.chunks = [Chunk(**row) for row in rows]
            except (json.JSONDecodeError, OSError, TypeError):
                self.chunks = []
        self._chunks_by_id = {c.id: c for c in self.chunks}

        # 3) 向量库
        self._load_vector_store()

        # 4) 溯源数据库
        self.prov = ProvenanceManager(storage_path=str(self.prov_path))

        # 5) ContextGraph：优先读持久化文件；缺失/损坏时从 kg 重建。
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

        # 6) 图分析（中心性/社区/校验）与 AgentContext
        if self.kg.get("entities"):
            self.analyze()
        self._init_agent_context()

    def reset(self) -> None:
        """删除全部生成物并重置内存状态（重建图谱前调用）。"""
        self.prov = None
        self.cg = None
        gc.collect()
        names = [
            "kg.json", "kg.ttl", "context_graph.json",
            "provenance.db", "provenance.db-wal", "provenance.db-shm",
            "chunks.jsonl", "build_report.json",
            "vector_store/store_data.json", "vector_store/index.bin",
        ]
        for name in names:
            self._safe_unlink(self.knowledge_dir / name)
        self.kg = {"entities": [], "relationships": [], "metadata": {}}
        self.chunks = []
        self._chunks_by_id = {}
        self.vector_store = None
        self.vector_store_error = ""
        self.agent_context = None
        self.agent_context_error = ""
        _VECTOR_STORE_CACHE.pop(str(self.vector_store_dir), None)
        self.cg = ContextGraph(advanced_analytics=True)
        self.prov = ProvenanceManager(storage_path=str(self.prov_path))
        self.centrality = {}
        self.centrality_all = {}
        self.analysis = {}
        self.communities = {}
        self.validation = {}
        self.build_report = {}

    def save(self) -> None:
        """保存规范图谱与 ContextGraph。"""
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
            # FileIngestor 可能发出与格式相关的 warning；这里静音，失败则回退直接读文件。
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
        # 如果 FileIngestor 没返回带页标记的文本，回退到 UTF-8 直接读取。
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
            # 去掉“示例页码”引用行，避免它被当成正文检索。
            clean = PAGE_QUOTE_RE.sub("", page_text).strip()
            source_ids = [s.strip() for s in SOURCE_MARKER_RE.findall(clean)]
            headings = [m.group(2).strip() for m in HEADING_RE.finditer(clean)]
            # 取层级最深的标题作为章节名（点号最多的那个）。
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
        self._chunks_by_id = {c.id: c for c in self.chunks}
        # 分块变了，旧向量库失效；下次检索时重建。
        self.vector_store = None
        _VECTOR_STORE_CACHE.pop(f"{self.vector_store_dir}|{VECTOR_MODEL_NAME}", None)
        return out

    # ------------------------------------------------------------------
    # 建图与 Semantica 分析
    # ------------------------------------------------------------------
    def build(self, entities: Sequence[Dict[str, Any]], relationships: Sequence[Dict[str, Any]],
              similarity_threshold: float = 0.95) -> Dict[str, Any]:
        """使用 Semantica GraphBuilder 建图；失败时直接抛出可读错误。"""
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.kg = GraphBuilder(
                merge_entities=True,
                enable_temporal=True,
                entity_resolution={"similarity_threshold": similarity_threshold},
            ).build({"entities": list(entities), "relationships": list(relationships)})
        except Exception as exc:
            raise RuntimeError(
                "Semantica GraphBuilder 构建失败；请检查 data/raw/formulas.json "
                f"与资料汇编。底层错误：{type(exc).__name__}: {exc}"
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
        self._build_vector_store()
        self.build_report.update({
            "pipeline": (
                "FileIngestor -> TextSplitter -> rule extraction -> GraphBuilder -> "
                "GraphValidator -> ContextGraph -> ProvenanceManager -> VectorStore -> exporters"
            ),
            "extraction": summary,
            "chunks": len(chunks),
            "vector_store": self.vector_store_stats(),
            "knowledge_files": sorted(
                [p.name for p in self.knowledge_dir.iterdir() if p.is_file()]
                + [p.name for p in self.knowledge_dir.iterdir() if p.is_dir()]
            ),
            "manual_pages": len(split_manual_pages(MANUAL_PATH.read_text(encoding="utf-8"))),
        })
        write_json(self.knowledge_dir / "build_report.json", self.build_report)
        return self.build_report

    def _sync_context_graph(self) -> None:
        """把 kg.json 的实体/关系同步进 ContextGraph（供邻居/路径查询）。"""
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

    def _rebuild_provenance(self) -> None:
        """重建 ProvenanceManager 血链：实体级 + 关键关系级。"""
        self.prov = None
        gc.collect()
        for suffix in ("", "-wal", "-shm"):
            self._safe_unlink(Path(str(self.prov_path) + suffix))
        self.prov = ProvenanceManager(storage_path=str(self.prov_path))

        # 实体级：每个实体记录来源文档、页码/位置、引文、置信度。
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

        # 关系级血链：重点记录 公式->来源、公式->变量、公式->条件、公式->类别。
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
        """调用 Semantica 的图分析算法；任何单项失败都不影响其他项。"""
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
    def neighbors(self, node_id: str, hops: int = 1,
                  relationship_types: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """ContextGraph 邻居查询；异常时返回空列表。"""
        if not self.cg:
            return []
        try:
            return self.cg.get_neighbors(node_id, hops=hops, relationship_types=relationship_types)
        except Exception:
            return []

    def formula_graph_id(self, formula_id: str) -> str:
        """把公式 id 转成图中节点 id：`ev100` -> `FORMULA:ev100`。"""
        if str(formula_id).startswith("FORMULA:"):
            return str(formula_id)
        return f"FORMULA:{formula_id}"

    def formula_neighbors(self, formula_id: str, hops: int = 1) -> List[Dict[str, Any]]:
        """公式节点的一跳（或多跳）邻居。"""
        return self.neighbors(self.formula_graph_id(formula_id), hops=hops)

    def formula_context(self, formula_id: str) -> Dict[str, Any]:
        """公式的图上下文：邻居按类型分组（变量/条件/来源/类别/常数）。"""
        fid = self.formula_graph_id(formula_id)
        neigh = self.formula_neighbors(formula_id, hops=1)
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for item in neigh:
            grouped[str(item.get("type", "ENTITY"))].append(item)
        return {"formula_graph_id": fid, "neighbors": neigh, "grouped": dict(grouped)}

    def source_for_formula(self, formula_id: str) -> Dict[str, Any]:
        """通过 CITES 边找公式的来源页；找不到则退回实体 metadata。"""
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
        """按 id 在 kg 中查找实体。"""
        target = str(entity_id)
        for e in self.kg.get("entities", []):
            if str(e.get("id")) == target:
                return e
        return None

    def provenance(self, entity_id: str) -> Dict[str, Any]:
        """查询实体血链；公式 id 会自动补 `FORMULA:` 前缀。"""
        if not self.prov:
            return {}
        eid = self.formula_graph_id(entity_id) if entity_id in self.formula_ids() else str(entity_id)
        try:
            return self.prov.get_lineage(eid)
        except Exception as exc:
            return {"entity_id": eid, "error": f"{type(exc).__name__}: {exc}", "lineage_chain": []}

    def provenance_statistics(self) -> Dict[str, Any]:
        """溯源统计 + 完整性校验结果。"""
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
        """返回图中所有 FORMULA 实体的 id 列表。"""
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

    def record_decision(self, category: str, scenario: str, reasoning: str,
                        outcome: str, confidence: float, entities: List[str],
                        metadata: Optional[Dict[str, Any]] = None) -> str:
        """写 Agent 决策记录：优先 AgentContext，其次 ContextGraph。"""
        if self.agent_context is None:
            self._init_agent_context()
        if self.agent_context is not None:
            try:
                return self.agent_context.record_decision(
                    category=category, scenario=scenario, reasoning=reasoning,
                    outcome=outcome, confidence=float(confidence), entities=entities,
                    cross_system_context=metadata or None,
                    decision_maker="semantica-agent",
                )
            except Exception:
                pass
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

    def find_precedents(self, scenario: str, limit: int = 10) -> List[Dict[str, Any]]:
        """查相似场景的历史决策先例。"""
        if self.agent_context is None:
            self._init_agent_context()
        try:
            if self.agent_context is not None:
                rows = self.agent_context.find_precedents(scenario, limit=limit)
            elif self.cg is not None:
                rows = self.cg.find_precedents(scenario, limit=limit)
            else:
                return []
        except Exception:
            return []
        return [row.to_dict() if hasattr(row, "to_dict") else dict(row) for row in rows]

    def trace_decision(self, decision_id: str) -> Dict[str, Any]:
        """查看某条决策的因果链。"""
        if self.agent_context is not None:
            try:
                chain = self.agent_context.get_causal_chain(decision_id)
                if chain:
                    return {"chain": chain}
            except Exception:
                pass
        if not self.cg:
            return {}
        try:
            return self.cg.trace_decision_chain(decision_id)
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def save_context_graph(self) -> None:
        """把运行期决策/图状态写回 context_graph.json。"""
        if self.cg is not None:
            self.cg.save_to_file(self.cg_path)

    def add_causal_relationship(self, source_decision_id: str, target_decision_id: str,
                                relationship_type: str = "INFLUENCED") -> None:
        """在两条决策之间加因果边（工具调用 -> 最终回答）。"""
        if self.cg is None:
            return
        try:
            self.cg.add_causal_relationship(
                source_decision_id, target_decision_id, relationship_type
            )
        except Exception:
            pass

    def stats(self) -> Dict[str, Any]:
        """汇总知识图谱统计，供 CLI stats/build/demo 展示。"""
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
            "vector_store": self.vector_store_stats(),
            "agent_context": {"enabled": self.agent_context is not None,
                              "error": self.agent_context_error},
            "centrality_method": "CentralityCalculator.calculate_all_centrality",
            "graph_analyzer": "GraphAnalyzer.analyze_graph",
            "community_detector": "CommunityDetector.detect_communities(louvain)",
            "graph_validator": "GraphValidator.validate",
        }

    # ------------------------------------------------------------------
    # 导出
    # ------------------------------------------------------------------
    def export_all(self) -> None:
        """导出 kg.json 与 kg.ttl；ContextGraph 也一并持久化。"""
        if not self.kg.get("entities"):
            return
        out = self.knowledge_dir
        write_json(self.kg_path, self.kg)
        RDFExporter().export_knowledge_graph(
            self.kg, out / "kg.ttl", format="turtle", metadata_terms=SEMANTICA_METADATA_TERMS,
        )
        if self.cg is not None:
            self.cg.save_to_file(self.cg_path)

    # ------------------------------------------------------------------
    # 检索：Semantica VectorStore + ContextGraph 图扩展
    # ------------------------------------------------------------------
    def _normalize_query(self, query: str) -> str:
        """用 Semantica TextNormalizer 做查询规范化。"""
        return _TEXT_NORMALIZER.normalize_text(
            query or "", unicode_form="NFKC", case="preserve"
        ).strip()

    @staticmethod
    def _chunk_row(chunk: Chunk, vector_score: float, graph_score: float) -> Dict[str, Any]:
        """把分块检索结果整理成统一行；图分只作为小幅加成。"""
        return {
            "score": round(float(vector_score) + 0.15 * float(graph_score), 4),
            "vector_score": round(float(vector_score), 4),
            "graph_score": round(float(graph_score), 4),
            "text": chunk.text, "source": chunk.source, "title": chunk.title,
            "page": chunk.page, "section": chunk.section, "paragraph": chunk.paragraph,
            "chunk_id": chunk.id, "source_ids": (chunk.metadata or {}).get("source_ids", []),
        }

    def search(self, query: str, top_k: int = 5, expand: bool = True) -> List[Dict[str, Any]]:
        """Semantica VectorStore 语义检索 + ContextGraph 一跳图扩展。"""
        if not self.chunks:
            return []
        q = self._normalize_query(query)
        if not q:
            return []
        terms = self._graph_terms(q) if expand and self.cg else []
        store = self._ensure_vector_store()
        if store is None:
            # 向量库不可用时退化为图词项命中，不再回退到手写 BM25/TF-IDF。
            if not terms:
                return []
            rows = []
            for chunk in self.chunks:
                text_lower = chunk.text.lower()
                hits = sum(1 for term in terms if term.lower() in text_lower)
                if hits:
                    rows.append(self._chunk_row(chunk, 0.0, min(1.0, hits / 3)))
            rows.sort(key=lambda row: (row["score"], row["page"]), reverse=True)
            return rows[:top_k]

        # 多取一些结果，过滤掉 formula 文档后仍能保证 top_k 个分块。
        results = store.search(q, limit=max(top_k * 4, top_k))
        rows: List[Dict[str, Any]] = []
        for result in results:
            meta = result.get("metadata") or {}
            if meta.get("kind") != "chunk":
                continue
            chunk = self._chunks_by_id.get(str(meta.get("chunk_id") or ""))
            if chunk is None:
                continue
            text_lower = chunk.text.lower()
            hits = sum(1 for term in terms if term.lower() in text_lower) if terms else 0
            graph_score = min(1.0, hits / 3) if terms else 0.0
            rows.append(self._chunk_row(chunk, float(result.get("score") or 0.0), graph_score))
        rows.sort(key=lambda row: (row["score"], row["page"]), reverse=True)
        return rows[:top_k]

    def formula_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """VectorStore 公式文档检索 + ContextGraph 公式节点/邻居匹配。"""
        q = self._normalize_query(query)
        if not q:
            return []
        cards = {card["id"]: card for card in load_formulas()}
        store = self._ensure_vector_store()
        if store is None:
            return []

        # 1) 图分：公式节点的名称/别名/关键词命中 + 邻居数量。
        graph_scores: Dict[str, float] = {}
        graph_neighbors: Dict[str, int] = {}
        hits_by_id: Dict[str, List[str]] = {}
        if self.cg:
            query_lower = q.lower()
            try:
                for node in self.cg.find_nodes(node_type="FORMULA"):
                    meta = node.get("metadata") or {}
                    fid = str(meta.get("formula_id") or "")
                    if fid not in cards:
                        continue
                    labels = [str(node.get("content") or "")] + _as_list(meta.get("aliases"))
                    labels += _as_list(meta.get("keywords"))
                    hits = [label for label in labels
                            if len(str(label)) >= 2 and str(label).lower() in query_lower]
                    if not hits:
                        continue
                    neighbors = self.neighbors(str(node.get("id")), hops=1)
                    graph_neighbors[fid] = len(neighbors)
                    graph_scores[fid] = min(1.0, (len(hits) + len(neighbors) * 0.05) / 3)
                    hits_by_id[fid] = dedupe(hits)
            except Exception:
                graph_scores = {}

        # 2) 向量分：从 VectorStore 取公式文档结果。
        rows: Dict[str, Dict[str, Any]] = {}
        for result in store.search(q, limit=max(top_k * 4, top_k)):
            meta = result.get("metadata") or {}
            if meta.get("kind") != "formula":
                continue
            fid = str(meta.get("formula_id") or "")
            card = cards.get(fid)
            if card is None:
                continue
            vector_score = float(result.get("score") or 0.0)
            graph_score = graph_scores.get(fid, 0.0)
            rows[fid] = {
                "formula_id": fid, "name": card["name"], "display": card["display"],
                "output_symbol": card["output_symbol"], "category": card.get("category", ""),
                "score": round(vector_score + 0.35 * graph_score, 4),
                "vector_score": round(vector_score, 4),
                "graph_score": round(graph_score, 4),
                "hits": hits_by_id.get(fid, []),
                "graph_neighbors": graph_neighbors.get(fid, 0),
                "page": int(card["source"]["page"]),
                "section": card["source"].get("section", ""),
                "graph_id": f"FORMULA:{fid}",
            }

        # 3) 只在图上命中的公式也补进来，避免向量召回漏掉显式符号。
        for fid, graph_score in graph_scores.items():
            if fid in rows:
                continue
            card = cards[fid]
            rows[fid] = {
                "formula_id": fid, "name": card["name"], "display": card["display"],
                "output_symbol": card["output_symbol"], "category": card.get("category", ""),
                "score": round(0.35 * graph_score, 4),
                "vector_score": 0.0, "graph_score": round(graph_score, 4),
                "hits": hits_by_id.get(fid, []),
                "graph_neighbors": graph_neighbors.get(fid, 0),
                "page": int(card["source"]["page"]),
                "section": card["source"].get("section", ""),
                "graph_id": f"FORMULA:{fid}",
            }

        result_rows = list(rows.values())
        result_rows.sort(key=lambda row: (row["score"], row["page"]), reverse=True)
        return result_rows[:top_k]


def _semantica_version() -> str:
    """返回 Semantica 版本号；导入失败时返回项目验证过的 0.7.0。"""
    try:
        import semantica
        return str(getattr(semantica, "__version__", "0.7.0"))
    except Exception:
        return "0.7.0"


def _count_by(items: Iterable[Dict[str, Any]], key: str) -> Dict[str, int]:
    """按某字段计数（实体类型/关系类型）。"""
    out: Dict[str, int] = {}
    for item in items:
        value = str(item.get(key, "UNKNOWN"))
        out[value] = out.get(value, 0) + 1
    return out


def _as_list(value: Any) -> List[str]:
    """把可能是字符串/列表的 metadata 值统一成字符串列表。

    有些导出会把列表序列化成字符串（如 `"[a, b]"` 或 `"['a', 'b']"`）。
    优先用标准库 `ast.literal_eval`（能正确处理单/双引号），失败再退回 JSON。
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value]
    if isinstance(value, str):
        if not value.strip():
            return []
        if value.startswith("[") and value.endswith("]"):
            for parser in (ast.literal_eval, json.loads):
                try:
                    parsed = parser(value)
                    if isinstance(parsed, (list, tuple, set)):
                        return [str(v) for v in parsed]
                except (ValueError, SyntaxError, json.JSONDecodeError):
                    continue
        return [value]
    return [str(value)]
