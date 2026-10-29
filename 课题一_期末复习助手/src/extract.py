# -*- coding: utf-8 -*-
"""中文数据结构讲义的概念与关系抽取。

领域抽取不依赖 Semantica 内置 NER：本机 Semantica 的英文 spaCy 模型无法识别中文。
本模块只产出与 Semantica GraphBuilder 对齐的 ``entities`` / ``relationships``，
图的构建、实体合并、中心性、查询与溯源全部交给 ``src.semantica_kb``。
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

CJK_RE = re.compile(r"[㐀-鿿]")
EN_ALNUM_RE = re.compile(r"[A-Za-z0-9_]")
SENTENCE_END = set("。！？；!?;\n")
DEFINITION_VERBS = ("包括", "包含", "分为")
PREREQ_MARKERS = ("之前", "先修", "基础", "依赖", "前置")


@dataclass(frozen=True)
class ConceptSpec:
    canonical: str
    type: str
    lecture: int
    aliases: Tuple[str, ...]


@dataclass
class Section:
    heading: str
    text: str


@dataclass
class SourceDocument:
    doc_id: str
    title: str
    source: str
    page: int
    kind: str  # lecture / syllabus / exam
    text: str
    sections: List[Section] = field(default_factory=list)

    @property
    def han_chars(self) -> int:
        return len(CJK_RE.findall(self.text))


@dataclass(frozen=True)
class Mention:
    concept: str
    alias: str
    start: int
    end: int
    quote: str
    source: str
    page: int
    section: str
    kind: str


@dataclass
class ExtractionResult:
    entities: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]
    mentions: List[Mention]
    documents: List[SourceDocument]
    exam_hits: Dict[str, int]
    exam_hit_details: List[Dict[str, Any]]
    stats: Dict[str, Any]

    def lecture_mention_counts(self) -> Dict[str, int]:
        counter = Counter(m.concept for m in self.mentions if m.kind == "lecture")
        return dict(counter)

    def source_map(self) -> Dict[str, Dict[str, Any]]:
        return {e["id"]: (e.get("metadata") or {}) for e in self.entities}

    def to_raw_snapshot(self) -> Dict[str, Any]:
        return {
            "entities": self.entities,
            "relationships": self.relationships,
            "exam_hits": self.exam_hits,
            "stats": self.stats,
        }


class ConceptLexicon:
    """概念别名表：最长匹配优先，避免“树”覆盖“二叉树”。"""

    def __init__(self, concepts: Sequence[ConceptSpec]):
        self.concepts = list(concepts)
        self.by_canonical = {c.canonical: c for c in self.concepts}
        self._alias_rows: List[Tuple[str, str]] = []
        for c in self.concepts:
            aliases = {c.canonical, *c.aliases}
            for alias in aliases:
                if alias.strip():
                    self._alias_rows.append((alias, c.canonical))
        # 长别名优先，保证“二叉树”不会被“树”覆盖
        self._alias_rows.sort(key=lambda x: (-len(x[0]), x[0]))
        self.alias_to_canonical = {a.lower(): c for a, c in self._alias_rows}

    @classmethod
    def from_json(cls, path: Path) -> "ConceptLexicon":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        specs = []
        for row in data["concepts"]:
            specs.append(ConceptSpec(
                canonical=row["canonical"],
                type=row.get("type", "CONCEPT"),
                lecture=int(row.get("lecture", 0)),
                aliases=tuple(row.get("aliases", [])),
            ))
        return cls(specs)

    def canonicalize(self, text: str) -> str:
        """把恰好是别名的文本归一化；否则原样返回。"""
        raw = (text or "").strip()
        return self.alias_to_canonical.get(raw.lower(), raw)

    def aliases_for(self, canonical: str) -> List[str]:
        spec = self.by_canonical.get(canonical)
        if not spec:
            return []
        return list(dict.fromkeys([spec.canonical, *spec.aliases]))

    def _valid_ascii_boundary(self, text: str, start: int, end: int, alias: str) -> bool:
        if not re.search(r"[A-Za-z]", alias):
            return True
        before = text[start - 1] if start > 0 else ""
        after = text[end] if end < len(text) else ""
        if before and EN_ALNUM_RE.match(before):
            return False
        if after and EN_ALNUM_RE.match(after):
            return False
        return True

    def detect(self, text: str) -> List[Mention]:
        """返回最长、互不重叠的概念提及（仍可能同一 canonical 多次出现）。"""
        if not text:
            return []
        low = text.lower()
        candidates: List[Tuple[int, int, str, str]] = []
        for alias, canonical in self._alias_rows:
            needle = alias.lower()
            start = 0
            while True:
                idx = low.find(needle, start)
                if idx < 0:
                    break
                end = idx + len(needle)
                if self._valid_ascii_boundary(low, idx, end, needle):
                    candidates.append((idx, end, canonical, alias))
                start = idx + max(1, len(needle))
        # 最长优先，再做区间占位，避免子串重复
        candidates.sort(key=lambda x: (-(x[1] - x[0]), x[0], x[2]))
        occupied = [False] * len(text)
        selected: List[Tuple[int, int, str, str]] = []
        for start, end, canonical, alias in candidates:
            if any(occupied[start:end]):
                continue
            selected.append((start, end, canonical, alias))
            for i in range(start, end):
                occupied[i] = True
        selected.sort(key=lambda x: x[0])
        out: List[Mention] = []
        for start, end, canonical, alias in selected:
            quote = sentence_at(text, start, end)
            out.append(Mention(
                concept=canonical, alias=text[start:end], start=start, end=end,
                quote=quote, source="", page=0, section="", kind="",
            ))
        return out


def sentence_at(text: str, start: int, end: int) -> str:
    """取包含 [start,end) 的完整句子，去掉 Markdown 标记。"""
    left = start
    while left > 0 and text[left - 1] not in SENTENCE_END:
        left -= 1
    right = end
    while right < len(text) and text[right] not in SENTENCE_END:
        right += 1
    if right < len(text) and text[right] in "。！？；!?;":
        right += 1
    sentence = text[left:right].strip()
    sentence = re.sub(r"^[#>*\-\s]+", "", sentence)
    sentence = re.sub(r"\s+", " ", sentence).strip()
    if len(sentence) > 220:
        sentence = sentence[:217] + "..."
    return sentence


def split_sentences_with_offsets(text: str) -> List[Tuple[int, int, str]]:
    rows: List[Tuple[int, int, str]] = []
    start = 0
    for i, ch in enumerate(text):
        if ch in SENTENCE_END:
            piece = text[start:i + 1].strip()
            if piece:
                rows.append((start, i + 1, piece))
            start = i + 1
    tail = text[start:].strip()
    if tail:
        rows.append((start, len(text), tail))
    return rows


def _page_from_name(name: str) -> Tuple[int, str]:
    m = re.search(r"第\s*(\d+)\s*讲", name)
    if m:
        return int(m.group(1)), "lecture"
    if "past_exam" in name.lower():
        return 1, "exam"
    if "syllabus" in name.lower():
        return 1, "syllabus"
    return 1, "other"


def load_raw_documents(raw_dir: Path) -> List[SourceDocument]:
    docs: List[SourceDocument] = []
    for path in sorted(Path(raw_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        title_match = re.search(r"^#\s+(.+)$", text, re.M)
        title = title_match.group(1).strip() if title_match else path.stem
        page, kind = _page_from_name(path.name)
        sections: List[Section] = []
        matches = list(re.finditer(r"^##\s+(.+)$", text, re.M))
        if not matches:
            body = re.sub(r"^#\s+.+$", "", text, count=1, flags=re.M).strip()
            sections.append(Section(heading=title, text=body))
        else:
            preamble = text[:matches[0].start()]
            preamble = re.sub(r"^#\s+.+$", "", preamble, count=1, flags=re.M).strip()
            if preamble:
                sections.append(Section(heading="导言", text=preamble))
            for i, m in enumerate(matches):
                end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                body = text[m.end():end].strip()
                sections.append(Section(heading=m.group(1).strip(), text=body))
        docs.append(SourceDocument(
            doc_id=path.stem, title=title, source=path.name,
            page=page, kind=kind, text=text, sections=sections,
        ))
    # 讲义在前，按讲次；其后大纲、往年题，便于稳定选择首选出处
    kind_order = {"lecture": 0, "syllabus": 1, "exam": 2, "other": 3}
    docs.sort(key=lambda d: (kind_order.get(d.kind, 9), d.page, d.source))
    return docs


def _dedupe_mentions(mentions: Iterable[Mention]) -> List[Mention]:
    seen = set()
    out = []
    for m in mentions:
        key = (m.concept, m.alias, m.start, m.end, m.source, m.section)
        if key in seen:
            continue
        seen.add(key)
        out.append(m)
    return out


def _make_relation(source: str, target: str, rel_type: str, confidence: float,
                   doc: SourceDocument, heading: str, quote: str, rule: str,
                   existing: Dict[Tuple[str, str, str], Dict[str, Any]]) -> None:
    if not source or not target or source == target:
        return
    key = (source, target, rel_type)
    if key in existing:
        return
    evidence = quote if quote else f"{doc.title} / {heading}"
    existing[key] = {
        "source": source,
        "target": target,
        "type": rel_type,
        "confidence": round(float(confidence), 3),
        "metadata": {
            "source": doc.source,
            "page": doc.page,
            "section": heading,
            "quote": evidence,
            "evidence": evidence,
            "extractor_rule": rule,
        },
    }


def _unique_in_order(values: Iterable[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _extract_sentence_relations(sentence: str, lexicon: ConceptLexicon,
                                doc: SourceDocument, heading: str,
                                existing: Dict[Tuple[str, str, str], Dict[str, Any]]) -> None:
    mentions = lexicon.detect(sentence)
    if not mentions:
        return
    # 唯一提及（同一句子内同一 canonical 只保留第一次）
    uniq: List[Mention] = []
    seen = set()
    for m in mentions:
        if m.concept not in seen:
            seen.add(m.concept)
            uniq.append(m)
    quote = sentence.strip()

    # 1) 定义：X 是/属于 ... 的 Y
    for i, a in enumerate(uniq):
        for b in uniq[i + 1:]:
            between = sentence[a.end:b.start]
            after = sentence[b.end:]
            if not re.match(r"^\s*(是|属于)", between):
                continue
            # 定义关系必须位于同一分句，避免跨逗号/冒号误连
            if re.search(r"[，,；;。！？!?:：]", between):
                continue
            relation_like = (
                "一种" in between or "一类" in between or "一个" in between
                or between.rstrip().endswith("的")
                or after.lstrip().startswith("的")
            )
            if relation_like:
                _make_relation(a.concept, b.concept, "IS_A", 0.95, doc, heading,
                               quote, "definition_pattern", existing)

    # 2) 包含：X 包括/包含/分为 Y、Z
    for verb in DEFINITION_VERBS:
        pos = sentence.find(verb)
        if pos < 0:
            continue
        prefix = sentence[:pos]
        # “典型应用包括……”是举例，不是概念包含
        if any(marker in prefix for marker in ("应用", "场景", "例如", "诸如")):
            break
        left = [m for m in mentions if m.end <= pos]
        tail = re.split(r"[，,；;。！？!?:：]", sentence[pos + len(verb):], maxsplit=1)[0]
        tail_start = pos + len(verb)
        tail_end = tail_start + len(tail)
        right = [m for m in mentions if m.start >= tail_start and m.end <= tail_end]
        if left and right:
            source = left[-1].concept
            for target in _unique_in_order(m.concept for m in right):
                if target != source:
                    _make_relation(source, target, "CONTAINS", 0.9, doc, heading,
                                   quote, f"contains_pattern:{verb}", existing)
        break

    # 3) 先修关系：在学习 X 之前需要掌握 Y / X 以 Y 为基础 / X 依赖 Y
    if "之前" in sentence and ("掌握" in sentence or "学习" in sentence or "基础" in sentence):
        before_pos = sentence.find("之前")
        left = [m for m in mentions if m.end <= before_pos]
        right = [m for m in mentions if m.start >= before_pos]
        if left and right:
            target = left[-1].concept
            source = right[0].concept
            _make_relation(source, target, "PREREQUISITE_OF", 0.92,
                           doc, heading, quote, "prereq_pattern:before", existing)
    if ("以" in sentence and ("为基础" in sentence or "为先修" in sentence)) or "依赖" in sentence:
        marker = "依赖" if "依赖" in sentence else "以"
        pos = sentence.find(marker)
        left = [m for m in mentions if m.end <= pos]
        right = [m for m in mentions if m.start >= pos + len(marker)]
        if left and right:
            target = left[-1].concept
            source = right[0].concept
            _make_relation(source, target, "PREREQUISITE_OF", 0.9,
                           doc, heading, quote, "prereq_pattern:depends", existing)
    m = re.search(r"(.+?)是(.+?)的(先修|基础)", sentence)
    if m:
        pos_is = sentence.find("是")
        left = [x for x in mentions if x.end <= pos_is]
        right = [x for x in mentions if x.start >= pos_is + 1]
        if left and right:
            _make_relation(left[-1].concept, right[0].concept,
                           "PREREQUISITE_OF", 0.88, doc, heading, quote,
                           "prereq_pattern:is_prereq", existing)


def _build_entities(documents: Sequence[SourceDocument], all_mentions: Sequence[Mention],
                    lexicon: ConceptLexicon) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Mention]] = defaultdict(list)
    for m in all_mentions:
        grouped[m.concept].append(m)
    kind_rank = {"lecture": 3, "syllabus": 2, "exam": 1, "other": 0}
    section_pos: Dict[Tuple[str, str], int] = {}
    for doc in documents:
        for i, section in enumerate(doc.sections):
            section_pos[(doc.source, section.heading)] = i
    entities: List[Dict[str, Any]] = []
    for spec in lexicon.concepts:
        hits = grouped.get(spec.canonical, [])
        if not hits:
            continue
        def hit_order(m: Mention) -> Tuple[int, int, int, int, str, int, int]:
            # 优先选择概念所属讲次的讲义，并优先选择标题或定义句相关的出处
            preferred = 0 if spec.lecture and m.page == spec.lecture else 1
            heading_low = m.section.lower()
            heading_match = 0 if any(
                alias.lower() in heading_low for alias in lexicon.aliases_for(spec.canonical)
            ) else 1
            quote_clean = m.quote.strip()
            starts_with_concept = 0 if any(
                quote_clean.lower().startswith(alias.lower())
                for alias in lexicon.aliases_for(spec.canonical)
            ) else 1
            return (
                preferred,
                -kind_rank.get(m.kind, 0),
                heading_match,
                starts_with_concept,
                m.source,
                section_pos.get((m.source, m.section), 999),
                m.start,
            )
        hits.sort(key=hit_order)
        primary = hits[0]
        # 每个“资料 + 小节”保留一条溯源记录；同一小节内多处出现只记录一次
        occurrences = []
        seen_loc = set()
        for m in hits:
            key = (m.source, m.page, m.section)
            if key in seen_loc:
                continue
            seen_loc.add(key)
            occurrences.append({
                "source": m.source, "page": m.page, "section": m.section,
                "quote": m.quote, "alias": m.alias, "kind": m.kind,
            })
        entities.append({
            "id": spec.canonical,
            "name": spec.canonical,
            "type": spec.type,
            "confidence": 0.95,
            "metadata": {
                "source": primary.source,
                "page": primary.page,
                "section": primary.section,
                "quote": primary.quote,
                "aliases": lexicon.aliases_for(spec.canonical),
                "occurrences": occurrences[:40],
                "lecture_mentions": sum(1 for m in hits if m.kind == "lecture"),
                "all_mentions": len(hits),
                "lexicon_lecture": spec.lecture,
            },
        })
    return entities


def _exam_hit_details(documents: Sequence[SourceDocument], lexicon: ConceptLexicon) -> Tuple[Dict[str, int], List[Dict[str, Any]]]:
    exam_docs = [d for d in documents if d.kind == "exam"]
    counts: Counter = Counter()
    details: List[Dict[str, Any]] = []
    for doc in exam_docs:
        # 往年题以 ### 题号分隔；没有 ### 时按大节统计
        blocks: List[Tuple[str, str]] = []
        parts = re.split(r"^###\s+(.+)$", doc.text, flags=re.M)
        if len(parts) >= 3:
            for i in range(1, len(parts), 2):
                blocks.append((parts[i].strip(), parts[i + 1].strip()))
        else:
            for section in doc.sections:
                blocks.append((section.heading, section.text))
        for title, block in blocks:
            concepts = _unique_in_order(m.concept for m in lexicon.detect(block))
            if not concepts:
                continue
            for concept in concepts:
                counts[concept] += 1
            details.append({
                "source": doc.source, "page": doc.page, "question": title,
                "concepts": concepts, "quote": sentence_at(block, 0, min(1, len(block))),
            })
    return dict(counts), details


def extract_corpus(raw_dir: Path, aliases_path: Path) -> ExtractionResult:
    """确定性中文规则抽取，不依赖网络或大模型。"""
    lexicon = ConceptLexicon.from_json(aliases_path)
    documents = load_raw_documents(raw_dir)
    all_mentions: List[Mention] = []
    relationships: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    for doc in documents:
        for section in doc.sections:
            base_mentions = lexicon.detect(section.text)
            for m in base_mentions:
                all_mentions.append(Mention(
                    concept=m.concept, alias=m.alias, start=m.start, end=m.end,
                    quote=m.quote, source=doc.source, page=doc.page,
                    section=section.heading, kind=doc.kind,
                ))
            # 往年题只提供提及频率，不参与定义/先修关系抽取
            if doc.kind == "exam":
                continue
            for _, _, sentence in split_sentences_with_offsets(section.text):
                clean = re.sub(r"^[#>*\-\s]+", "", sentence).strip()
                if clean:
                    _extract_sentence_relations(clean, lexicon, doc, section.heading, relationships)

            # 4) 同章共现：同一小节中的不同概念对
            concepts = _unique_in_order(m.concept for m in base_mentions)
            semantic_pairs = {
                frozenset((r["source"], r["target"]))
                for r in relationships.values()
                if r["type"] in {"IS_A", "CONTAINS", "PREREQUISITE_OF"}
            }
            if len(concepts) >= 2:
                evidence = ""
                for _, _, sentence in split_sentences_with_offsets(section.text):
                    if any(c in sentence for c in concepts):
                        evidence = sentence.strip()
                        break
                # 仅连接邻近出现的一对概念，避免产生 O(k^2) 条弱共现边
                for a, b in zip(concepts, concepts[1:]):
                    if frozenset((a, b)) in semantic_pairs:
                        continue
                    _make_relation(a, b, "CO_OCCURS_WITH", 0.55, doc,
                                   section.heading, evidence,
                                   "same_section_cooccurrence", relationships)

    all_mentions = _dedupe_mentions(all_mentions)
    entities = _build_entities(documents, all_mentions, lexicon)
    entity_ids = {e["id"] for e in entities}
    relationships = {
        k: v for k, v in relationships.items()
        if v["source"] in entity_ids and v["target"] in entity_ids and v["source"] != v["target"]
    }
    exam_hits, exam_details = _exam_hit_details(documents, lexicon)
    lecture_counts = Counter(m.concept for m in all_mentions if m.kind == "lecture")
    rel_counts = Counter(r["type"] for r in relationships.values())
    stats = {
        "documents": len(documents),
        "sections": sum(len(d.sections) for d in documents),
        "han_chars": sum(d.han_chars for d in documents),
        "lectures": sum(1 for d in documents if d.kind == "lecture"),
        "mentions": len(all_mentions),
        "entities": len(entities),
        "relationships": len(relationships),
        "concepts": len(entities),
        "core_concepts": sum(1 for e in entities if e["type"] == "CONCEPT"),
        "lecture_mentions": dict(lecture_counts),
        "exam_hits": exam_hits,
        "relation_types": dict(rel_counts),
        "extractor": "Chinese rule/lexicon extraction",
        "aliases_file": Path(aliases_path).name,
    }
    return ExtractionResult(
        entities=entities,
        relationships=sorted(relationships.values(), key=lambda r: (r["type"], r["source"], r["target"])),
        mentions=all_mentions,
        documents=documents,
        exam_hits=exam_hits,
        exam_hit_details=exam_details,
        stats=stats,
    )
