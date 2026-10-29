# -*- coding: utf-8 -*-
"""复习助手业务服务：重点排序、提纲、出题、判分、错题本、知识点定位。

所有知识事实来自 Semantica 知识图谱（``SemanticaKB``）与规则抽取结果；
SQLite 只记录作答/错题状态。找不到知识点时明确拒答，不编造出处。
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .config import (
    ALIASES_PATH, IMPORTANCE_WEIGHTS, MAX_AGENT_STEPS, NO_RESULT_TEXT,
    PROJECT_ROOT, QUIZ_TYPES, RAW_DIR,
)
from .extract import ConceptLexicon, ExtractionResult, extract_corpus, split_sentences_with_offsets
from .semantica_kb import SemanticaKB
from .store import ReviewStore

RELATION_LABELS = {
    "IS_A": "是一种/属于",
    "CONTAINS": "包含",
    "PREREQUISITE_OF": "是先修",
    "CO_OCCURS_WITH": "同章共现",
    "RELATED_TO": "相关",
}

# 仅用于“无实体命中”时的检索门控：去掉疑问/客套 bigram，避免 BM25 被“在哪里”等词带偏
QUERY_STOP_BIGRAMS = {
    "在哪", "哪里", "哪一", "哪门", "这门", "讲什", "么讲", "什么", "怎么",
    "如何", "为什", "什么", "是什", "习是", "请问", "请解", "解释", "介绍",
    "一下", "课程", "资料", "复习", "考试", "是否", "哪些", "怎样", "么样",
    "的是", "的是", "有什", "么操", "道题", "不会", "会做",
}


def query_bigrams(text: str) -> List[str]:
    """与服务端 BM25 一致的中文 bigram / 英文 token 近似切分。"""
    low = (text or "").lower()
    tokens = re.findall(r"[a-z0-9_./+#-]+", low)
    for run in re.findall(r"[㐀-鿿]+", low):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens



def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").strip().lower())


def source_basename(source: str) -> str:
    return Path(str(source)).name


class ReviewService:
    def __init__(self, root: Path = PROJECT_ROOT, raw_dir: Path = RAW_DIR,
                 aliases_path: Path = ALIASES_PATH,
                 db_path: Optional[Path] = None):
        self.root = Path(root)
        self.raw_dir = Path(raw_dir)
        self.aliases_path = Path(aliases_path)
        self.db_path = Path(db_path) if db_path else self.root / "data" / "review_state.db"
        self.lexicon = ConceptLexicon.from_json(self.aliases_path)
        self.kb = SemanticaKB(self.root, namespace="data_structures_final_review")
        self.store = ReviewStore(self.db_path)
        self._extraction: Optional[ExtractionResult] = None
        self._anchor_terms: Optional[Set[str]] = None

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------
    def extraction(self, force: bool = False) -> ExtractionResult:
        if force or self._extraction is None:
            self._extraction = extract_corpus(self.raw_dir, self.aliases_path)
        return self._extraction

    def build_knowledge(self, rebuild: bool = True) -> Dict[str, Any]:
        if rebuild:
            self.kb.reset()
        extraction = self.extraction(force=True)
        ingested: List[Dict[str, Any]] = []
        for doc in extraction.documents:
            path = self.raw_dir / doc.source
            try:
                chunks = self.kb.ingest_document_sections(
                    path=path, doc_id=doc.doc_id, title=doc.title,
                    page=doc.page,
                    sections=[(section.heading, section.text) for section in doc.sections],
                )
                ingested.append({
                    "source": doc.source, "page": doc.page, "kind": doc.kind,
                    "sections": len(doc.sections), "chunks": len(chunks),
                })
            except Exception as exc:
                self.kb.ingest_errors.append({"file": doc.source, "error": str(exc)})
        kg = self.kb.build(
            extraction.entities, extraction.relationships,
            similarity_threshold=0.85,
        )
        stats = self.kb.stats()
        summary = {
            "ok": bool(kg.get("entities")),
            "semantica": stats,
            "extraction": extraction.stats,
            "ingested": ingested,
            "knowledge_dir": str(self.kb.knowledge_dir),
            "files": {
                name: (self.kb.knowledge_dir / name).exists()
                for name in ("kg.json", "kg.ttl", "kg.graphml",
                             "context_graph.json", "provenance.db", "chunks.jsonl")
            },
            "ingest_errors": self.kb.ingest_errors,
            "export_errors": self.kb.export_errors,
        }
        return summary

    def is_ready(self) -> bool:
        return bool(self.kb.kg.get("entities"))

    def _ensure_ready(self) -> None:
        if not self.is_ready():
            raise RuntimeError("知识图谱为空，请先运行：python main.py build")

    # ------------------------------------------------------------------
    # 通用访问
    # ------------------------------------------------------------------
    def _kg_entities(self) -> List[Dict[str, Any]]:
        return list(self.kb.kg.get("entities", []))

    def _entity_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        canonical = self.lexicon.canonicalize(name)
        for entity in self._kg_entities():
            if entity.get("id") == canonical or entity.get("name") == canonical:
                return entity
        return None

    def _entity_metadata(self, name: str) -> Dict[str, Any]:
        entity = self._entity_by_name(name)
        if entity:
            return entity.get("metadata") or {}
        return {}

    def entity_aliases(self, concept: str) -> List[str]:
        return self.lexicon.aliases_for(concept)

    def _mentions_in_text(self, text: str) -> List[str]:
        return list(dict.fromkeys(m.concept for m in self.lexicon.detect(text or "")))

    def _domain_anchor_terms(self) -> Set[str]:
        """领域锚点：概念/别名 + 讲次标题 + 节标题的 bigram。

        仅用于“问题没有命中任何概念”时的检索门控。这样“排序算法怎么选”
        能回答，而“机器学习是什么”不会因为正文里出现“机器”“学习”而误答。
        """
        if self._anchor_terms is not None:
            return self._anchor_terms
        parts: List[str] = []
        for spec in self.lexicon.concepts:
            parts.append(spec.canonical)
            parts.extend(spec.aliases)
        for doc in self.extraction().documents:
            parts.append(doc.title)
            parts.extend(section.heading for section in doc.sections)
        terms: Set[str] = set()
        for part in parts:
            terms.update(t for t in query_bigrams(part) if len(t) >= 2)
        self._anchor_terms = terms
        return terms

    # ------------------------------------------------------------------
    # 重点排序
    # ------------------------------------------------------------------
    def importance(self) -> Dict[str, Any]:
        self._ensure_ready()
        ext = self.extraction()
        lecture_counts = ext.lecture_mention_counts()
        exam_hits = ext.exam_hits
        centrality_raw = (self.kb.centrality or {}).get("centrality", {})
        entities = self._kg_entities()
        rows: List[Dict[str, Any]] = []
        for entity in entities:
            concept = str(entity.get("name") or entity.get("id"))
            if entity.get("type") == "COURSE":
                # 先修课程仍可出现在图谱中，但不参与“数据结构核心考点”排序
                continue
            meta = entity.get("metadata") or {}
            mentions = int(lecture_counts.get(concept, meta.get("lecture_mentions", 0)) or 0)
            degree = float(centrality_raw.get(concept, centrality_raw.get(str(entity.get("id")), 0.0)) or 0.0)
            hits = int(exam_hits.get(concept, 0) or 0)
            rows.append({
                "concept": concept,
                "mentions": mentions,
                "degree_centrality": round(degree, 4),
                "exam_hits": hits,
                "source": meta.get("source", ""),
                "page": meta.get("page", 1),
                "section": meta.get("section", ""),
                "quote": meta.get("quote", ""),
            })
        max_mentions = max((r["mentions"] for r in rows), default=0)
        max_degree = max((r["degree_centrality"] for r in rows), default=0.0)
        max_hits = max((r["exam_hits"] for r in rows), default=0)
        for row in rows:
            m_norm = row["mentions"] / max_mentions if max_mentions else 0.0
            c_norm = row["degree_centrality"] / max_degree if max_degree else 0.0
            e_norm = row["exam_hits"] / max_hits if max_hits else 0.0
            row["components"] = {
                "mention_norm": round(m_norm, 4),
                "centrality_norm": round(c_norm, 4),
                "exam_norm": round(e_norm, 4),
                "mention_component": round(IMPORTANCE_WEIGHTS["mention"] * m_norm, 4),
                "centrality_component": round(IMPORTANCE_WEIGHTS["centrality"] * c_norm, 4),
                "exam_component": round(IMPORTANCE_WEIGHTS["exam"] * e_norm, 4),
            }
            row["score"] = round(
                IMPORTANCE_WEIGHTS["mention"] * m_norm
                + IMPORTANCE_WEIGHTS["centrality"] * c_norm
                + IMPORTANCE_WEIGHTS["exam"] * e_norm,
                4,
            )
        rows.sort(key=lambda r: (-r["score"], -r["mentions"], r["concept"]))
        for rank, row in enumerate(rows, 1):
            row["rank"] = rank
        return {
            "weights": dict(IMPORTANCE_WEIGHTS),
            "formula": "score = 0.4*提及频率 + 0.3*Semantica度中心性 + 0.3*往年题命中",
            "items": rows,
            "source": "data/raw + Semantica CentralityCalculator + past_exam.md",
            "semantica_centrality": centrality_raw,
        }

    def explain_importance(self, concept: str) -> Dict[str, Any]:
        self._ensure_ready()
        canonical = self.lexicon.canonicalize(concept)
        data = self.importance()
        item = next((x for x in data["items"] if x["concept"] == canonical), None)
        if not item:
            return {
                "found": False, "concept": canonical,
                "answer": f"资料中没有找到「{canonical}」的重点排序记录。",
                "source": "",
            }
        components = item["components"]
        answer = (
            f"「{canonical}」综合重点分 {item['score']:.4f}，排名第 {item['rank']}。"
            f"分项：提及次数 {item['mentions']}（归一化 {components['mention_norm']:.4f}，"
            f"贡献 {components['mention_component']:.4f}）；"
            f"Semantica 度中心性 {item['degree_centrality']:.4f}"
            f"（贡献 {components['centrality_component']:.4f}）；"
            f"往年题命中 {item['exam_hits']} 题（贡献 {components['exam_component']:.4f}）。"
            f"首次出处：《{item['source']}》第 {item['page']} 讲，{item['section']}。"
        )
        neighbors = self.kb.neighbors(canonical, hops=1)
        return {
            "found": True, "concept": canonical, "answer": answer,
            "item": item, "neighbors": neighbors[:10],
            "source": item["source"],
            "quote": item["quote"],
        }

    # ------------------------------------------------------------------
    # 复习提纲
    # ------------------------------------------------------------------
    def review_outline(self) -> Dict[str, Any]:
        self._ensure_ready()
        ext = self.extraction()
        importance = {x["concept"]: x for x in self.importance()["items"]}
        doc_order = {"lecture": 0, "syllabus": 1, "exam": 2}
        lectures: List[Dict[str, Any]] = []
        for doc in sorted(ext.documents, key=lambda d: (doc_order.get(d.kind, 9), d.page, d.source)):
            if doc.kind != "lecture":
                continue
            local_counts = Counter(
                m.concept for m in ext.mentions
                if m.kind == "lecture" and m.source == doc.source
            )
            seen = set()
            concepts = []
            for concept, count in local_counts.most_common():
                if concept in seen:
                    continue
                seen.add(concept)
                imp = importance.get(concept)
                if not imp:
                    continue
                meta = self._entity_metadata(concept)
                quote = meta.get("quote", "")
                if meta.get("source") != doc.source:
                    # 找到本讲内该概念的原文句子，避免把别讲出处写进本讲
                    for m in ext.mentions:
                        if m.concept == concept and m.source == doc.source:
                            quote = m.quote
                            break
                    page = doc.page
                    section = next(
                        (m.section for m in ext.mentions if m.concept == concept and m.source == doc.source),
                        meta.get("section", ""),
                    )
                else:
                    page = meta.get("page", doc.page)
                    section = meta.get("section", "")
                concepts.append({
                    "concept": concept,
                    "mentions_in_lecture": int(count),
                    "global_importance": imp["score"],
                    "global_rank": imp["rank"],
                    "page": page,
                    "section": section,
                    "quote": quote,
                    "source": doc.source,
                })
            concepts.sort(key=lambda x: (-x["global_importance"], -x["mentions_in_lecture"], x["concept"]))
            lectures.append({
                "lecture": doc.page,
                "title": doc.title,
                "source": doc.source,
                "concepts": concepts,
                "focus": [c["concept"] for c in concepts[:3]],
            })
        return {
            "title": "《数据结构》期末复习提纲（按讲次）",
            "lectures": lectures,
            "source": "data/raw 五次讲座讲义；排序结合 Semantica 图中心性与往年题",
            "generated_from": "rule-based outline + Semantica degree centrality",
        }

    # ------------------------------------------------------------------
    # 出题
    # ------------------------------------------------------------------
    def _shorten(self, text: str, limit: int = 100) -> str:
        text = re.sub(r"\s+", " ", (text or "").strip())
        return text if len(text) <= limit else text[:limit - 1] + "…"

    def _fill_question(self, concept: str, qid: str) -> Optional[Dict[str, Any]]:
        meta = self._entity_metadata(concept)
        quote = meta.get("quote", "")
        source = meta.get("source", "")
        if not quote or not source:
            return None
        mentions = self.lexicon.detect(quote)
        mine = next((m for m in mentions if m.concept == concept), None)
        if not mine:
            return None
        blanked = quote[:mine.start] + "____" + quote[mine.end:]
        aliases = self.entity_aliases(concept)
        return {
            "id": qid, "type": "fill", "concept": concept,
            "question": f"填空题：{blanked}",
            "answer": concept,
            "accepted_answers": aliases,
            "explanation": f"资料原句：{quote}。因此空白处应填「{concept}」。",
            "source": source, "page": meta.get("page", 1),
            "section": meta.get("section", ""), "quote": quote,
            "keywords": [concept],
        }

    def _choice_question(self, concept: str, qid: str, seed: int) -> Optional[Dict[str, Any]]:
        meta = self._entity_metadata(concept)
        quote = meta.get("quote", "")
        source = meta.get("source", "")
        if not quote or not source:
            return None
        # 使用 Semantica 邻居优先作为干扰项来源；不足时补充其他概念
        neighbors = self.kb.neighbors(concept, hops=1)
        neighbor_names = [str(n.get("content") or n.get("id")) for n in neighbors]
        others: List[str] = []
        for name in neighbor_names + [e.get("name") or e.get("id") for e in self._kg_entities()]:
            name = str(name)
            if name and name != concept and name not in others:
                others.append(name)
        distractors: List[str] = []
        for name in others:
            other_meta = self._entity_metadata(name)
            other_quote = other_meta.get("quote", "")
            if other_quote and name not in concept:
                distractors.append(self._shorten(other_quote, 92))
            if len(distractors) >= 3:
                break
        while len(distractors) < 3:
            distractors.append("资料中没有给出这一知识点。")
        options = [self._shorten(quote, 105)] + distractors[:3]
        rng = random.Random(seed * 10007 + sum(ord(c) for c in concept))
        rng.shuffle(options)
        letters = ["A", "B", "C", "D"]
        correct_index = options.index(self._shorten(quote, 105))
        correct_letter = letters[correct_index]
        rendered = [f"{letters[i]}. {opt}" for i, opt in enumerate(options)]
        return {
            "id": qid, "type": "choice", "concept": concept,
            "question": f"选择题：关于「{concept}」，下列哪一项是本课程资料中的描述？",
            "options": rendered,
            "answer": correct_letter,
            "answer_text": self._shorten(quote, 105),
            "explanation": f"正确项为 {correct_letter}，来自《{source}》第{meta.get('page', 1)}讲"
                           f"（{meta.get('section', '')}）。原文：{quote}",
            "source": source, "page": meta.get("page", 1),
            "section": meta.get("section", ""), "quote": quote,
            "keywords": [concept],
        }

    def _relation_for_question(self, concept: str) -> Optional[Dict[str, Any]]:
        priority = {"PREREQUISITE_OF": 0, "IS_A": 1, "CONTAINS": 2}
        relations = [
            r for r in self.kb.relationships(concept)
            if r.get("type") in priority and (r.get("metadata") or {}).get("source")
        ]
        if not relations:
            return None
        relations.sort(key=lambda r: (priority.get(r.get("type"), 9), 0 if r.get("source") == concept else 1))
        return relations[0]

    def _relation_short_question(self, concept: str, qid: str) -> Optional[Dict[str, Any]]:
        relation = self._relation_for_question(concept)
        if not relation:
            return None
        rel_type = relation.get("type")
        src = str(relation.get("source"))
        tgt = str(relation.get("target"))
        related = tgt if src == concept else src
        meta = relation.get("metadata") or {}
        source = meta.get("source", "")
        quote = meta.get("quote", "")
        if not source or not quote:
            return None
        if rel_type == "IS_A":
            if src == concept:
                statement = f"「{concept}」是一种/属于「{related}」"
            else:
                statement = f"「{related}」是一种/属于「{concept}」"
        elif rel_type == "PREREQUISITE_OF":
            if tgt == concept:
                statement = f"「{related}」是学习「{concept}」之前的先修知识点"
            else:
                statement = f"「{concept}」是学习「{related}」之前的先修知识点"
        elif rel_type == "CONTAINS":
            if src == concept:
                statement = f"「{concept}」包含「{related}」"
            else:
                statement = f"「{related}」包含「{concept}」"
        else:
            statement = f"「{src}」与「{tgt}」存在「{rel_type}」关系"
        return {
            "id": qid, "type": "short", "concept": concept,
            "related_concept": related, "relation_type": rel_type,
            "question": f"简答题：根据知识图谱，「{concept}」与「{related}」之间是什么关系？请给出资料依据。",
            "answer": f"{statement}。资料依据：{quote}",
            "accepted_answers": [concept, related, rel_type],
            "keywords": [concept, related, rel_type, RELATION_LABELS.get(rel_type, "")],
            "explanation": f"该题依据 Semantica 图谱中的 {rel_type} 边（{src} → {tgt}），"
                           f"证据来自《{source}》第{meta.get('page', 1)}讲（{meta.get('section', '')}）。",
            "source": source, "page": meta.get("page", 1),
            "section": meta.get("section", ""), "quote": quote,
        }

    def _definition_short_question(self, concept: str, qid: str) -> Optional[Dict[str, Any]]:
        meta = self._entity_metadata(concept)
        quote = meta.get("quote", "")
        source = meta.get("source", "")
        if not quote or not source:
            return None
        return {
            "id": qid, "type": "short", "concept": concept,
            "question": f"简答题：请说明「{concept}」的定义或核心特点，并给出资料中的原文依据。",
            "answer": quote,
            "accepted_answers": self.entity_aliases(concept),
            "keywords": [concept],
            "explanation": f"参考答案取自《{source}》第{meta.get('page', 1)}讲"
                           f"（{meta.get('section', '')}），原文：{quote}",
            "source": source, "page": meta.get("page", 1),
            "section": meta.get("section", ""), "quote": quote,
        }

    def generate_quiz(self, n: int = 10, seed: int = 42,
                      types: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        self._ensure_ready()
        n = max(1, min(int(n), 30))
        types = [t for t in (types or QUIZ_TYPES) if t in QUIZ_TYPES] or list(QUIZ_TYPES)
        imp = self.importance()["items"]
        concepts = [x["concept"] for x in imp if self._entity_metadata(x["concept"]).get("quote")]
        if not concepts:
            return {"questions": [], "source": "", "error": "没有可用于出题的知识点"}
        questions: List[Dict[str, Any]] = []
        idx = 0
        attempts = 0
        while len(questions) < n and attempts < n * 4:
            concept = concepts[(seed + idx * 7) % len(concepts)]
            qtype = types[idx % len(types)]
            qid = f"Q{seed:03d}-{len(questions) + 1:02d}"
            question = None
            if qtype == "fill":
                question = self._fill_question(concept, qid)
            elif qtype == "choice":
                question = self._choice_question(concept, qid, seed + len(questions))
            elif qtype == "short":
                if len(questions) % 2 == 1:
                    question = self._relation_short_question(concept, qid)
                if question is None:
                    question = self._definition_short_question(concept, qid)
            if question:
                questions.append(question)
            idx += 1
            attempts += 1
        return {
            "title": "《数据结构》期末自测题",
            "generated_from": "Semantica 知识图谱 + 中文规则抽取",
            "types": types,
            "questions": questions,
            "source": "data/raw（合成讲义）",
        }

    # ------------------------------------------------------------------
    # 判分与作答
    # ------------------------------------------------------------------
    def grade_answer(self, question: Dict[str, Any], user_answer: str) -> Dict[str, Any]:
        qtype = str(question.get("type", ""))
        answer = str(question.get("answer", "") or "")
        user = str(user_answer or "")
        accepted = [str(x) for x in (question.get("accepted_answers") or [])]
        concept = str(question.get("concept", ""))
        aliases = self.entity_aliases(concept) if concept else []
        accepted = list(dict.fromkeys([answer, *accepted, *aliases]))
        score = 0.0
        feedback = ""
        if qtype == "choice":
            expected_letter = re.match(r"\s*([A-Da-d])", answer)
            user_letter = re.match(r"\s*([A-Da-d])", user)
            correct_letter = expected_letter.group(1).upper() if expected_letter else answer.strip().upper()
            user_letter_value = user_letter.group(1).upper() if user_letter else ""
            text_ok = normalize_text(question.get("answer_text", "")) in normalize_text(user) and bool(user.strip())
            score = 1.0 if (user_letter_value == correct_letter and correct_letter) or text_ok else 0.0
            feedback = "选择正确。" if score else f"选择错误，正确选项为 {correct_letter}。"
        elif qtype == "fill":
            norm_user = normalize_text(user)
            norm_accepted = {normalize_text(a) for a in accepted if a}
            score = 1.0 if norm_user and norm_user in norm_accepted else 0.0
            feedback = "填空正确。" if score else f"填空错误，参考答案：{concept or answer}。"
        else:
            norm_user = normalize_text(user)
            if not norm_user:
                score, feedback = 0.0, "未作答。"
            else:
                hit_concepts = [c for c in [concept, *aliases, *accepted]
                                if c and normalize_text(c) in norm_user]
                concept_hit = bool(hit_concepts)
                ref = normalize_text(question.get("answer", ""))
                ref_bigrams = {ref[i:i + 2] for i in range(max(0, len(ref) - 1))}
                user_bigrams = {norm_user[i:i + 2] for i in range(max(0, len(norm_user) - 1))}
                overlap = len(ref_bigrams & user_bigrams)
                coverage = min(1.0, overlap / max(1, min(10, len(ref_bigrams)))) if ref_bigrams else 0.0
                score = (0.6 if concept_hit else 0.0) + 0.4 * coverage
                score = round(min(1.0, score), 2)
                feedback = (
                    f"简答得分 {score:.2f}。" +
                    ("命中核心概念；" if concept_hit else "未命中核心概念；") +
                    f"与参考答案的二元词重合度 {coverage:.2f}。"
                )
        return {
            "score": round(float(score), 2),
            "correct": bool(score >= 0.6),
            "expected_answer": answer,
            "user_answer": user,
            "feedback": feedback,
            "accepted_answers": accepted,
        }

    def submit_answer(self, question: Dict[str, Any], user_answer: str) -> Dict[str, Any]:
        grade = self.grade_answer(question, user_answer)
        attempt_id = self.store.record_attempt(question, user_answer, grade)
        wrongbook = self.wrongbook()
        concept = str(question.get("concept", ""))
        wrong_entry = next((x for x in wrongbook if x["concept"] == concept), None)
        return {
            "attempt_id": attempt_id,
            "question_id": question.get("id", ""),
            "concept": concept,
            "grade": grade,
            "wrongbook_entry": wrong_entry,
            "source": question.get("source", ""),
        }

    def wrongbook(self) -> List[Dict[str, Any]]:
        rows = self.store.wrongbook()
        for row in rows:
            meta = self._entity_metadata(row["concept"])
            row["source"] = row.get("last_source") or meta.get("source", "")
            row["quote"] = meta.get("quote", "")
        return rows

    # ------------------------------------------------------------------
    # 知识点定位 / 问答
    # ------------------------------------------------------------------
    def _refusal(self, reason: str = "") -> Dict[str, Any]:
        return {
            "found": False, "refused": True, "answer": NO_RESULT_TEXT,
            "sources": [], "provenance": {}, "concepts": [], "mode": "refusal",
            "reason": reason, "source": "",
        }

    def _locate_one(self, concept: str) -> Optional[Dict[str, Any]]:
        node = self.kb.find_node(concept)
        if not node:
            return None
        meta = self._entity_metadata(concept)
        source = source_basename(meta.get("source", ""))
        quote = meta.get("quote", "")
        if not source or not quote:
            return None
        provenance = self.kb.provenance_summary(concept)
        if not provenance.get("lineage_chain_length"):
            return None
        source_row = {
            "concept": concept, "source": source,
            "page": int(meta.get("page", 1) or 1),
            "section": meta.get("section", ""), "quote": quote,
            "lineage_count": provenance.get("lineage_chain_length", 0),
        }
        answer = (
            f"「{concept}」出现在《{source}》第 {source_row['page']} 讲"
            f"（{source_row['section']}）。原文：{quote}"
        )
        return {"source_row": source_row, "provenance": provenance, "answer": answer}

    def locate_concept(self, query: str) -> Dict[str, Any]:
        self._ensure_ready()
        concepts = self._mentions_in_text(query)
        if not concepts:
            return self._refusal("query 中没有匹配到概念别名")
        located = []
        for concept in concepts[:4]:
            one = self._locate_one(concept)
            if one:
                located.append(one)
        if not located:
            return self._refusal("知识图谱中未找到带溯源的实体")
        sources = [x["source_row"] for x in located]
        provenance = {x["source_row"]["concept"]: x["provenance"] for x in located}
        answer = "\n".join(x["answer"] for x in located)
        return {
            "found": True, "refused": False, "answer": answer,
            "sources": sources, "provenance": provenance,
            "concepts": [x["source_row"]["concept"] for x in located],
            "mode": "graph_locate",
            "source": sources[0]["source"] if sources else "",
            "lineage_count": sum(int(x.get("lineage_count", 0)) for x in sources),
        }

    def _prerequisite_answer(self, concept: str) -> Optional[Dict[str, Any]]:
        relations = [
            r for r in self.kb.relationships(concept, rel_type="PREREQUISITE_OF")
            if r.get("target") == concept
        ]
        if not relations:
            return None
        rel = relations[0]
        prereq = str(rel.get("source"))
        meta = rel.get("metadata") or {}
        source = source_basename(meta.get("source", ""))
        quote = meta.get("quote", "")
        if not prereq or not source or not quote:
            return None
        answer = (
            f"学习「{concept}」之前需要掌握「{prereq}」。依据：《{source}》"
            f"第 {meta.get('page', 1)} 讲（{meta.get('section', '')}），原文：{quote}"
        )
        sources = [{
            "concept": concept, "related_concept": prereq, "source": source,
            "page": int(meta.get("page", 1) or 1),
            "section": meta.get("section", ""), "quote": quote,
        }]
        return {
            "found": True, "refused": False, "answer": answer,
            "sources": sources, "provenance": {
                concept: self.kb.provenance_summary(concept),
                prereq: self.kb.provenance_summary(prereq),
            },
            "concepts": [concept, prereq], "mode": "graph_prerequisite",
            "source": source,
        }

    def _relation_answer(self, a: str, b: str) -> Optional[Dict[str, Any]]:
        candidates = []
        for source, target in ((a, b), (b, a)):
            rel = self.kb.relation_between(source, target)
            if rel:
                candidates.append(rel)
        candidates = [
            r for r in candidates
            if r.get("type") in ("IS_A", "CONTAINS", "PREREQUISITE_OF")
        ]
        if not candidates:
            return None
        rel = candidates[0]
        rel_type = rel.get("type")
        meta = rel.get("metadata") or {}
        source = source_basename(meta.get("source", ""))
        quote = meta.get("quote", "")
        if not source or not quote:
            return None
        if rel_type == "IS_A":
            semantic = f"「{rel['source']}」是一种/属于「{rel['target']}」"
        elif rel_type == "CONTAINS":
            semantic = f"「{rel['source']}」包含「{rel['target']}」"
        elif rel_type == "PREREQUISITE_OF":
            semantic = f"「{rel['source']}」是学习「{rel['target']}」的先修"
        else:
            semantic = f"「{rel['source']}」与「{rel['target']}」存在 {rel_type} 关系"
        answer = f"{semantic}。依据：《{source}》第 {meta.get('page', 1)} 讲，原文：{quote}"
        sources = [{
            "concept": rel["source"], "related_concept": rel["target"],
            "source": source, "page": int(meta.get("page", 1) or 1),
            "section": meta.get("section", ""), "quote": quote,
        }]
        return {
            "found": True, "refused": False, "answer": answer,
            "sources": sources,
            "provenance": {str(rel["source"]): self.kb.provenance_summary(str(rel["source"])),
                           str(rel["target"]): self.kb.provenance_summary(str(rel["target"]))},
            "concepts": [str(rel["source"]), str(rel["target"])],
            "mode": "graph_relation", "source": source,
        }

    def answer_question(self, question: str) -> Dict[str, Any]:
        self._ensure_ready()
        raw = (question or "").strip()
        if len(raw) < 2 or not re.search(r"[A-Za-z0-9㐀-鿿]", raw):
            return self._refusal("输入为空或缺少可检索内容")
        concepts = self._mentions_in_text(raw)
        if concepts:
            unique = list(dict.fromkeys(concepts))
            # 先修问题：图中 PREQUISITE_OF 边的方向是 先修 -> 后继
            if any(k in raw for k in ("先修", "之前", "依赖", "前置")) and "基础" not in raw:
                target = unique[0]
                prereq = self._prerequisite_answer(target)
                if prereq:
                    return prereq
            if len(unique) >= 2 and "关系" in raw:
                relation = self._relation_answer(unique[0], unique[1])
                if relation:
                    return relation
            if len(unique) >= 2:
                return self.locate_concept(raw)
            return self.locate_concept(raw)
        # 没有命中实体：退化为 BM25（含图扩展）检索，若相关性过低则拒答
        results = self.kb.search(raw, top_k=3, expand=True)
        if results:
            top = results[0]
            content_terms = list(dict.fromkeys(
                t for t in query_bigrams(raw)
                if t not in QUERY_STOP_BIGRAMS and t not in {"的", "了", "是", "在"}
            ))
            top_text = str(top.get("text", "")).lower()
            hit_terms = [t for t in content_terms if t and t in top_text]
            anchor_hits = [t for t in hit_terms if t in self._domain_anchor_terms()]
            # 至少两个实质 bigram 命中，且其中至少一个是本课程领域锚点，
            # 才允许走“原文片段”回答。否则“量子纠错码”“机器学习”等域外
            # 问题会被“在哪里”“机器”之类词误召回。宁可保守拒答。
            if len(hit_terms) >= 2 and anchor_hits and top.get("score", 0.0) > 0:
                answer = (
                    f"资料中与问题最相关的内容来自《{top['source']}》第 {top['page']} 讲"
                    f"（{top.get('section', '')}）：{self._shorten(top['text'], 220)}"
                )
                return {
                    "found": True, "refused": False, "answer": answer,
                    "sources": [{
                        "concept": "", "source": source_basename(top["source"]),
                        "page": int(top.get("page", 1) or 1),
                        "section": top.get("section", ""),
                        "quote": self._shorten(top["text"], 220),
                    }],
                    "provenance": {}, "concepts": [], "mode": "chunk_search",
                    "source": source_basename(top["source"]),
                    "matched_query_terms": hit_terms,
                    "domain_anchor_terms": anchor_hits,
                }
        return self._refusal("检索分数低于阈值或没有匹配内容")

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        return self.kb.search(query, top_k=top_k, expand=True)

    # ------------------------------------------------------------------
    # 批量
    # ------------------------------------------------------------------
    def batch_answer(self, questions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        self._ensure_ready()
        results = []
        ok = 0
        failed = 0
        for i, item in enumerate(questions):
            q = item.get("question") if isinstance(item, dict) else str(item)
            try:
                answer = self.answer_question(str(q or ""))
                results.append({
                    "index": i, "question": q, "ok": True,
                    "answer": answer.get("answer", ""),
                    "sources": answer.get("sources", []),
                    "mode": answer.get("mode", ""),
                })
                ok += 1
            except Exception as exc:
                results.append({
                    "index": i, "question": q, "ok": False, "error": str(exc),
                })
                failed += 1
        return {
            "total": len(questions), "ok": ok, "failed": failed,
            "results": results,
            "source": "data/raw + Semantica 图检索",
        }
