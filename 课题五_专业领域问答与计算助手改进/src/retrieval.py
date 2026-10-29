# -*- coding: utf-8 -*-
"""公式检索：别名/变量/关键词 + BM25 + 字符 TF-IDF + ContextGraph 图邻居。"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .units import normalize_unit


def _tokenize(text: str) -> List[str]:
    text = (text or "").lower()
    tokens = re.findall(r"[a-z0-9_./-]+", text)
    for run in re.findall(r"[一-鿿]+", text):
        tokens.extend(run[i:i + 2] for i in range(max(0, len(run) - 1)))
        if len(run) == 1:
            tokens.append(run)
    return tokens


class _BM25:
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


class _Tfidf:
    def __init__(self, docs: List[str]):
        self.doc_tokens = [_tf_tokens(d) for d in docs]
        df = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (f + 1)) + 1 for t, f in df.items()}
        self.vectors = [self._vec(toks) for toks in self.doc_tokens]
        self.norms = [math.sqrt(sum(v * v for v in vec.values())) or 1.0 for vec in self.vectors]

    def _vec(self, toks: List[str]) -> Dict[str, float]:
        counts = Counter(toks)
        return {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in counts.items()}

    def scores(self, query: str) -> List[float]:
        qvec = self._vec(_tf_tokens(query))
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        out = []
        for vec, norm in zip(self.vectors, self.norms):
            dot = sum(v * vec.get(t, 0.0) for t, v in qvec.items())
            out.append(dot / (qnorm * norm))
        return out


def _tf_tokens(text: str) -> List[str]:
    text = (text or "").lower()
    toks = re.findall(r"[a-z0-9_./-]+", text)
    for run in re.findall(r"[一-鿿]+", text):
        for n in (2, 3):
            toks.extend(run[i:i + n] for i in range(max(0, len(run) - n + 1)))
    return toks


def _has_alias(text: str, alias: str, require_boundary: bool = False) -> bool:
    if not alias:
        return False
    if re.fullmatch(r"[A-Za-z0-9_./-]+", alias) and (require_boundary or len(alias) <= 5):
        return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])", text, re.I))
    return alias.lower() in text.lower()


class FormulaRetriever:
    """对 32 张公式卡做混合检索，并返回可解释的分项分数。"""

    def __init__(self, cards: Sequence[Dict[str, Any]], kb: Any = None):
        self.cards = list(cards)
        self.by_id = {c["id"]: c for c in self.cards}
        self.kb = kb
        self.texts = [self._card_text(c) for c in self.cards]
        self.bm25 = _BM25([_tokenize(t) for t in self.texts])
        self.tfidf = _Tfidf(self.texts)
        self.alias_index = self._build_alias_index()

    @staticmethod
    def _card_text(card: Dict[str, Any]) -> str:
        parts = [
            card.get("id", ""), card.get("name", ""), card.get("display", ""),
            card.get("category", ""), " ".join(card.get("aliases", [])),
            " ".join(card.get("keywords", [])), " ".join(card.get("tags", [])),
            card.get("source", {}).get("section", ""),
        ]
        for var in card.get("variables", []):
            parts.extend([var.get("symbol", ""), var.get("name", ""), " ".join(var.get("aliases", []))])
        for cond in card.get("conditions", []):
            parts.append(cond.get("text", ""))
        return " ".join(str(p) for p in parts if p)

    def _build_alias_index(self) -> List[Tuple[str, str]]:
        rows: List[Tuple[str, str]] = []
        for card in self.cards:
            for alias in [card["id"], card["name"], card.get("display", "")] + list(card.get("aliases", [])):
                a = str(alias).strip()
                if len(a) >= 2:
                    rows.append((a, card["id"]))
        rows.sort(key=lambda x: len(x[0]), reverse=True)
        return rows

    def score(self, query: str, target_symbol: str = "",
              assignments: Optional[Dict[str, float]] = None,
              top_k: int = 6) -> List[Dict[str, Any]]:
        q = (query or "").strip()
        if not q:
            return []
        assigned = set((assignments or {}).keys())
        bm25 = self.bm25.scores(_tokenize(q))
        tfidf = self.tfidf.scores(q)
        max_bm25 = max(bm25) or 1.0
        max_tfidf = max(tfidf) or 1.0
        graph_scores: Dict[str, float] = {}
        if self.kb is not None:
            try:
                for item in self.kb.formula_search(q, top_k=12):
                    graph_scores[item["formula_id"]] = float(item.get("score") or 0.0)
            except Exception:
                graph_scores = {}
        max_graph = max(graph_scores.values(), default=0.0) or 1.0

        results = []
        for i, card in enumerate(self.cards):
            fid = card["id"]
            score = 0.0
            hits: List[str] = []
            # 公式名/别名
            for alias in [fid, card["name"], card.get("display", "")] + list(card.get("aliases", [])):
                a = str(alias).strip()
                if not a:
                    continue
                if _has_alias(q, a):
                    add = 3.2 + min(len(a), 16) * 0.10
                    if a.lower() in card["name"].lower() or a == fid:
                        add += 0.4
                    score += add
                    hits.append(a)
            # 关键词
            for kw in card.get("keywords", []):
                if _has_alias(q, str(kw)):
                    score += 1.1
                    hits.append(str(kw))
            # 变量别名
            var_hits = 0
            for var in card.get("variables", []):
                matched = False
                if _has_alias(q, var["symbol"], require_boundary=True):
                    matched = True
                for alias in var.get("aliases", []):
                    if len(str(alias)) >= 2 and _has_alias(q, str(alias)):
                        matched = True
                        break
                if matched:
                    var_hits += 1
                    hits.append(var["symbol"])
            if var_hits:
                score += 0.45 * var_hits
            # 目标符号
            if target_symbol:
                if card["output_symbol"] == target_symbol:
                    score += 3.2
                    hits.append(f"target:{target_symbol}")
                elif any(v["symbol"] == target_symbol for v in card.get("variables", [])):
                    score += 1.4
                    hits.append(f"input:{target_symbol}")
            # 已给参数覆盖率
            input_symbols = {v["symbol"] for v in card.get("variables", [])
                             if v.get("role") in {"input", "dependency"}}
            if input_symbols:
                coverage = len(input_symbols & assigned) / len(input_symbols)
                score += 0.9 * coverage
            # BM25 / TF-IDF / 图
            score += 1.35 * (bm25[i] / max_bm25)
            score += 0.85 * (tfidf[i] / max_tfidf)
            score += 0.55 * (graph_scores.get(fid, 0.0) / max_graph)
            if score <= 0:
                continue
            results.append({
                "formula_id": fid, "name": card["name"], "display": card["display"],
                "output_symbol": card["output_symbol"], "category": card.get("category", ""),
                "score": round(score, 4), "bm25": round(bm25[i], 4),
                "tfidf": round(tfidf[i], 4),
                "graph_score": round(graph_scores.get(fid, 0.0), 4),
                "hits": _dedupe(hits), "page": card["source"]["page"],
                "section": card["source"].get("section", ""),
            })
        results.sort(key=lambda x: (x["score"], x["page"]), reverse=True)
        return results[:top_k]

    def best(self, query: str, target_symbol: str = "",
             assignments: Optional[Dict[str, float]] = None) -> Optional[Dict[str, Any]]:
        rows = self.score(query, target_symbol, assignments, top_k=1)
        return rows[0] if rows else None

    def is_ambiguous(self, results: Sequence[Dict[str, Any]], margin: float = 0.12) -> bool:
        if len(results) < 2:
            return False
        a, b = results[0], results[1]
        if a["output_symbol"] == b["output_symbol"]:
            return False
        if a["score"] <= 0:
            return False
        return (a["score"] - b["score"]) / max(a["score"], 1e-9) < margin

    def candidates_for_target(self, target_symbol: str) -> List[Dict[str, Any]]:
        out = []
        for card in self.cards:
            if card["output_symbol"] == target_symbol:
                out.append({
                    "formula_id": card["id"], "name": card["name"], "display": card["display"],
                    "output_symbol": card["output_symbol"], "category": card.get("category", ""),
                    "score": 5.0, "hits": [f"target:{target_symbol}"],
                    "page": card["source"]["page"], "section": card["source"].get("section", ""),
                })
            elif any(v["symbol"] == target_symbol for v in card.get("variables", [])):
                out.append({
                    "formula_id": card["id"], "name": card["name"], "display": card["display"],
                    "output_symbol": card["output_symbol"], "category": card.get("category", ""),
                    "score": 2.0, "hits": [f"input:{target_symbol}"],
                    "page": card["source"]["page"], "section": card["source"].get("section", ""),
                })
        out.sort(key=lambda x: x["score"], reverse=True)
        return out


def _dedupe(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    for item in items:
        if item not in out:
            out.append(item)
    return out
