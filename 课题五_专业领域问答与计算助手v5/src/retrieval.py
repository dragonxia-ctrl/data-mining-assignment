# -*- coding: utf-8 -*-
"""公式检索：领域别名/目标加权 + Semantica VectorStore 语义分 + ContextGraph 图分。"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from tools.common_utils import dedupe


def _has_alias(text: str, alias: str, require_boundary: bool = False) -> bool:
    if not alias:
        return False
    if re.fullmatch(r"[A-Za-z0-9_./-]+", alias) and (require_boundary or len(alias) <= 5):
        return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])", text, re.I))
    return alias.lower() in text.lower()


class FormulaRetriever:
    """对 32 张公式卡做检索，并返回可解释的确定性与语义分项。"""

    def __init__(self, cards: Sequence[Dict[str, Any]], kb: Any = None):
        self.cards = list(cards)
        self.kb = kb

    def _semantic_scores(self, query: str) -> Dict[str, Dict[str, Any]]:
        if self.kb is None:
            return {}
        try:
            rows = self.kb.formula_search(query, top_k=12)
        except Exception:
            return {}
        return {str(row["formula_id"]): row for row in rows if row.get("formula_id")}

    def score(self, query: str, target_symbol: str = "",
              assignments: Optional[Dict[str, float]] = None,
              top_k: int = 6) -> List[Dict[str, Any]]:
        q = (query or "").strip()
        if not q:
            return []
        assigned = set((assignments or {}).keys())
        semantic = self._semantic_scores(q)

        results = []
        for card in self.cards:
            fid = card["id"]
            score = 0.0
            hits: List[str] = []
            # 公式名/别名（领域别名是确定性逻辑，不交给通用检索）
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
                score += 0.9 * (len(input_symbols & assigned) / len(input_symbols))

            # Semantica VectorStore 语义分 + ContextGraph 图分
            sem = semantic.get(fid) or {}
            vector_score = float(sem.get("vector_score") or 0.0)
            graph_score = float(sem.get("graph_score") or 0.0)
            score += 1.35 * vector_score + 0.55 * graph_score
            if sem.get("hits"):
                hits.extend(str(item) for item in sem["hits"])
            if score <= 0:
                continue
            results.append({
                "formula_id": fid, "name": card["name"], "display": card["display"],
                "output_symbol": card["output_symbol"], "category": card.get("category", ""),
                "score": round(score, 4),
                "vector_score": round(vector_score, 4),
                "graph_score": round(graph_score, 4),
                "hits": dedupe(hits), "page": card["source"]["page"],
                "section": card["source"].get("section", ""),
            })
        results.sort(key=lambda x: (x["score"], x["page"]), reverse=True)
        return results[:top_k]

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
