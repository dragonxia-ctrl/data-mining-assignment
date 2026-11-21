# -*- coding: utf-8 -*-
"""公式检索：领域别名/目标加权 + Semantica VectorStore 语义分 + ContextGraph 图分。

检索分数是“可解释”的：每一项都能说清楚为什么加分。领域别名、目标符号、
已给参数覆盖率是确定性规则；VectorStore 与 ContextGraph 提供语义/图结构分。
最终分数只用于“选公式”和“判断是否知识库外”，不用于生成数值。
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from tools.common_utils import dedupe


def _has_alias(text: str, alias: str, require_boundary: bool = False) -> bool:
    """判断文本是否命中别名。

    纯英文/数字/符号别名（如 EV、ND8、f-number）需要词边界，避免 EV 命中 EVENT；
    中文别名按子串匹配即可。
    """
    if not alias:
        return False
    if re.fullmatch(r"[A-Za-z0-9_./-]+", alias) and (require_boundary or len(alias) <= 5):
        return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])", text, re.I))
    return alias.lower() in text.lower()


class FormulaRetriever:
    """对 32 张公式卡做检索，并返回可解释的确定性与语义分项。"""

    def __init__(self, cards: Sequence[Dict[str, Any]], kb: Any = None):
        self.cards = list(cards)
        self.kb = kb  # SemanticaKB；为 None 时退化为纯规则检索（测试环境也可用）

    def _semantic_scores(self, query: str) -> Dict[str, Dict[str, Any]]:
        """调用 Semantica VectorStore/ContextGraph 拿公式的语义分与图分。

        任何异常都吞掉并返回空字典：语义检索只是加分项，不能阻断主流程。
        """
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
        """给每张公式卡打分并返回前 top_k 名。

        评分项（按重要性）：
        - 公式 id/名称/别名命中：+3.2 起，别名越长加分越多；
        - 关键词命中：+1.1/个；
        - 变量符号/别名命中：+0.45/个；
        - 目标符号：作为输出 +3.2，作为输入 +1.4；
        - 已给参数覆盖率：最多 +0.9；
        - Semantica VectorStore 语义分：×1.35；
        - ContextGraph 图分：×0.55。
        """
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

            # 1) 公式名/别名（领域别名是确定性逻辑，不交给通用检索）。
            for alias in [fid, card["name"], card.get("display", "")] + list(card.get("aliases", [])):
                a = str(alias).strip()
                if not a:
                    continue
                if _has_alias(q, a):
                    add = 3.2 + min(len(a), 16) * 0.10
                    # 名称完全命中或 id 命中再给一点奖励。
                    if a.lower() in card["name"].lower() or a == fid:
                        add += 0.4
                    score += add
                    hits.append(a)

            # 2) 关键词
            for kw in card.get("keywords", []):
                if _has_alias(q, str(kw)):
                    score += 1.1
                    hits.append(str(kw))

            # 3) 变量别名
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

            # 4) 目标符号：输出该符号的公式最相关；把该符号当输入的次之。
            if target_symbol:
                if card["output_symbol"] == target_symbol:
                    score += 3.2
                    hits.append(f"target:{target_symbol}")
                elif any(v["symbol"] == target_symbol for v in card.get("variables", [])):
                    score += 1.4
                    hits.append(f"input:{target_symbol}")

            # 5) 已给参数覆盖率：用户给得越全，越可能是目标公式。
            input_symbols = {v["symbol"] for v in card.get("variables", [])
                             if v.get("role") in {"input", "dependency"}}
            if input_symbols:
                score += 0.9 * (len(input_symbols & assigned) / len(input_symbols))

            # 6) Semantica VectorStore 语义分 + ContextGraph 图分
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

        # 同分时页码靠前的优先，保证结果稳定可复现。
        results.sort(key=lambda x: (x["score"], x["page"]), reverse=True)
        return results[:top_k]

    def is_ambiguous(self, results: Sequence[Dict[str, Any]], margin: float = 0.12) -> bool:
        """判断前两名是否“目标不同但分数接近”，需要让用户澄清。"""
        if len(results) < 2:
            return False
        a, b = results[0], results[1]
        if a["output_symbol"] == b["output_symbol"]:
            return False
        if a["score"] <= 0:
            return False
        return (a["score"] - b["score"]) / max(a["score"], 1e-9) < margin

    def candidates_for_target(self, target_symbol: str) -> List[Dict[str, Any]]:
        """不依赖文本检索，直接列出“输出/使用某符号”的公式，作为兜底候选。"""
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
