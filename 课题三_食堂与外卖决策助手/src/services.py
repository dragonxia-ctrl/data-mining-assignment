# -*- coding: utf-8 -*-
"""食堂/外卖决策业务层。

核心原则
--------
1. 安全是硬约束：过敏原、未知过敏原、忌口、预算、辣度、可售与黑名单在
   打分前过滤；系统绝不自动放宽过敏原或忌口。
2. 推荐必须经过 Semantica 图：``SemanticaKB.get_dish_safety`` 必须从 Dish
   节点沿 CONTAINS/HAS_ALLERGEN 查到配料与过敏原，图校验失败直接排除。
3. 分数可解释：六个软打分分项、贝叶斯评分、MMR 多样性、逐条真实理由。
4. 反馈只收紧不放松：最近 5 次窗口中 ≥2 次 ≤2 星则拉黑窗口；偏好中的
   过敏原/忌口集合只增不减。
"""
from __future__ import annotations

import copy
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import (
    DEFAULT_SCORING_WEIGHTS,
    INGREDIENT_NODE_PREFIX,
    RATING_PRIOR_COUNT,
    RATING_PRIOR_MEAN,
    RATINGS_PATH,
    clamp,
    dish_node_id,
    load_json,
    venue_node_id,
)
from .extract import MenuExtractor, build_knowledge_base
from .store import AppStore
from .semantica_kb import SemanticaKB

LOW_RATING_STARS = 2
BLACKLIST_WINDOW = 5


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------
# 查询解析
# ----------------------------------------------------------------------
BUDGET_RE_1 = re.compile(r"预算\s*(?:是|为|在|大概|约|控制在)?\s*(\d+(?:\.\d+)?)")
BUDGET_RE_2 = re.compile(r"(\d+(?:\.\d+)?)\s*(?:元|块(?:钱)?)")
BUDGET_RE_3 = re.compile(r"(\d+(?:\.\d+)?)\s*(?:以内|以下|之内)")
SPICY_PATTERNS = (
    (re.compile(r"完全不能吃辣|一点辣都(?:不能|不要)|不辣|不吃辣|不能吃辣|不要辣"), 0),
    (re.compile(r"微辣|辣度\s*1|只能吃一点辣"), 1),
    (re.compile(r"中辣|辣度\s*2"), 2),
    (re.compile(r"重辣|特辣|超辣|很辣|辣度\s*3"), 3),
)
ALLERGEN_KEYWORDS = ("花生", "坚果", "大豆", "牛奶", "鸡蛋", "海鲜", "麸质", "芝麻", "芒果", "虾", "蟹")
AVOID_RE = re.compile(r"(?:不吃|不要|忌口|避开|去掉|不加)([^，。；,;\s]+)")
AVOID_STOPWORDS = {
    "太辣", "辣", "辣椒", "太油", "油腻", "肉", "荤", "生冷", "甜", "咸", "东西", "这个", "那个",
}
GOAL_KEYWORDS = ("清淡", "高蛋白", "素食", "主食", "饮品", "低脂")


def parse_query_constraints(query: str) -> Dict[str, Any]:
    """从中文自然语言需求中抽取“收紧型”约束。

    仅识别显式的预算、辣度、过敏原、忌口与目标标签。过敏原和忌口会与
    已有偏好求并集，永远不会因为一句话而被移除。
    """
    q = str(query or "").strip()
    parsed: Dict[str, Any] = {
        "budget": None,
        "spicy_tolerance": None,
        "allergens": [],
        "avoid_ingredients": [],
        "goals": [],
    }
    if not q:
        return parsed
    match = BUDGET_RE_1.search(q) or BUDGET_RE_2.search(q) or BUDGET_RE_3.search(q)
    if match:
        parsed["budget"] = float(match.group(1))
    for pattern, tolerance in SPICY_PATTERNS:
        if pattern.search(q):
            parsed["spicy_tolerance"] = tolerance
            break
    for allergen in ALLERGEN_KEYWORDS:
        if f"{allergen}过敏" in q or f"对{allergen}过敏" in q:
            if allergen not in parsed["allergens"]:
                parsed["allergens"].append(allergen)
    for match in AVOID_RE.finditer(q):
        raw = match.group(1)
        for token in re.split(r"[、和及/]", raw):
            token = token.strip()
            if token and token not in AVOID_STOPWORDS and len(token) <= 12:
                if token not in parsed["avoid_ingredients"]:
                    parsed["avoid_ingredients"].append(token)
    for goal in GOAL_KEYWORDS:
        if goal in q and goal not in parsed["goals"]:
            parsed["goals"].append(goal)
    return parsed


# ----------------------------------------------------------------------
# 约束与硬过滤
# ----------------------------------------------------------------------
class ConstraintResolver:
    """把偏好、自然语言查询和显式覆盖合并成一份硬约束快照。"""

    def __init__(self, preferences: Dict[str, Any]):
        self.preferences = copy.deepcopy(preferences)

    def resolve(self, query: str = "", overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        overrides = overrides or {}
        if not isinstance(overrides, dict):
            raise ValueError("overrides 必须是字典")
        allowed_override_keys = {
            "budget", "spicy_tolerance", "allergens", "avoid_ingredients",
            "goals", "allow_unknown_allergens", "disliked_tags",
        }
        unknown_keys = set(overrides) - allowed_override_keys
        if unknown_keys:
            raise ValueError(f"不支持的约束字段：{sorted(unknown_keys)}")
        parsed = parse_query_constraints(query)
        prefs = self.preferences

        budget = float(prefs.get("budget", 15.0))
        if parsed["budget"] is not None:
            budget = float(parsed["budget"])
        if "budget" in overrides:
            budget = float(overrides["budget"])

        tolerance = prefs.get("spicy_tolerance", 1)
        if parsed["spicy_tolerance"] is not None:
            tolerance = parsed["spicy_tolerance"]
        if "spicy_tolerance" in overrides:
            tolerance = overrides["spicy_tolerance"]

        allergens = list(prefs.get("allergens") or [])
        for item in list(parsed["allergens"]) + list(overrides.get("allergens") or []):
            if str(item) and str(item) not in allergens:
                allergens.append(str(item))
        avoid = list(prefs.get("avoid_ingredients") or [])
        for item in list(parsed["avoid_ingredients"]) + list(overrides.get("avoid_ingredients") or []):
            if str(item) and str(item) not in avoid:
                avoid.append(str(item))
        goals = list(prefs.get("goals") or [])
        for item in list(parsed["goals"]) + list(overrides.get("goals") or []):
            if str(item) and str(item) not in goals:
                goals.append(str(item))
        disliked = list(prefs.get("disliked_tags") or [])
        for item in overrides.get("disliked_tags") or []:
            if str(item) and str(item) not in disliked:
                disliked.append(str(item))
        allow_unknown = bool(prefs.get("allow_unknown_allergens", False))
        if "allow_unknown_allergens" in overrides:
            allow_unknown = bool(overrides["allow_unknown_allergens"])

        if not isinstance(tolerance, int) or isinstance(tolerance, bool) or not 0 <= tolerance <= 3:
            raise ValueError("辣度耐受必须是 0-3 的整数")
        if not isinstance(budget, (int, float)) or isinstance(budget, bool) or not 1 <= float(budget) <= 500:
            raise ValueError("预算必须是 1-500 元之间的数字")
        for name, values in (("过敏原", allergens), ("忌口配料", avoid), ("目标", goals)):
            if not all(isinstance(x, str) and x.strip() for x in values):
                raise ValueError(f"{name}列表必须是非空字符串数组")

        return {
            "allergens": sorted(set(allergens)),
            "avoid_ingredients": sorted(set(avoid)),
            "spicy_tolerance": int(tolerance),
            "budget": round(float(budget), 2),
            "goals": list(dict.fromkeys(goals)),
            "disliked_tags": list(dict.fromkeys(disliked)),
            "allow_unknown_allergens": allow_unknown,
            "query_parsed": parsed,
        }


class HardConstraintFilter:
    """基于 Semantica 图遍历的硬约束过滤器。"""

    def __init__(self, service: "DecisionService"):
        self.service = service

    @staticmethod
    def _ingredient_contains_avoid(ingredients: Sequence[str], avoid: Sequence[str]) -> List[str]:
        hits = []
        for bad in avoid:
            if any(str(bad) in ingredient for ingredient in ingredients):
                hits.append(str(bad))
        return sorted(set(hits))

    def apply(self, constraints: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[str]]:
        excluded = Counter()
        unknown_excluded: List[Dict[str, str]] = []
        graph_failed: List[str] = []
        blacklisted_ids: List[str] = []
        candidates: List[Dict[str, Any]] = []
        venues = self.service.venues
        blacklist = self.service.store.blacklist()
        blacklist_ids = {str(row["venue_id"]) for row in blacklist}
        unknown_available: List[Dict[str, str]] = []
        for dish in self.service.dishes:
            did = str(dish["id"])
            venue_id = str(dish.get("venue_id"))
            if not bool(dish.get("available", True)):
                excluded["unavailable"] += 1
                continue
            if venue_id in blacklist_ids:
                excluded["blacklisted_venue"] += 1
                if venue_id not in blacklisted_ids:
                    blacklisted_ids.append(venue_id)
                continue
            safety = self.service.safety_profile(did)
            if not safety.get("graph_verified"):
                excluded["graph_unverified"] += 1
                graph_failed.append(did)
                continue
            status = str(safety.get("allergen_status") or dish.get("allergen_status") or "unknown")
            if status != "known":
                unknown_available.append({"id": did, "name": str(dish["name"])})
                if not constraints.get("allow_unknown_allergens", False):
                    excluded["unknown_allergen"] += 1
                    unknown_excluded.append({"id": did, "name": str(dish["name"])})
                    continue
            graph_ingredients = list(safety.get("ingredients") or [])
            graph_allergens = list(safety.get("allergens") or [])
            detected_allergens = set(graph_allergens)
            # 双重保险：若词表节点遗漏，但配料名本身含过敏原关键词，也判冲突。
            for allergen in constraints.get("allergens") or []:
                if any(str(allergen) in ing for ing in graph_ingredients):
                    detected_allergens.add(str(allergen))
            conflicts = sorted(detected_allergens.intersection(constraints.get("allergens") or []))
            if conflicts:
                excluded["allergen_conflict"] += 1
                continue
            avoid_hits = self._ingredient_contains_avoid(
                graph_ingredients, constraints.get("avoid_ingredients") or [],
            )
            if avoid_hits:
                excluded["avoid_conflict"] += 1
                continue
            price = float(dish.get("price", 0))
            if price > float(constraints["budget"]) + 1e-9:
                excluded["over_budget"] += 1
                continue
            if int(dish.get("spicy", 0)) > int(constraints["spicy_tolerance"]):
                excluded["too_spicy"] += 1
                continue
            candidates.append({
                "dish": dish,
                "venue": venues.get(venue_id, {}),
                "safety": safety,
                "detected_allergens": sorted(detected_allergens),
                "avoid_hits": avoid_hits,
            })
        summary = {
            "total": len(self.service.dishes),
            "candidates": len(candidates),
            "unavailable": excluded["unavailable"],
            "blacklisted_venue": excluded["blacklisted_venue"],
            "unknown_allergen": excluded["unknown_allergen"],
            "allergen_conflict": excluded["allergen_conflict"],
            "avoid_conflict": excluded["avoid_conflict"],
            "over_budget": excluded["over_budget"],
            "too_spicy": excluded["too_spicy"],
            "graph_unverified": excluded["graph_unverified"],
            "unknown_excluded": unknown_excluded,
            "unknown_available": unknown_available,
            "graph_unverified_ids": graph_failed,
            "blacklisted_venues": sorted(blacklist_ids),
        }
        notes: List[str] = []
        if unknown_excluded:
            names = "、".join(f"{item['name']}（{item['id']}）" for item in unknown_excluded)
            notes.append(
                f"已默认排除 {len(unknown_excluded)} 道过敏原状态未知的菜品：{names}。"
                "这些菜品在人工确认过敏原前不会进入推荐。"
            )
        if graph_failed:
            notes.append(
                f"有 {len(graph_failed)} 道菜在 Semantica 图中缺少配料关系，已按“无法验证即不安全”排除。"
            )
        if blacklist_ids:
            names = "、".join(str(venues.get(v, {}).get("name", v)) for v in sorted(blacklist_ids))
            notes.append(f"以下窗口/店铺处于黑名单，已从候选中移除：{names}。")
        return candidates, summary, notes


# ----------------------------------------------------------------------
# 软打分
# ----------------------------------------------------------------------
class SoftScorer:
    """六维可解释软打分。所有分量归一化到 [0,1]，权重可配置。"""

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        prior_mean: float = RATING_PRIOR_MEAN,
        prior_count: float = RATING_PRIOR_COUNT,
    ):
        raw = dict(DEFAULT_SCORING_WEIGHTS)
        if weights:
            unknown = set(weights) - set(raw)
            if unknown:
                raise ValueError(f"未知打分权重：{sorted(unknown)}")
            raw.update({k: float(v) for k, v in weights.items()})
        if any(v < 0 for v in raw.values()) or sum(raw.values()) <= 0:
            raise ValueError("打分权重必须非负且总和大于 0")
        total = sum(raw.values())
        normalized = {key: float(value) / total for key, value in raw.items()}
        # 消除浮点归一化的尾差，保证输出权重和严格为 1。
        last_key = sorted(normalized)[-1]
        normalized[last_key] += 1.0 - sum(normalized.values())
        self.weights = {key: round(value, 6) for key, value in normalized.items()}
        self.weights[last_key] = round(
            self.weights[last_key] + 1.0 - sum(self.weights.values()), 6,
        )
        self.prior_mean = float(prior_mean)
        self.prior_count = float(prior_count)

    def bayesian_rating(self, dish: Dict[str, Any]) -> float:
        rating = float(dish.get("rating", 0))
        count = max(0.0, float(dish.get("rating_count", 0)))
        score = (self.prior_count * self.prior_mean + rating * count) / (
            self.prior_count + count
        )
        return round(clamp(score, 0.0, 5.0), 4)

    def score(
        self,
        candidate: Dict[str, Any],
        constraints: Dict[str, Any],
        feedback: Dict[str, Any],
    ) -> Tuple[float, Dict[str, Any]]:
        dish = candidate["dish"]
        rating = float(dish.get("rating", 0))
        goals = constraints.get("goals") or []
        tags = [str(t) for t in dish.get("tags") or []]
        matched_goals = [goal for goal in goals if goal in tags]
        goal_match = (len(matched_goals) / len(goals)) if goals else 0.5
        taste = clamp(0.70 * (rating / 5.0) + 0.30 * goal_match)
        budget = float(constraints["budget"])
        price = float(dish.get("price", 0))
        price_fit = clamp(0.35 + 0.65 * (budget - price) / max(budget, 1.0))
        bayes = self.bayesian_rating(dish)
        bayes_score = clamp(bayes / 5.0)
        protein = float(dish.get("protein_g", 0))
        vegetable = float(dish.get("vegetable_g", 0))
        nutrition = clamp(0.60 * min(1.0, protein / 30.0) + 0.40 * min(1.0, vegetable / 200.0))
        freshness = clamp(float(dish.get("freshness", 0)) / 5.0)
        feedback_penalty = clamp(float(feedback.get("penalty", 0.0)), 0.0, 0.8)
        feedback_score = clamp(1.0 - feedback_penalty)
        components = {
            "taste": taste,
            "price": price_fit,
            "bayesian": bayes_score,
            "nutrition": nutrition,
            "freshness": freshness,
            "feedback": feedback_score,
        }
        contributions = {
            key: round(components[key] * self.weights[key], 6)
            for key in components
        }
        total = clamp(sum(contributions.values()) / max(sum(self.weights.values()), 1e-9))
        breakdown = {
            **{key: round(value, 4) for key, value in components.items()},
            "weights": dict(self.weights),
            "weighted_contributions": contributions,
            "bayes_rating": bayes,
            "rating": round(rating, 3),
            "rating_count": int(dish.get("rating_count", 0)),
            "goal_match": round(goal_match, 4),
            "matched_goals": matched_goals,
            "price": round(price, 2),
            "budget": round(budget, 2),
            "protein_g": round(protein, 2),
            "vegetable_g": round(vegetable, 2),
            "freshness_raw": round(float(dish.get("freshness", 0)), 3),
            "feedback_penalty": round(feedback_penalty, 4),
            "user_dish_avg": feedback.get("dish_avg", 0.0),
            "user_dish_count": feedback.get("dish_count", 0),
            "venue_recent_low": feedback.get("venue_recent_low", 0),
            "venue_recent_count": feedback.get("venue_recent_count", 0),
        }
        return round(total, 4), breakdown


# ----------------------------------------------------------------------
# MMR 多样性
# ----------------------------------------------------------------------
class MMRSelector:
    """Maximal Marginal Relevance：兼顾相关性与窗口/标签/配料多样性。"""

    def __init__(self, lambda_: float = 0.72):
        if not 0 < lambda_ < 1:
            raise ValueError("MMR lambda 必须在 (0,1) 内")
        self.lambda_ = float(lambda_)

    @staticmethod
    def similarity(a: Dict[str, Any], b: Dict[str, Any]) -> float:
        dish_a, dish_b = a["dish"], b["dish"]
        sim = 0.0
        if str(dish_a.get("venue_id")) == str(dish_b.get("venue_id")):
            sim += 0.55
        tags_a, tags_b = set(dish_a.get("tags") or []), set(dish_b.get("tags") or [])
        sim += 0.30 * (len(tags_a & tags_b) / max(1, len(tags_a | tags_b)))
        ing_a = set(a["safety"].get("ingredients") or [])
        ing_b = set(b["safety"].get("ingredients") or [])
        sim += 0.15 * (len(ing_a & ing_b) / max(1, len(ing_a | ing_b)))
        return clamp(sim)

    def select(self, candidates: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
        if not candidates or count <= 0:
            return []
        pool = sorted(candidates, key=lambda c: (-c["score"], c["dish"]["id"]))
        selected = [pool.pop(0)]
        selected[0]["mmr_score"] = round(float(selected[0]["score"]), 4)
        selected[0]["max_similarity_to_selected"] = 0.0
        while pool and len(selected) < count:
            best = None
            best_key = None
            for candidate in pool:
                max_sim = max(self.similarity(candidate, chosen) for chosen in selected)
                mmr_score = self.lambda_ * float(candidate["score"]) - (1 - self.lambda_) * max_sim
                key = (mmr_score, float(candidate["score"]), str(candidate["dish"]["id"]))
                if best_key is None or key > best_key:
                    best_key = key
                    best = candidate
                    candidate["max_similarity_to_selected"] = round(max_sim, 4)
                    candidate["mmr_score"] = round(mmr_score, 4)
            pool.remove(best)
            selected.append(best)
        return selected

    def diversity(self, selected: List[Dict[str, Any]]) -> Dict[str, Any]:
        venues = [str(c["dish"].get("venue_id")) for c in selected]
        tag_sets = [set(c["dish"].get("tags") or []) for c in selected]
        max_pairwise = 0.0
        for i in range(len(selected)):
            for j in range(i + 1, len(selected)):
                max_pairwise = max(max_pairwise, self.similarity(selected[i], selected[j]))
        return {
            "unique_venues": len(set(venues)),
            "venue_ids": venues,
            "tag_union": sorted(set().union(*tag_sets)) if tag_sets else [],
            "max_pairwise_similarity": round(max_pairwise, 4),
            "mmr_lambda": self.lambda_,
        }


class ReasonBuilder:
    """生成引用真实约束值与得分分项的推荐理由。"""

    METRIC_NAMES = {
        "taste": "口味",
        "price": "价格",
        "bayesian": "口碑",
        "nutrition": "营养",
        "freshness": "新鲜度",
        "feedback": "反馈",
    }

    @classmethod
    def build(
        cls,
        candidate: Dict[str, Any],
        constraints: Dict[str, Any],
        rank: int,
        diversity_note: str = "",
    ) -> List[str]:
        dish = candidate["dish"]
        safety = candidate["safety"]
        breakdown = candidate["score_breakdown"]
        venue = candidate["venue"]
        reasons: List[str] = []
        allergen_list = "、".join(constraints.get("allergens") or []) or "未登记过敏原"
        reasons.append(
            f"过敏安全（Semantica 图遍历）：从 Dish 节点查到 {len(safety.get('ingredients') or [])} 种配料、"
            f"{len(safety.get('allergens') or [])} 类已知过敏原，未发现 {allergen_list}；"
            f"过敏原状态为“{safety.get('allergen_status', 'unknown')}”。"
        )
        avoid = constraints.get("avoid_ingredients") or []
        if avoid:
            reasons.append(
                f"忌口核对：图中配料未出现 {'、'.join(avoid)}。"
            )
        reasons.append(
            f"预算与辣度：¥{float(dish.get('price', 0)):.1f} ≤ 预算 ¥{float(constraints['budget']):.1f}；"
            f"辣度 {int(dish.get('spicy', 0))} ≤ 耐受 {int(constraints['spicy_tolerance'])}。"
        )
        goals = constraints.get("goals") or []
        matched = breakdown.get("matched_goals") or []
        if goals:
            if matched:
                reasons.append(
                    f"目标匹配：菜品标签命中 {'、'.join(matched)}；"
                    f"蛋白质 {breakdown['protein_g']:.1f} g、蔬菜 {breakdown['vegetable_g']:.1f} g。"
                )
            else:
                reasons.append(
                    f"目标说明：未命中目标标签 {'、'.join(goals)}，但通过全部安全与预算硬约束；"
                    f"蛋白质 {breakdown['protein_g']:.1f} g、蔬菜 {breakdown['vegetable_g']:.1f} g。"
                )
        reasons.append(
            f"口碑与新鲜度：评分 {breakdown['rating']:.1f}/5（{breakdown['rating_count']} 条），"
            f"贝叶斯评分 {breakdown['bayes_rating']:.2f}/5，新鲜度 {breakdown['freshness_raw']:.1f}/5。"
        )
        comps = "、".join(
            f"{cls.METRIC_NAMES[key]} {breakdown[key]:.2f}" for key in cls.METRIC_NAMES
        )
        reasons.append(
            f"综合得分 {candidate['score']:.3f}（{comps}；反馈惩罚 {breakdown['feedback_penalty']:.2f}）。"
        )
        reasons.append(
            f"供应信息：{venue.get('name', '未知窗口')}（{'食堂' if venue.get('type') == 'canteen' else '外卖'}），"
            f"当前可售，来自 {safety.get('source', 'Semantica ContextGraph')} 图遍历与合成菜单。"
        )
        if diversity_note:
            reasons.append(diversity_note)
        if rank == 1:
            reasons.append("本次推荐综合排序第 1，并作为 MMR 多样性的起点。")
        return reasons


# ----------------------------------------------------------------------
# 反馈学习
# ----------------------------------------------------------------------
class FeedbackLearner:
    """最近 5 次评分窗口内的差评规则与永不放松安全约束的反馈策略。"""

    def __init__(self, window: int = BLACKLIST_WINDOW, threshold: int = 2,
                 low_stars: int = LOW_RATING_STARS):
        self.window = int(window)
        self.threshold = int(threshold)
        self.low_stars = int(low_stars)

    def evaluate_venue(self, store: AppStore, venue_id: str,
                       dish_ids: Sequence[str]) -> Dict[str, Any]:
        recent = store.recent_venue_ratings(venue_id, dish_ids, limit=self.window)
        low_count = sum(1 for row in recent if int(row["stars"]) <= self.low_stars)
        already = store.is_blacklisted(venue_id)
        newly_blacklisted = False
        reason = ""
        if low_count >= self.threshold:
            reason = (
                f"最近 {len(recent)} 次评分中有 {low_count} 次不高于 {self.low_stars} 星，"
                f"达到“{self.window} 次窗口内 ≥{self.threshold} 次差评”的阈值。"
            )
            if not already:
                store.blacklist_venue(venue_id, reason)
                newly_blacklisted = True
        return {
            "venue_id": venue_id,
            "recent_ratings": recent,
            "recent_count": len(recent),
            "recent_low_count": low_count,
            "threshold": self.threshold,
            "window": self.window,
            "already_blacklisted": already,
            "newly_blacklisted": newly_blacklisted,
            "blacklisted": store.is_blacklisted(venue_id),
            "reason": reason,
        }


# ----------------------------------------------------------------------
# 决策服务
# ----------------------------------------------------------------------
class DecisionService:
    """完整的硬约束 + 软打分 + MMR + 可解释理由 + 反馈学习服务。"""

    def __init__(
        self,
        root: Path,
        kb: Optional[SemanticaKB] = None,
        store: Optional[AppStore] = None,
        menu: Optional[Dict[str, Any]] = None,
        preferences: Optional[Dict[str, Any]] = None,
        scoring_weights: Optional[Dict[str, float]] = None,
        auto_build: bool = True,
        mmr_lambda: float = 0.72,
    ):
        self.root = Path(root).resolve()
        extractor = MenuExtractor(self.root)
        self.menu = menu or extractor.load_menu()
        self.preferences_raw = preferences or extractor.load_preferences()
        self.venues = {str(v["id"]): v for v in self.menu.get("venues", [])}
        self.dishes = [dict(d) for d in self.menu.get("dishes", [])]
        self.dish_map = {str(d["id"]): d for d in self.dishes}
        self.store = store or AppStore(
            self.root / "data" / "app_state.db",
            raw_ratings_path=self.root / "data" / "raw" / "ratings.json",
        )
        self.kb = kb or SemanticaKB(self.root, namespace="canteen_delivery")
        if auto_build and not self.kb.kg.get("entities"):
            built = build_knowledge_base(
                self.root, kb=self.kb, ratings_summary=self.store.all_dish_rating_summary(),
            )
            self.menu = built["menu"]
            self.venues = {str(v["id"]): v for v in self.menu.get("venues", [])}
            self.dishes = [dict(d) for d in self.menu.get("dishes", [])]
            self.dish_map = {str(d["id"]): d for d in self.dishes}
        stored_preferences = self.store.get_preferences()
        self.preferences = copy.deepcopy(stored_preferences or self.preferences_raw)
        self.scorer = SoftScorer(scoring_weights)
        self.selector = MMRSelector(mmr_lambda)
        self.filter = HardConstraintFilter(self)
        self.feedback_learner = FeedbackLearner()

    # ------------------------------------------------------------------
    # 基础访问
    # ------------------------------------------------------------------
    def get_preferences(self) -> Dict[str, Any]:
        return copy.deepcopy(self.preferences)

    def update_preferences(self, changes: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(changes, dict) or not changes:
            raise ValueError("偏好更新必须是非空字典")
        allowed = {
            "allergens", "avoid_ingredients", "spicy_tolerance", "budget",
            "goals", "disliked_tags", "allow_unknown_allergens", "user_id",
        }
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(f"不支持的偏好字段：{sorted(unknown)}")
        updated = copy.deepcopy(self.preferences)
        for key in ("allergens", "avoid_ingredients"):
            if key in changes:
                values = changes[key]
                if not isinstance(values, list) or not all(isinstance(x, str) and x.strip() for x in values):
                    raise ValueError(f"{key} 必须是非空字符串数组")
                # 安全检查只增不减，避免一次工具调用意外放宽过敏/忌口。
                merged = list(dict.fromkeys(list(updated.get(key) or []) + [x.strip() for x in values]))
                updated[key] = merged
        if "spicy_tolerance" in changes:
            value = changes["spicy_tolerance"]
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 3:
                raise ValueError("spicy_tolerance 必须是 0-3 的整数")
            updated["spicy_tolerance"] = value
        if "budget" in changes:
            value = changes["budget"]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 1 <= float(value) <= 500:
                raise ValueError("budget 必须是 1-500 元之间的数字")
            updated["budget"] = round(float(value), 2)
        if "goals" in changes:
            value = changes["goals"]
            if not isinstance(value, list) or not all(isinstance(x, str) and x.strip() for x in value):
                raise ValueError("goals 必须是非空字符串数组")
            updated["goals"] = list(dict.fromkeys(x.strip() for x in value))
        if "disliked_tags" in changes:
            value = changes["disliked_tags"]
            if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
                raise ValueError("disliked_tags 必须是字符串数组")
            updated["disliked_tags"] = list(dict.fromkeys(value))
        if "allow_unknown_allergens" in changes:
            if not isinstance(changes["allow_unknown_allergens"], bool):
                raise ValueError("allow_unknown_allergens 必须是布尔值")
            updated["allow_unknown_allergens"] = changes["allow_unknown_allergens"]
        if "user_id" in changes:
            if not isinstance(changes["user_id"], str) or not changes["user_id"].strip():
                raise ValueError("user_id 必须是非空字符串")
            updated["user_id"] = changes["user_id"].strip()
        updated["updated_at"] = utc_now()
        self.preferences = updated
        self.store.save_preferences(updated)
        self.store.log_audit("update_preferences", {
            "changes": changes, "effective": self.get_preferences(),
            "policy": "allergens/avoid_ingredients 只增不减",
        })
        return self.get_preferences()

    def dish_by_id(self, dish_id: str) -> Dict[str, Any]:
        key = str(dish_id).replace("DISH:", "", 1)
        if key not in self.dish_map:
            raise KeyError(f"不存在的菜品：{dish_id}")
        return self.dish_map[key]

    def venue_by_id(self, venue_id: str) -> Dict[str, Any]:
        key = str(venue_id).replace("VENUE:", "", 1)
        if key not in self.venues:
            raise KeyError(f"不存在的窗口/店铺：{venue_id}")
        return self.venues[key]

    def dish_ids_for_venue(self, venue_id: str) -> List[str]:
        return [str(d["id"]) for d in self.dishes if str(d.get("venue_id")) == str(venue_id)]

    def safety_profile(self, dish_id: str) -> Dict[str, Any]:
        return copy.deepcopy(self.kb.get_dish_safety(str(dish_id)))

    # ------------------------------------------------------------------
    # 推荐
    # ------------------------------------------------------------------
    def _feedback_snapshot(self) -> Dict[str, Any]:
        """基于 SQLite 评分计算每个菜品与窗口的反馈惩罚。"""
        ratings = self.store.recent_ratings(limit=1000)
        dish_ratings: Dict[str, List[int]] = defaultdict(list)
        for row in ratings:
            if row["target_type"] == "dish":
                dish_ratings[str(row["target_id"])].append(int(row["stars"]))
        dish_to_venue = {str(d["id"]): str(d.get("venue_id")) for d in self.dishes}
        venue_recent: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in ratings:  # recent_ratings 已按时间倒序
            if row["target_type"] == "venue":
                vid = str(row["target_id"])
            else:
                vid = dish_to_venue.get(str(row["target_id"]), "")
            if not vid:
                continue
            if len(venue_recent[vid]) < self.feedback_learner.window:
                venue_recent[vid].append(row)
        snapshot = {"dishes": {}, "venues": {}}
        for dish in self.dishes:
            did = str(dish["id"])
            stars = dish_ratings.get(did, [])
            avg = round(sum(stars) / len(stars), 3) if stars else 0.0
            penalty = 0.0
            if stars:
                if avg <= 2.5:
                    penalty += 0.28
                elif avg <= 3.5:
                    penalty += 0.10
            snapshot["dishes"][did] = {
                "avg": avg, "count": len(stars), "penalty": min(penalty, 0.5),
            }
        for venue_id in self.venues:
            recent = venue_recent.get(venue_id, [])
            low = sum(1 for row in recent if int(row["stars"]) <= LOW_RATING_STARS)
            venue_penalty = min(0.6, 0.18 * low)
            snapshot["venues"][venue_id] = {
                "recent": recent, "recent_count": len(recent),
                "recent_low": low, "penalty": venue_penalty,
            }
        return snapshot

    def _feedback_for_candidate(self, dish: Dict[str, Any], snapshot: Dict[str, Any]) -> Dict[str, Any]:
        did = str(dish["id"])
        vid = str(dish.get("venue_id"))
        d = snapshot["dishes"].get(did, {"avg": 0.0, "count": 0, "penalty": 0.0})
        v = snapshot["venues"].get(vid, {"recent": [], "recent_count": 0, "recent_low": 0, "penalty": 0.0})
        penalty = clamp(float(d.get("penalty", 0.0)) + float(v.get("penalty", 0.0)), 0.0, 0.8)
        return {
            "dish_avg": d.get("avg", 0.0),
            "dish_count": d.get("count", 0),
            "venue_recent_count": v.get("recent_count", 0),
            "venue_recent_low": v.get("recent_low", 0),
            "penalty": round(penalty, 4),
        }

    @staticmethod
    def _diversity_note(candidate: Dict[str, Any], selected: Sequence[Dict[str, Any]],
                        selector: MMRSelector) -> str:
        if not selected:
            return ""
        comparisons = [selector.similarity(candidate, chosen) for chosen in selected]
        if not comparisons:
            return ""
        max_sim = max(comparisons)
        venues = {str(chosen["dish"].get("venue_id")) for chosen in selected}
        if str(candidate["dish"].get("venue_id")) not in venues:
            return f"多样性（MMR）：与已选菜品来自不同窗口/店铺，最大相似度 {max_sim:.2f}。"
        return f"多样性（MMR）：与已选菜品最大相似度 {max_sim:.2f}，用于控制同质化。"

    def recommend(
        self,
        query: str = "",
        count: int = 3,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if isinstance(count, bool) or not isinstance(count, int) or not 2 <= count <= 3:
            raise ValueError("推荐数量必须是 2 或 3")
        if query is None:
            query = ""
        if not isinstance(query, str):
            raise ValueError("query 必须是字符串")
        resolver = ConstraintResolver(self.preferences)
        constraints = resolver.resolve(query, overrides)
        candidates, excluded, notes = self.filter.apply(constraints)
        feedback_snapshot = self._feedback_snapshot()
        for candidate in candidates:
            feedback = self._feedback_for_candidate(candidate["dish"], feedback_snapshot)
            score, breakdown = self.scorer.score(candidate, constraints, feedback)
            candidate["feedback"] = feedback
            candidate["score"] = score
            candidate["score_breakdown"] = breakdown
        selected = self.selector.select(candidates, count) if candidates else []
        for rank, candidate in enumerate(selected, 1):
            diversity_note = ""
            if len(selected) > 1:
                others = selected[:rank - 1]
                diversity_note = self._diversity_note(candidate, others, self.selector)
            candidate["reasons"] = ReasonBuilder.build(candidate, constraints, rank, diversity_note)
            candidate["rank"] = rank
        public = [self._public_recommendation(candidate) for candidate in selected]
        no_result = not public
        message = ""
        if no_result:
            message = (
                "在当前的过敏原、忌口、预算、辣度和黑名单硬约束下没有可用菜品。"
                "系统不会自动放宽任何安全约束；请手动修改偏好或预算后重试。"
            )
            notes.append(message)
        elif len(public) < count:
            notes.append(f"符合条件的菜品只有 {len(public)} 道，少于请求的 {count} 道；系统未放宽约束补足。")
        diversity = self.selector.diversity(selected)
        saved_recs = [
            {"dish_id": item["dish_id"], "name": item["name"], "venue_id": item["venue_id"],
             "price": item["price"], "score": item["score"]}
            for item in public
        ]
        history_id = self.store.save_recommendation(
            query=query, preferences=self.preferences, constraints=constraints,
            recommendations=saved_recs, notes=notes,
        )
        self.store.log_audit("recommend", {
            "history_id": history_id,
            "query": query,
            "count": count,
            "constraints": constraints,
            "recommendations": [item["dish_id"] for item in public],
            "excluded_summary": {k: v for k, v in excluded.items() if not isinstance(v, list)},
            "no_result": no_result,
        })
        return {
            "ok": True,
            "query": query,
            "count": len(public),
            "requested_count": count,
            "recommendations": public,
            "constraints": constraints,
            "preferences": self.get_preferences(),
            "excluded_summary": excluded,
            "notes": notes,
            "no_result": no_result,
            "message": message,
            "history_id": history_id,
            "diversity": diversity,
            "scoring_weights": dict(self.scorer.weights),
            "source": "Semantica ContextGraph + data/raw/menu.json + SQLite feedback",
        }

    @staticmethod
    def _public_recommendation(candidate: Dict[str, Any]) -> Dict[str, Any]:
        dish = candidate["dish"]
        venue = candidate["venue"]
        safety = candidate["safety"]
        return {
            "dish_id": str(dish["id"]),
            "name": str(dish["name"]),
            "venue_id": str(dish["venue_id"]),
            "venue_name": str(venue.get("name", "")),
            "venue_type": str(venue.get("type", "")),
            "price": round(float(dish.get("price", 0)), 2),
            "spicy": int(dish.get("spicy", 0)),
            "tags": list(dish.get("tags") or []),
            "description": str(dish.get("description", "")),
            "protein_g": round(float(dish.get("protein_g", 0)), 2),
            "vegetable_g": round(float(dish.get("vegetable_g", 0)), 2),
            "rating": round(float(dish.get("rating", 0)), 2),
            "rating_count": int(dish.get("rating_count", 0)),
            "score": float(candidate["score"]),
            "score_breakdown": candidate["score_breakdown"],
            "reasons": list(candidate["reasons"]),
            "safety_evidence": {
                "graph_verified": bool(safety.get("graph_verified")),
                "traversal_source": safety.get("source"),
                "ingredients": list(safety.get("ingredients") or []),
                "allergens": list(safety.get("allergens") or []),
                "allergen_status": safety.get("allergen_status"),
                "allergen_check": "pass",
                "avoid_check": "pass",
                "menu_source": "data/raw/menu.json",
            },
            "feedback": dict(candidate.get("feedback") or {}),
            "mmr_score": candidate.get("mmr_score"),
            "max_similarity_to_selected": candidate.get("max_similarity_to_selected"),
        }

    # ------------------------------------------------------------------
    # 菜品解释 / 菜单检索
    # ------------------------------------------------------------------
    def explain_dish(self, dish_id: str) -> Dict[str, Any]:
        dish = self.dish_by_id(dish_id)
        safety = self.safety_profile(dish["id"])
        prefs = self.get_preferences()
        detected = set(safety.get("allergens") or [])
        for allergen in prefs.get("allergens") or []:
            if any(str(allergen) in ing for ing in safety.get("ingredients") or []):
                detected.add(str(allergen))
        allergy_conflicts = sorted(detected.intersection(prefs.get("allergens") or []))
        avoid_hits = [
            bad for bad in prefs.get("avoid_ingredients") or []
            if any(str(bad) in ing for ing in safety.get("ingredients") or [])
        ]
        checks = {
            "available": bool(dish.get("available", True)),
            "graph_verified": bool(safety.get("graph_verified")),
            "allergen_status_known": str(safety.get("allergen_status")) == "known",
            "allergen_safe": not allergy_conflicts,
            "avoid_safe": not avoid_hits,
            "budget_ok": float(dish.get("price", 0)) <= float(prefs.get("budget", 0)),
            "spicy_ok": int(dish.get("spicy", 0)) <= int(prefs.get("spicy_tolerance", 0)),
            "venue_blacklisted": self.store.is_blacklisted(str(dish.get("venue_id"))),
        }
        eligible = (
            checks["available"] and checks["graph_verified"] and checks["allergen_status_known"]
            and checks["allergen_safe"] and checks["avoid_safe"]
            and not checks["venue_blacklisted"]
        )
        bayes = self.scorer.bayesian_rating(dish)
        lineage = self.kb.provenance(dish_node_id(dish["id"]))
        source_docs = lineage.get("source_documents") or []
        return {
            "ok": True,
            "dish_id": dish["id"],
            "name": dish["name"],
            "venue_id": dish.get("venue_id"),
            "venue_name": self.venues.get(str(dish.get("venue_id")), {}).get("name", ""),
            "price": dish.get("price"),
            "spicy": dish.get("spicy"),
            "tags": dish.get("tags") or [],
            "description": dish.get("description"),
            "ingredients": safety.get("ingredients") or [],
            "allergens": sorted(detected),
            "allergen_status": safety.get("allergen_status"),
            "graph_verified": safety.get("graph_verified"),
            "allergy_conflicts": allergy_conflicts,
            "avoid_hits": sorted(set(avoid_hits)),
            "hard_checks": checks,
            "eligible_for_safe_recommendation": eligible,
            "bayesian_rating": bayes,
            "rating": dish.get("rating"),
            "rating_count": dish.get("rating_count"),
            "provenance_sources": source_docs,
            "provenance_chain_length": len(lineage.get("lineage_chain") or []),
            "source": "Semantica ContextGraph + ProvenanceManager",
        }

    def search_menu(
        self,
        query: str = "",
        venue_id: Optional[str] = None,
        tag: Optional[str] = None,
        max_price: Optional[float] = None,
        limit: int = 10,
    ) -> Dict[str, Any]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
            raise ValueError("limit 必须是 1-50 的整数")
        if max_price is not None and (not isinstance(max_price, (int, float)) or max_price <= 0):
            raise ValueError("max_price 必须大于 0")
        q = str(query or "").lower().strip()
        rows = []
        for dish in self.dishes:
            if venue_id and str(dish.get("venue_id")) != str(venue_id).replace("VENUE:", "", 1):
                continue
            if tag and str(tag) not in [str(t) for t in dish.get("tags") or []]:
                continue
            if max_price is not None and float(dish.get("price", 0)) > float(max_price):
                continue
            safety = self.safety_profile(dish["id"])
            haystack = " ".join([
                str(dish.get("name", "")), str(dish.get("description", "")),
                " ".join(str(t) for t in dish.get("tags") or []),
                " ".join(str(i) for i in safety.get("ingredients") or []),
            ]).lower()
            if q and q not in haystack:
                continue
            rows.append({
                "dish_id": dish["id"],
                "name": dish["name"],
                "venue_id": dish.get("venue_id"),
                "venue_name": self.venues.get(str(dish.get("venue_id")), {}).get("name", ""),
                "price": dish.get("price"),
                "spicy": dish.get("spicy"),
                "tags": dish.get("tags") or [],
                "available": bool(dish.get("available", True)),
                "allergens": safety.get("allergens") or [],
                "allergen_status": safety.get("allergen_status"),
                "graph_verified": safety.get("graph_verified"),
                "rating": dish.get("rating"),
            })
        rows.sort(key=lambda x: (-float(x.get("rating", 0)), str(x["dish_id"])))
        self.store.log_audit("search_menu", {
            "query": query, "venue_id": venue_id, "tag": tag,
            "max_price": max_price, "result_ids": [r["dish_id"] for r in rows[:limit]],
        })
        return {
            "ok": True,
            "query": query,
            "count": min(len(rows), limit),
            "total_matches": len(rows),
            "items": rows[:limit],
            "source": "Semantica ContextGraph + data/raw/menu.json",
        }

    # ------------------------------------------------------------------
    # 点单清单
    # ------------------------------------------------------------------
    def make_order_slip(self, dish_ids: Optional[Sequence[str]] = None,
                        note: str = "", use_latest: bool = True) -> Dict[str, Any]:
        if not dish_ids and use_latest:
            latest = self.store.latest_recommendation()
            if latest:
                dish_ids = [str(item["dish_id"]) for item in latest.get("recommendations") or []]
        if not dish_ids:
            raise ValueError("没有可下单的菜品；请先推荐或传入 dish_ids")
        if not isinstance(dish_ids, (list, tuple)) or len(dish_ids) > 20:
            raise ValueError("dish_ids 必须是 1-20 个菜品的列表")
        prefs = self.get_preferences()
        items = []
        reasons = []
        groups: Dict[str, Dict[str, Any]] = {}
        for raw_id in dish_ids:
            dish = self.dish_by_id(str(raw_id))
            safety = self.safety_profile(dish["id"])
            detected = set(safety.get("allergens") or [])
            for allergen in prefs.get("allergens") or []:
                if any(str(allergen) in ing for ing in safety.get("ingredients") or []):
                    detected.add(str(allergen))
            allergy_conflicts = sorted(detected.intersection(prefs.get("allergens") or []))
            avoid_hits = [
                bad for bad in prefs.get("avoid_ingredients") or []
                if any(str(bad) in ing for ing in safety.get("ingredients") or [])
            ]
            if str(safety.get("allergen_status")) != "known":
                raise ValueError(f"{dish['name']} 的过敏原状态未知，不能直接下单，请人工确认")
            if allergy_conflicts:
                raise ValueError(f"{dish['name']} 含过敏原 {'、'.join(allergy_conflicts)}，已阻止下单")
            if avoid_hits:
                raise ValueError(f"{dish['name']} 含忌口配料 {'、'.join(avoid_hits)}，已阻止下单")
            if not safety.get("graph_verified"):
                raise ValueError(f"{dish['name']} 无法通过 Semantica 图验证配料，已阻止下单")
            if not bool(dish.get("available", True)):
                raise ValueError(f"{dish['name']} 当前不可售")
            venue = self.venues.get(str(dish.get("venue_id")), {})
            vid = str(dish.get("venue_id"))
            item = {
                "dish_id": dish["id"],
                "name": dish["name"],
                "venue_id": vid,
                "venue_name": venue.get("name", ""),
                "price": round(float(dish.get("price", 0)), 2),
                "qty": 1,
                "subtotal": round(float(dish.get("price", 0)), 2),
                "ingredients": safety.get("ingredients") or [],
                "allergens": sorted(detected),
            }
            items.append(item)
            reason = f"{dish['name']}：图校验配料 {len(safety.get('ingredients') or [])} 种，未见过敏原/忌口冲突。"
            reasons.append(reason)
            group = groups.setdefault(vid, {
                "venue_id": vid,
                "venue_name": venue.get("name", ""),
                "venue_type": venue.get("type", ""),
                "location": venue.get("location", ""),
                "delivery_fee": round(float(venue.get("delivery_fee", 0) or 0), 2),
                "items": [],
            })
            group["items"].append(item)
        venue_groups = list(groups.values())
        food_total = round(sum(item["subtotal"] for item in items), 2)
        fee_total = round(sum(group["delivery_fee"] for group in venue_groups), 2)
        total = round(food_total + fee_total, 2)
        allergy_note = (
            f"对 {'、'.join(prefs.get('allergens') or [])} 过敏"
            if prefs.get("allergens") else "无登记过敏原"
        )
        avoid_note = (
            f"不吃 {'、'.join(prefs.get('avoid_ingredients') or [])}"
            if prefs.get("avoid_ingredients") else "无特别忌口"
        )
        safety_note = (
            f"{allergy_note}；{avoid_note}。请商家确认配料并避免交叉接触。"
            "过敏原与忌口必须人工再次确认，本清单不构成真实医疗或食品安全保证。"
        )
        slip = {
            "ok": True,
            "order_id": "ORD-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f"),
            "created_at": utc_now(),
            "venues": venue_groups,
            "items": items,
            "food_total": food_total,
            "delivery_fee_total": fee_total,
            "total": total,
            "notes": [safety_note] + ([note.strip()] if note and note.strip() else []),
            "safety_reasons": reasons,
            "preferences_snapshot": {
                "allergens": list(prefs.get("allergens") or []),
                "avoid_ingredients": list(prefs.get("avoid_ingredients") or []),
            },
            "source": "data/raw/menu.json + Semantica ContextGraph 安全校验",
        }
        self.store.log_audit("make_order_slip", {
            "order_id": slip["order_id"], "dish_ids": [i["dish_id"] for i in items],
            "total": total, "note": note,
        })
        return slip

    # ------------------------------------------------------------------
    # 评分与反馈学习
    # ------------------------------------------------------------------
    def _sync_dish_and_venue(self, dish: Dict[str, Any], venue_id: str) -> Dict[str, Any]:
        dish_stats = self.store.dish_rating_summary(str(dish["id"]))
        dish_synced = self.kb.sync_entity_metadata(dish_node_id(dish["id"]), {
            "user_rating_avg": dish_stats["avg"],
            "user_rating_count": dish_stats["count"],
            "last_feedback_at": utc_now(),
        })
        dish_ids = self.dish_ids_for_venue(venue_id)
        venue_stats = self.store.venue_rating_summary(venue_id, dish_ids)
        venue_synced = self.kb.sync_entity_metadata(venue_node_id(venue_id), {
            "user_rating_avg": venue_stats["avg"],
            "user_rating_count": venue_stats["count"],
            "blacklisted": self.store.is_blacklisted(venue_id),
            "last_feedback_at": utc_now(),
        })
        return {
            "dish_metadata_synced": bool(dish_synced),
            "venue_metadata_synced": bool(venue_synced),
            "dish_stats": dish_stats,
            "venue_stats": venue_stats,
        }

    def _record_feedback_audit(self, action: str, rated_id: str, venue_id: str,
                               stars: int, comment: str, feedback: Dict[str, Any],
                               sync: Dict[str, Any]) -> None:
        self.store.log_audit(action, {
            "target_id": rated_id,
            "venue_id": venue_id,
            "stars": stars,
            "comment": comment[:300],
            "recent_count": feedback["recent_count"],
            "recent_low_count": feedback["recent_low_count"],
            "newly_blacklisted": feedback["newly_blacklisted"],
            "blacklisted": feedback["blacklisted"],
            "graph_sync": sync,
            "safety_preferences_unchanged": True,
        })

    def _finish_venue_blacklist_metadata(self, venue_id: str) -> None:
        if self.store.is_blacklisted(venue_id):
            self.kb.sync_entity_metadata(venue_node_id(venue_id), {
                "blacklisted": True,
                "blacklist_reason": "最近评分窗口差评阈值触发",
            })

    def rate_dish(self, dish_id: str, stars: int, comment: str = "",
                  sync_graph: bool = True) -> Dict[str, Any]:
        dish = self.dish_by_id(dish_id)
        venue_id = str(dish.get("venue_id"))
        rating = self.store.add_rating("dish", str(dish["id"]), stars, comment)
        feedback = self.feedback_learner.evaluate_venue(
            self.store, venue_id, self.dish_ids_for_venue(venue_id),
        )
        sync: Dict[str, Any] = {}
        if sync_graph:
            sync = self._sync_dish_and_venue(dish, venue_id)
            self._finish_venue_blacklist_metadata(venue_id)
        self._record_feedback_audit(
            "rate_dish", str(dish["id"]), venue_id, stars, comment or "", feedback, sync,
        )
        return {
            "ok": True,
            "rating": rating,
            "venue_id": venue_id,
            "venue_name": self.venues.get(venue_id, {}).get("name", ""),
            "feedback": {
                key: feedback[key] for key in (
                    "recent_count", "recent_low_count", "threshold", "window",
                    "already_blacklisted", "newly_blacklisted", "blacklisted", "reason",
                )
            },
            "graph_sync": sync,
            "preferences_unchanged": True,
            "safety_policy": "评分反馈不会放宽过敏原或忌口；只可能把窗口加入黑名单。",
            "source": "SQLite ratings + Semantica graph metadata write-back",
        }

    def rate_venue(self, venue_id: str, stars: int, comment: str = "",
                   sync_graph: bool = True) -> Dict[str, Any]:
        venue = self.venue_by_id(venue_id)
        vid = str(venue["id"])
        rating = self.store.add_rating("venue", vid, stars, comment)
        dish_ids = self.dish_ids_for_venue(vid)
        feedback = self.feedback_learner.evaluate_venue(self.store, vid, dish_ids)
        sync: Dict[str, Any] = {}
        if sync_graph:
            venue_stats = self.store.venue_rating_summary(vid, dish_ids)
            synced = self.kb.sync_entity_metadata(venue_node_id(vid), {
                "user_rating_avg": venue_stats["avg"],
                "user_rating_count": venue_stats["count"],
                "blacklisted": self.store.is_blacklisted(vid),
                "last_feedback_at": utc_now(),
            })
            sync = {
                "venue_metadata_synced": bool(synced),
                "venue_stats": venue_stats,
            }
            self._finish_venue_blacklist_metadata(vid)
        self._record_feedback_audit(
            "rate_venue", vid, vid, stars, comment or "", feedback, sync,
        )
        return {
            "ok": True,
            "rating": rating,
            "venue_id": vid,
            "venue_name": venue.get("name", ""),
            "feedback": {
                key: feedback[key] for key in (
                    "recent_count", "recent_low_count", "threshold", "window",
                    "already_blacklisted", "newly_blacklisted", "blacklisted", "reason",
                )
            },
            "graph_sync": sync,
            "preferences_unchanged": True,
            "safety_policy": "评分反馈不会放宽过敏原或忌口；只可能把窗口加入黑名单。",
            "source": "SQLite ratings + Semantica graph metadata write-back",
        }

    # ------------------------------------------------------------------
    # 历史
    # ------------------------------------------------------------------
    def history(self, limit: int = 20) -> Dict[str, Any]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit 必须是 1-100 的整数")
        rows = self.store.recommendation_history(limit=limit)
        compact = []
        for row in rows:
            recs = row.get("recommendations") or []
            compact.append({
                "id": row["id"],
                "created_at": row["created_at"],
                "query": row.get("query", ""),
                "dish_ids": [r.get("dish_id") for r in recs],
                "names": [r.get("name") for r in recs],
                "no_result": not bool(recs),
                "constraints": row.get("constraints"),
            })
        return {
            "ok": True,
            "recommendation_history": compact,
            "ratings": self.store.recent_ratings(limit=limit),
            "blacklist": self.store.blacklist(),
            "audit": self.store.audit_log(limit=limit),
            "source": "SQLite",
        }
