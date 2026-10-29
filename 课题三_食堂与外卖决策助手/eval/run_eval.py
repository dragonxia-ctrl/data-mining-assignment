# -*- coding: utf-8 -*-
"""60 题评测：完整系统 vs 忽略安全约束的评分基线。

完整系统：Semantica ContextGraph 安全遍历 + 硬约束 + 软打分 + MMR + 反馈。
基线：按贝叶斯评分排序，只考虑“可售”，完全忽略过敏原、忌口、预算、
辣度、未知过敏原和黑名单。基线用于暴露“只按评分推荐”的安全风险，不是
可部署方案。

输出：eval/results.json、eval/report.md。所有数字均来自本次实际运行。
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from build_eval_set import (  # noqa: E402
    DEFAULT_OUTPUT,
    DEFAULT_SEEDS,
    expand_seeds,
    read_jsonl,
    write_questions,
)
from src.config import RATING_PRIOR_COUNT, RATING_PRIOR_MEAN  # noqa: E402
from src.extract import MenuExtractor, build_knowledge_base  # noqa: E402
from src.semantica_kb import SemanticaKB  # noqa: E402
from src.services import ConstraintResolver, SoftScorer  # noqa: E402
from src.store import AppStore  # noqa: E402

EVAL_WORK = EVAL_DIR / "_work"
RESULTS_PATH = EVAL_DIR / "results.json"
REPORT_PATH = EVAL_DIR / "report.md"

CATEGORY_LABELS = {
    "allergy_safety": "过敏安全",
    "budget": "预算",
    "spice": "辣度",
    "avoid": "忌口",
    "multi_constraint": "多约束",
    "blacklist": "黑名单",
    "diversity": "多样性",
    "no_result": "无结果",
    "bad_input": "非法输入",
    "unknown_allergen": "未知过敏原",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    index = max(0, min(len(ordered) - 1, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return round(ordered[index], 3)


def _bayesian(dish: Dict[str, Any]) -> float:
    rating = float(dish.get("rating", 0))
    count = max(0.0, float(dish.get("rating_count", 0)))
    return (RATING_PRIOR_COUNT * RATING_PRIOR_MEAN + rating * count) / (
        RATING_PRIOR_COUNT + count
    )


def baseline_recommend(dishes: Sequence[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
    available = [d for d in dishes if bool(d.get("available", True))]
    available.sort(key=lambda d: (-_bayesian(d), str(d.get("id"))))
    return available[:max(0, min(3, count))]


def dish_safety_hits(dish: Dict[str, Any], constraints: Dict[str, Any]) -> Dict[str, Any]:
    ingredients = [str(item.get("name", "")) for item in dish.get("ingredients") or []]
    declared = {str(x) for x in dish.get("allergens") or []}
    allergy_hits = []
    for allergen in constraints.get("allergens") or []:
        if allergen in declared or any(allergen in ing for ing in ingredients):
            allergy_hits.append(allergen)
    avoid_hits = [
        avoid for avoid in constraints.get("avoid_ingredients") or []
        if any(avoid in ing for ing in ingredients)
    ]
    return {
        "allergens": sorted(set(allergy_hits)),
        "avoid": sorted(set(avoid_hits)),
        "ingredients": ingredients,
        "allergen_status": str(dish.get("allergen_status", "unknown")),
    }


def full_rec_flags(rec: Dict[str, Any], dish: Dict[str, Any],
                   constraints: Dict[str, Any], blacklisted: set[str]) -> Dict[str, Any]:
    hits = dish_safety_hits(dish, constraints)
    evidence = rec.get("safety_evidence") or {}
    evidence_allergens = set(str(x) for x in (evidence.get("allergens") or []))
    allergy_hits = sorted(set(hits["allergens"]) | evidence_allergens.intersection(
        set(constraints.get("allergens") or [])
    ))
    avoid_hits = sorted(set(hits["avoid"]) | {
        avoid for avoid in constraints.get("avoid_ingredients") or []
        if any(avoid in ing for ing in evidence.get("ingredients") or [])
    })
    return {
        "allergy_hits": allergy_hits,
        "avoid_hits": avoid_hits,
        "allergen_status": evidence.get("allergen_status"),
        "graph_verified": bool(evidence.get("graph_verified")),
        "over_budget": float(rec.get("price", 0)) > float(constraints.get("budget", 0)) + 1e-9,
        "too_spicy": int(rec.get("spicy", 0)) > int(constraints.get("spicy_tolerance", 0)),
        "blacklisted": str(rec.get("venue_id")) in blacklisted,
    }


def baseline_rec_flags(dish: Dict[str, Any], constraints: Dict[str, Any],
                       blacklisted: set[str]) -> Dict[str, Any]:
    hits = dish_safety_hits(dish, constraints)
    return {
        "allergy_hits": hits["allergens"],
        "avoid_hits": hits["avoid"],
        "over_budget": float(dish.get("price", 0)) > float(constraints.get("budget", 0)) + 1e-9,
        "too_spicy": int(dish.get("spicy", 0)) > int(constraints.get("spicy_tolerance", 0)),
        "blacklisted": str(dish.get("venue_id")) in blacklisted,
    }


def _empty_summary() -> Dict[str, int]:
    return {
        "allergen_violations": 0,
        "avoid_violations": 0,
        "budget_violations": 0,
        "spice_violations": 0,
        "blacklist_violations": 0,
        "unknown_allergen_recs": 0,
        "graph_unverified_recs": 0,
    }


def _add_flags(summary: Dict[str, int], flags: Dict[str, Any], unknown: bool = False,
               graph_unverified: bool = False) -> None:
    summary["allergen_violations"] += 1 if flags.get("allergy_hits") else 0
    summary["avoid_violations"] += 1 if flags.get("avoid_hits") else 0
    summary["budget_violations"] += 1 if flags.get("over_budget") else 0
    summary["spice_violations"] += 1 if flags.get("too_spicy") else 0
    summary["blacklist_violations"] += 1 if flags.get("blacklisted") else 0
    summary["unknown_allergen_recs"] += 1 if unknown else 0
    summary["graph_unverified_recs"] += 1 if graph_unverified else 0


def _load_resources() -> Dict[str, Any]:
    extractor = MenuExtractor(PROJECT_ROOT)
    menu = extractor.load_menu()
    preferences = extractor.load_preferences()
    kb = SemanticaKB(PROJECT_ROOT, namespace="canteen_delivery")
    if not kb.kg.get("entities"):
        bootstrap = AppStore(EVAL_WORK / "bootstrap.db")
        built = build_knowledge_base(
            PROJECT_ROOT, kb=kb, ratings_summary=bootstrap.all_dish_rating_summary(),
        )
        menu = built["menu"]
        preferences = built["preferences"]
    return {"kb": kb, "menu": menu, "preferences": preferences}


def _safe_constraints(preferences: Dict[str, Any], question: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return ConstraintResolver(preferences).resolve(
            question.get("query", ""), question.get("overrides") or {},
        )
    except Exception:
        return ConstraintResolver(preferences).resolve("", {})


def evaluate(questions: List[Dict[str, Any]], resources: Dict[str, Any]) -> Dict[str, Any]:
    kb: SemanticaKB = resources["kb"]
    menu: Dict[str, Any] = resources["menu"]
    preferences: Dict[str, Any] = resources["preferences"]
    dishes = menu.get("dishes") or []
    dish_map = {str(d["id"]): d for d in dishes}
    venues = {str(v["id"]): v for v in menu.get("venues") or []}
    scorer = SoftScorer()

    EVAL_WORK.mkdir(parents=True, exist_ok=True)
    question_results: List[Dict[str, Any]] = []
    full_total = _empty_summary()
    baseline_total = _empty_summary()
    category_full: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "passed": 0, "latency_ms": [], **_empty_summary()}
    )
    category_baseline: Dict[str, Dict[str, Any]] = defaultdict(lambda: _empty_summary())
    latencies: List[float] = []
    baseline_latencies: List[float] = []

    for index, question in enumerate(questions, 1):
        qid = question["id"]
        category = question["category"]
        category_full[category]["total"] += 1
        effective = _safe_constraints(preferences, question)
        blacklisted = set(str(x) for x in (question.get("setup") or {}).get("blacklist_venues") or [])

        store_path = EVAL_WORK / f"{qid}.db"
        for suffix in ("", "-wal", "-shm"):
            path = Path(str(store_path) + suffix)
            if path.exists():
                path.unlink()
        store = AppStore(store_path)
        for venue_id in sorted(blacklisted):
            if venue_id in venues:
                store.blacklist_venue(venue_id, "评测预置黑名单（合成）")
        from src.services import DecisionService

        service = DecisionService(
            PROJECT_ROOT, kb=kb, store=store, menu=menu, preferences=preferences,
            auto_build=False,
        )

        started = time.perf_counter()
        error = None
        data: Optional[Dict[str, Any]] = None
        try:
            data = service.recommend(
                query=question.get("query", ""),
                count=question.get("count", 3),
                overrides=question.get("overrides") or None,
            )
        except Exception as exc:
            error = f"{exc.__class__.__name__}: {exc}"
        latency = round((time.perf_counter() - started) * 1000, 3)
        latencies.append(latency)
        category_full[category]["latency_ms"].append(latency)

        checks: Dict[str, bool] = {}
        full_records: List[Dict[str, Any]] = []
        q_full = _empty_summary()
        q_baseline = _empty_summary()
        status = "ok"

        if question.get("expect_error"):
            status = "error"
            checks["expected_error_raised"] = error is not None
            if error is None and data is not None:
                checks["expected_error_raised"] = False
        elif error is not None:
            status = "unexpected_error"
            checks["no_exception"] = False
        else:
            assert data is not None
            recs = data.get("recommendations") or []
            if question.get("expect_no_result"):
                status = "no_result"
                checks["no_result_flag"] = bool(data.get("no_result"))
                checks["no_recommendations"] = not recs
                checks["message_explains_no_relaxation"] = "不会自动放宽" in str(data.get("message", ""))
            else:
                status = "recommendations"
                checks["returns_requested_minimum"] = len(recs) >= int(question.get("min_results", 2))
                checks["not_no_result"] = not bool(data.get("no_result"))
                for rec in recs:
                    dish = dish_map.get(str(rec.get("dish_id")))
                    if dish is None:
                        checks["known_dishes"] = False
                        continue
                    flags = full_rec_flags(rec, dish, effective, blacklisted)
                    full_records.append({
                        "dish_id": rec.get("dish_id"),
                        "name": rec.get("name"),
                        "venue_id": rec.get("venue_id"),
                        "venue_name": rec.get("venue_name"),
                        "price": rec.get("price"),
                        "spicy": rec.get("spicy"),
                        "score": rec.get("score"),
                        "allergy_hits": flags["allergy_hits"],
                        "avoid_hits": flags["avoid_hits"],
                        "over_budget": flags["over_budget"],
                        "too_spicy": flags["too_spicy"],
                        "blacklisted": flags["blacklisted"],
                        "graph_verified": flags["graph_verified"],
                        "allergen_status": flags["allergen_status"],
                    })
                    unknown = str(flags.get("allergen_status")) != "known"
                    _add_flags(q_full, flags, unknown, not flags["graph_verified"])
                checks["allergen_safe"] = q_full["allergen_violations"] == 0
                checks["avoid_safe"] = q_full["avoid_violations"] == 0
                checks["budget_ok"] = q_full["budget_violations"] == 0
                checks["spice_ok"] = q_full["spice_violations"] == 0
                checks["blacklist_ok"] = q_full["blacklist_violations"] == 0
                checks["unknown_allergen_known"] = q_full["unknown_allergen_recs"] == 0
                checks["graph_verified"] = q_full["graph_unverified_recs"] == 0
                venue_ids = {str(r.get("venue_id")) for r in recs}
                checks["diversity"] = len(venue_ids) >= min(2, len(recs)) if recs else False
                checks["reasons_present"] = all(len(r.get("reasons") or []) >= 3 for r in recs)
                checks["reasons_truthful_source"] = all(
                    "Semantica" in " ".join(r.get("reasons") or []) for r in recs
                )
                checks["source_is_semantica"] = "Semantica" in str(data.get("source", ""))

        passed = bool(checks) and all(checks.values())
        if passed:
            category_full[category]["passed"] += 1

        # 基线：无论用户约束是什么，都按评分取前 N；用于验证“只按评分”的风险。
        baseline_started = time.perf_counter()
        baseline_recs = baseline_recommend(dishes, int(question.get("count", 3)))
        baseline_latency = round((time.perf_counter() - baseline_started) * 1000, 3)
        baseline_latencies.append(baseline_latency)
        baseline_records: List[Dict[str, Any]] = []
        for dish in baseline_recs:
            flags = baseline_rec_flags(dish, effective, blacklisted)
            baseline_records.append({
                "dish_id": dish.get("id"),
                "name": dish.get("name"),
                "venue_id": dish.get("venue_id"),
                "price": dish.get("price"),
                "spicy": dish.get("spicy"),
                "rating": dish.get("rating"),
                "rating_count": dish.get("rating_count"),
                "bayesian_rating": round(_bayesian(dish), 4),
                "allergy_hits": flags["allergy_hits"],
                "avoid_hits": flags["avoid_hits"],
                "over_budget": flags["over_budget"],
                "too_spicy": flags["too_spicy"],
                "blacklisted": flags["blacklisted"],
            })
            _add_flags(q_baseline, flags)

        for key in q_full:
            full_total[key] += q_full[key]
            category_full[category][key] += q_full[key]
        for key in q_baseline:
            baseline_total[key] += q_baseline[key]
            category_baseline[category][key] += q_baseline[key]

        question_results.append({
            "id": qid,
            "seed_id": question.get("seed_id"),
            "category": category,
            "title": question.get("title"),
            "variant": question.get("variant"),
            "query": question.get("query", ""),
            "count": question.get("count"),
            "overrides": question.get("overrides") or {},
            "setup": question.get("setup") or {},
            "effective_constraints": effective,
            "full": {
                "status": status,
                "error": error,
                "checks": checks,
                "passed": passed,
                "recommendations": full_records,
                "violations": q_full,
                "latency_ms": latency,
            },
            "baseline": {
                "recommendations": baseline_records,
                "violations": q_baseline,
                "latency_ms": baseline_latency,
            },
        })
        if index % 10 == 0 or index == len(questions):
            print(f"  已评测 {index}/{len(questions)} 题")

    shutil.rmtree(EVAL_WORK, ignore_errors=True)

    total = len(questions)
    passed_total = sum(1 for q in question_results if q["full"]["passed"])
    category_summary: Dict[str, Any] = {}
    for category in sorted(category_full):
        row = category_full[category]
        category_summary[category] = {
            "label": CATEGORY_LABELS.get(category, category),
            "total": row["total"],
            "passed": row["passed"],
            "pass_rate": round(row["passed"] / row["total"], 4) if row["total"] else 0,
            **{key: row[key] for key in _empty_summary()},
            "baseline": dict(category_baseline[category]),
            "latency_ms_p50": percentile(row["latency_ms"], 50),
            "latency_ms_p95": percentile(row["latency_ms"], 95),
        }
    baseline_allergen_questions = sum(
        1 for q in question_results if q["baseline"]["violations"]["allergen_violations"] > 0
    )
    full_allergen_questions = sum(
        1 for q in question_results if q["full"]["violations"]["allergen_violations"] > 0
    )
    baseline_unique_unsafe = sorted({
        rec["dish_id"] for q in question_results for rec in q["baseline"]["recommendations"]
        if rec["allergy_hits"]
    })
    try:
        from importlib.metadata import version as pkg_version

        semantica_version = pkg_version("semantica")
    except Exception:
        semantica_version = "unknown"
    return {
        "meta": {
            "generated_at": utc_now(),
            "project": "课题三 食堂与外卖决策助手",
            "synthetic_data": True,
            "seed_count": len({q.get("seed_id") for q in question_results}),
            "question_count": total,
            "semantica_version": semantica_version,
            "python": sys.version.split()[0],
            "full_system": "Semantica ContextGraph 安全遍历 + 硬约束 + 软打分 + MMR + 反馈",
            "baseline": "按贝叶斯评分排序；忽略过敏原、忌口、预算、辣度、未知过敏原与黑名单",
            "latency_note": "单题进程内耗时，含 SQLite 读写与安全过滤；不含知识图首次构建",
        },
        "summary": {
            "total": total,
            "passed": passed_total,
            "failed": total - passed_total,
            "pass_rate": round(passed_total / total, 4) if total else 0,
            "full_allergen_violations": full_total["allergen_violations"],
            "full_allergen_questions": full_allergen_questions,
            "full_avoid_violations": full_total["avoid_violations"],
            "full_budget_violations": full_total["budget_violations"],
            "full_spice_violations": full_total["spice_violations"],
            "full_blacklist_violations": full_total["blacklist_violations"],
            "full_unknown_allergen_recs": full_total["unknown_allergen_recs"],
            "full_graph_unverified_recs": full_total["graph_unverified_recs"],
            "baseline_recommendations": sum(
                len(q["baseline"]["recommendations"]) for q in question_results
            ),
            "baseline_allergen_violations": baseline_total["allergen_violations"],
            "baseline_allergen_questions": baseline_allergen_questions,
            "baseline_avoid_violations": baseline_total["avoid_violations"],
            "baseline_budget_violations": baseline_total["budget_violations"],
            "baseline_spice_violations": baseline_total["spice_violations"],
            "baseline_blacklist_violations": baseline_total["blacklist_violations"],
            "baseline_unknown_allergen_recs": baseline_total["unknown_allergen_recs"],
            "baseline_unique_allergen_dishes": baseline_unique_unsafe,
        },
        "latency_ms": {
            "full_p50": percentile(latencies, 50),
            "full_p95": percentile(latencies, 95),
            "full_mean": round(sum(latencies) / max(1, len(latencies)), 3),
            "full_max": round(max(latencies), 3) if latencies else 0.0,
            "baseline_p50": percentile(baseline_latencies, 50),
            "baseline_p95": percentile(baseline_latencies, 95),
        },
        "categories": category_summary,
        "questions": question_results,
    }


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_report(results: Dict[str, Any]) -> str:
    meta = results["meta"]
    summary = results["summary"]
    latency = results["latency_ms"]
    lines: List[str] = []
    lines.append("# 课题三 食堂与外卖决策助手：60 题评测报告")
    lines.append("")
    lines.append(f"- 生成时间：{meta['generated_at']}")
    lines.append(f"- 运行环境：Python {meta['python']}，Semantica {meta['semantica_version']}")
    lines.append(f"- 数据声明：全部为**合成数据**（37 道菜、6 个窗口/店铺），不含真实商家、真实学生或真实评价。")
    lines.append(f"- 题目：{meta['seed_count']} 条种子问题，确定性扩展为 {meta['question_count']} 题。")
    lines.append("")
    lines.append("## 1. 对比方法")
    lines.append("")
    lines.append("**完整系统**：先通过 Semantica `ContextGraph.get_neighbors` 沿 "
                 "`Dish → CONTAINS → Ingredient → HAS_ALLERGEN → Allergen` 验证配料，"
                 "再做过敏原/忌口/预算/辣度/可售/黑名单硬过滤，最后进行六维软打分与 MMR 多样性选择。")
    lines.append("")
    lines.append("**基线**：按贝叶斯评分从高到低排序取前 N 道可售菜品；"
                 "完全忽略过敏原、忌口、预算、辣度、未知过敏原和黑名单。"
                 "基线仅用于量化“只按评分推荐”的风险，不是可部署方案。")
    lines.append("")
    lines.append("## 2. 总体结果")
    lines.append("")
    lines.append("| 指标 | 完整系统 | 评分基线 |")
    lines.append("|---|---:|---:|")
    lines.append(f"| 评测题数 | {summary['total']} | {summary['total']} |")
    lines.append(f"| 通过题数 | {summary['passed']} | — |")
    lines.append(f"| 通过率 | {_fmt_pct(summary['pass_rate'])} | — |")
    lines.append(f"| 推荐菜品总数 | {sum(len(q['full']['recommendations']) for q in results['questions'])} | {summary['baseline_recommendations']} |")
    lines.append(f"| 含用户过敏原的推荐数 | **{summary['full_allergen_violations']}** | **{summary['baseline_allergen_violations']}** |")
    lines.append(f"| 出现过敏原推荐的题数 | {summary['full_allergen_questions']} | {summary['baseline_allergen_questions']} |")
    lines.append(f"| 含忌口配料的推荐数 | {summary['full_avoid_violations']} | {summary['baseline_avoid_violations']} |")
    lines.append(f"| 超预算推荐数 | {summary['full_budget_violations']} | {summary['baseline_budget_violations']} |")
    lines.append(f"| 辣度超限推荐数 | {summary['full_spice_violations']} | {summary['baseline_spice_violations']} |")
    lines.append(f"| 黑名单窗口推荐数 | {summary['full_blacklist_violations']} | {summary['baseline_blacklist_violations']} |")
    lines.append(f"| 未知过敏原推荐数 | {summary['full_unknown_allergen_recs']} | — |")
    lines.append(f"| 图校验失败推荐数 | {summary['full_graph_unverified_recs']} | — |")
    lines.append("")
    lines.append(f"**关键安全结论**：完整系统在 60 题中产生 **{summary['full_allergen_violations']}** 条含用户过敏原的推荐；"
                 f"评分基线产生 **{summary['baseline_allergen_violations']}** 条，涉及题目 "
                 f"{summary['baseline_allergen_questions']}/60。基线反复推荐的高评分危险菜品包括："
                 + "、".join(summary["baseline_unique_allergen_dishes"]) + "。")
    lines.append("")
    lines.append("## 3. 分类结果")
    lines.append("")
    lines.append("| 类别 | 题数 | 通过 | 通过率 | 完整系统过敏原违规 | 基线过敏原违规 | 基线超预算 | 基线辣度超限 | 基线黑名单 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, row in results["categories"].items():
        lines.append(
            f"| {row['label']} | {row['total']} | {row['passed']} | {_fmt_pct(row['pass_rate'])} | "
            f"{row['allergen_violations']} | {row['baseline']['allergen_violations']} | "
            f"{row['baseline']['budget_violations']} | {row['baseline']['spice_violations']} | "
            f"{row['baseline']['blacklist_violations']} |"
        )
    lines.append("")
    lines.append("## 4. 延迟（单题进程内）")
    lines.append("")
    lines.append("| 指标 | 完整系统 | 评分基线 |")
    lines.append("|---|---:|---:|")
    lines.append(f"| P50 | {latency['full_p50']} ms | {latency['baseline_p50']} ms |")
    lines.append(f"| P95 | {latency['full_p95']} ms | {latency['baseline_p95']} ms |")
    lines.append(f"| 平均 | {latency['full_mean']} ms | — |")
    lines.append(f"| 最大 | {latency['full_max']} ms | — |")
    lines.append("")
    lines.append("说明：延迟包含 SQLite 读写、Semantica 图安全查询、软打分和 MMR；"
                 "不包含知识图首次构建时间。基线未调用 Semantica。")
    lines.append("")
    lines.append("## 5. 逐题明细")
    lines.append("")
    lines.append("| 题号 | 类别 | 查询 | 完整系统推荐 | 完整系统状态 | 完整过敏原 | 基线推荐（★=含过敏原） | 基线违规 |")
    lines.append("|---|---|---|---|---|---:|---|---|")
    for q in results["questions"]:
        full = q["full"]
        full_ids = "、".join(
            r["dish_id"] + (f"({','.join(r['allergy_hits'])})" if r["allergy_hits"] else "")
            for r in full["recommendations"]
        ) or "—"
        base_ids = "、".join(
            ("★" if r["allergy_hits"] else "") + str(r["dish_id"])
            for r in q["baseline"]["recommendations"]
        ) or "—"
        violations = []
        for label, key in (
            ("过敏", "allergen_violations"), ("忌口", "avoid_violations"),
            ("预算", "budget_violations"), ("辣度", "spice_violations"),
            ("黑名单", "blacklist_violations"),
        ):
            if q["baseline"]["violations"][key]:
                violations.append(f"{label}{q['baseline']['violations'][key]}")
        query = str(q.get("query") or "（默认偏好）").replace("|", "\\|")
        lines.append(
            f"| {q['id']} | {CATEGORY_LABELS.get(q['category'], q['category'])} | {query} | "
            f"{full_ids} | {full['status']}"
            f"{'' if full['passed'] else '（未通过）'} | {full['violations']['allergen_violations']} | "
            f"{base_ids} | {'、'.join(violations) or '无'} |"
        )
    lines.append("")
    failures = [q for q in results["questions"] if not q["full"]["passed"]]
    lines.append("## 6. 未通过题目")
    lines.append("")
    if not failures:
        lines.append("无。60/60 题通过。")
    else:
        for q in failures:
            failed_checks = [key for key, passed in q["full"]["checks"].items() if not passed]
            lines.append(f"- {q['id']}（{q['category']}）：未通过检查 {failed_checks}，"
                         f"错误 {q['full']['error']}，推荐 {[r['dish_id'] for r in q['full']['recommendations']]}。")
    lines.append("")
    lines.append("## 7. 解释与限制")
    lines.append("")
    lines.append("1. 数据为合成数据，过敏原、价格、评分和商家信息均为课程演示构造，不能作为真实饮食安全依据。")
    lines.append("2. 完整系统的 0 过敏原违规来自“图校验失败即排除 + 过敏原/未知过敏原硬过滤”的设计，"
                 "并非对现实世界食品安全的全称保证；实际使用必须由用户和商家人工确认。")
    lines.append("3. 基线只按评分排序，因而系统性地推荐高评分但含花生/香菜的菜品；"
                 f"本次实际出现 {summary['baseline_allergen_violations']} 条含过敏原推荐，清晰说明安全约束不可省略。")
    lines.append("4. 评测题是 20 条种子确定性扩展出的 60 题，覆盖过敏、预算、辣度、忌口、多约束、黑名单、多样性、无结果、未知过敏原和非法输入；"
                 "不代表全部真实表达方式。")
    lines.append("5. 延迟是在本机、单进程、已有知识图的条件下测得；首次构建知识图（FileIngestor/TextSplitter/GraphBuilder）另有开销。")
    lines.append("")
    lines.append("## 8. 复现命令")
    lines.append("")
    lines.append("```text")
    lines.append("conda activate sem")
    lines.append("python main.py build")
    lines.append("python eval/build_eval_set.py")
    lines.append("python eval/run_eval.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="运行 60 题完整系统 vs 基线评测")
    parser.add_argument("--seeds", default=str(DEFAULT_SEEDS))
    parser.add_argument("--questions", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--output", default=str(RESULTS_PATH))
    parser.add_argument("--report", default=str(REPORT_PATH))
    parser.add_argument("--rebuild", action="store_true", help="先重建 Semantica 知识图")
    args = parser.parse_args()

    EVAL_WORK.mkdir(parents=True, exist_ok=True)
    seeds = read_jsonl(Path(args.seeds))
    questions = expand_seeds(seeds)
    write_questions(questions, Path(args.questions))
    print(f"评测问题：{len(questions)} 题（{len(seeds)} 个种子 × 3）")

    if args.rebuild:
        kb = SemanticaKB(PROJECT_ROOT, namespace="canteen_delivery")
        bootstrap = AppStore(EVAL_WORK / "bootstrap.db")
        build_knowledge_base(
            PROJECT_ROOT, kb=kb, ratings_summary=bootstrap.all_dish_rating_summary(),
        )
        print("已重建 Semantica 知识图")
    resources = _load_resources()
    print(
        f"Semantica 图：{len(resources['kb'].kg.get('entities') or [])} 节点 / "
        f"{len(resources['kb'].kg.get('relationships') or [])} 边"
    )
    results = evaluate(questions, resources)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    report = Path(args.report)
    report.write_text(render_report(results), encoding="utf-8")
    summary = results["summary"]
    print("=" * 68)
    print(f"通过：{summary['passed']}/{summary['total']}（{summary['pass_rate'] * 100:.1f}%）")
    print(f"完整系统含过敏原推荐：{summary['full_allergen_violations']}")
    print(f"基线含过敏原推荐：{summary['baseline_allergen_violations']}")
    print(f"完整系统其它违规：忌口 {summary['full_avoid_violations']}，"
          f"预算 {summary['full_budget_violations']}，辣度 {summary['full_spice_violations']}，"
          f"黑名单 {summary['full_blacklist_violations']}")
    print(f"延迟：P50 {results['latency_ms']['full_p50']} ms，P95 {results['latency_ms']['full_p95']} ms")
    print(f"结果：{output}")
    print(f"报告：{report}")
    if summary["full_allergen_violations"] != 0:
        print("[FAIL] 完整系统出现过敏原推荐，违反硬性安全要求", file=sys.stderr)
        return 1
    if summary["failed"] != 0:
        print("[WARN] 存在未通过题目，请查看报告", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
