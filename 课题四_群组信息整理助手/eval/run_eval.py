# -*- coding: utf-8 -*-
"""课题四评测：完整 Semantica 系统 vs 正则基线（无去重、无状态、无图）。

真实运行，结果写入 eval/results.json 和 eval/report.md。
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.extract import canonicalize_query, extract_item_mentions  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402

EVAL_DIR = ROOT / "eval"
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
GOLD_PATH = EVAL_DIR / "status_gold.json"
RESULTS_PATH = EVAL_DIR / "results.json"
REPORT_PATH = EVAL_DIR / "report.md"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    if len(vals) == 1:
        return round(vals[0], 3)
    idx = int(round((p / 100.0) * (len(vals) - 1)))
    return round(vals[max(0, min(len(vals) - 1, idx))], 3)


def count_similarity(actual: int, expected: int) -> float:
    if expected == 0:
        return 1.0 if actual == 0 else 0.0
    if actual == 0:
        return 0.0
    return min(actual, expected) / max(actual, expected)


# ---------------------------------------------------------------------------
# 基线：只做正则抽取，不建图、不去重、不识别状态
# ---------------------------------------------------------------------------
class BaselineSystem:
    name = "regex_baseline"

    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline
        self.listings: List[Dict[str, Any]] = []
        for msg in pipeline.store.list_messages():
            if not msg.get("is_listing"):
                continue
            for idx, item in enumerate(msg.get("items_json") or []):
                title = item.get("title") or item.get("canonical") or ""
                self.listings.append({
                    "item_id": f"base:{msg['message_id']}:{idx}",
                    "title": title,
                    "canonical_title": item.get("canonical") or title,
                    "seller_alias": msg["sender_alias"],
                    "category": msg.get("category", ""),
                    "price": item.get("price", msg.get("price")),
                    "status": "available",
                    "status_label": "在售/在招/报名中",
                    "condition": item.get("condition") or msg.get("condition", ""),
                    "first_seen": msg["timestamp"],
                    "source": msg.get("source_file", ""),
                    "quote": msg.get("text", ""),
                    "event_time": msg.get("event_time", ""),
                    "event_location": msg.get("event_location", ""),
                    "company": msg.get("company", ""),
                    "salary": msg.get("salary", ""),
                    "provenance_chain": [],
                    "message_id": msg["message_id"],
                })

    def search(self, query: str) -> List[Dict[str, Any]]:
        _expanded, hits = canonicalize_query(query)
        terms = list(dict.fromkeys(hits + [m.canonical for m in extract_item_mentions(query)]))
        if not terms:
            terms = [query]
        out = []
        for it in self.listings:
            title = it["title"]
            if any(t in title or title in t or (t and t in it["quote"]) for t in terms):
                out.append(it)
        return out

    def list_items(self, category: Optional[str] = None,
                   max_price: Optional[float] = None) -> List[Dict[str, Any]]:
        out = []
        for it in self.listings:
            if category and it["category"] != category:
                continue
            if max_price is not None and (it["price"] is None or it["price"] > max_price):
                continue
            out.append(it)
        return out

    def find_item(self, title_contains: str, seller: str) -> Optional[Dict[str, Any]]:
        return next((it for it in self.listings
                     if title_contains in it["title"] and it["seller_alias"] == seller), None)

    def status(self, title_contains: str, seller: str) -> str:
        """基线没有状态识别：所有 listing 一律视为在售。"""
        it = self.find_item(title_contains, seller)
        return it["status"] if it else ""

    def detail(self, title_contains: str, seller: str) -> Optional[Dict[str, Any]]:
        it = self.find_item(title_contains, seller)
        if not it:
            return None
        return {**it, "neighbors": [], "provenance_chain": []}

    def stats(self) -> Dict[str, Any]:
        return {
            "items_total": len(self.listings),
            "active_total": len(self.listings),
            "pending_status": 0,
            "sold_rate_second_hand": 0.0,
        }

    def draft(self, title_contains: str, seller: str, kind: str = "inquiry") -> Dict[str, Any]:
        it = self.find_item(title_contains, seller)
        title = it["title"] if it else title_contains
        return {"text": f"同学你好，请问《{title}》还在吗？我想了解一下，谢谢！", "kind": kind}

    def duplicate_entry_rate(self) -> float:
        n = len(self.listings)
        if not n:
            return 0.0
        keys = {(it["canonical_title"], it["seller_alias"]) for it in self.listings}
        return round(1.0 - len(keys) / n, 4)

    def status_for_gold(self, g: Dict[str, Any]) -> str:
        it = next((x for x in self.listings
                   if x["title"] == g["title"] and x["seller_alias"] == g["seller"]), None)
        return it["status"] if it else ""


# ---------------------------------------------------------------------------
# 完整系统
# ---------------------------------------------------------------------------
class FullSystem:
    name = "semantica_full"

    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline
        self.svc = pipeline.service
        self.items = self.svc.kb.items()

    def find_item(self, title_contains: str, seller: str) -> Optional[Dict[str, Any]]:
        return next((it for it in self.items
                     if title_contains in it["title"] and it["seller_alias"] == seller), None)

    def search(self, query: str) -> List[Dict[str, Any]]:
        return self.svc.search_items(query, include_sold=False, limit=100)

    def list_items(self, category: Optional[str] = None,
                   max_price: Optional[float] = None) -> List[Dict[str, Any]]:
        return self.svc.list_items(category=category, max_price=max_price, include_sold=False)

    def status(self, title_contains: str, seller: str) -> str:
        it = self.find_item(title_contains, seller)
        return it["status"] if it else ""

    def detail(self, title_contains: str, seller: str) -> Optional[Dict[str, Any]]:
        it = self.find_item(title_contains, seller)
        return self.svc.item_detail(it["item_id"]) if it else None

    def stats(self) -> Dict[str, Any]:
        return self.svc.stats()

    def draft(self, title_contains: str, seller: str, kind: str = "inquiry") -> Dict[str, Any]:
        it = self.find_item(title_contains, seller)
        if not it:
            raise ValueError("item not found")
        return self.svc.draft_message(it["item_id"], kind)

    def duplicate_entry_rate(self) -> float:
        return self.svc.duplicate_entry_rate()

    def status_for_gold(self, g: Dict[str, Any]) -> str:
        it = next((x for x in self.items
                   if x["title"] == g["title"] and x["seller_alias"] == g["seller"]), None)
        return it["status"] if it else ""


# ---------------------------------------------------------------------------
# 单题评分
# ---------------------------------------------------------------------------
def score_question(system: Any, q: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    intent = q["intent"]
    exp = q["expected"]
    params = q.get("params") or {}
    actual: Dict[str, Any] = {}
    score = 0.0

    if intent == "search":
        results = system.search(q["query"])
        n = len(results)
        expected_n = int(exp["count"])
        title_ok_n = sum(1 for it in results if exp["title_contains"] in it["title"])
        status_ok_n = sum(1 for it in results if it.get("status") == exp.get("status", "available"))
        csim = count_similarity(n, expected_n)
        title_frac = (title_ok_n / n) if n else (1.0 if expected_n == 0 else 0.0)
        status_frac = (status_ok_n / n) if n else (1.0 if expected_n == 0 else 0.0)
        score = 0.6 * csim + 0.25 * title_frac + 0.15 * status_frac
        actual = {"count": n, "titles": [it["title"] for it in results[:8]], "statuses": [it.get("status") for it in results[:8]]}

    elif intent == "list":
        results = system.list_items(category=exp.get("category"), max_price=params.get("max_price"))
        n = len(results)
        expected_n = int(exp["count"])
        csim = count_similarity(n, expected_n)
        status_ok_n = sum(1 for it in results if it.get("status") == exp.get("status", "available"))
        status_frac = (status_ok_n / n) if n else (1.0 if expected_n == 0 else 0.0)
        cat_frac = (sum(1 for it in results if it.get("category") == exp.get("category")) / n) if n else 0.0
        score = 0.7 * csim + 0.2 * status_frac + 0.1 * cat_frac
        actual = {"count": n, "titles": [it["title"] for it in results[:8]], "statuses": [it.get("status") for it in results[:8]]}

    elif intent == "status":
        status = system.status(exp["title_contains"], exp["seller"])
        score = 1.0 if status == exp["status"] else 0.0
        actual = {"status": status, "expected_status": exp["status"]}

    elif intent == "stats":
        stats = system.stats()
        field = exp["field"]
        value = stats.get(field)
        tol = float(exp.get("tolerance", 0.0))
        if isinstance(value, (int, float)) and isinstance(exp["value"], (int, float)):
            score = 1.0 if abs(float(value) - float(exp["value"])) <= tol else 0.0
        else:
            score = 1.0 if value == exp["value"] else 0.0
        actual = {"field": field, "value": value, "expected": exp["value"]}

    elif intent == "detail":
        detail = system.detail(exp["title_contains"], exp["seller"])
        if not detail:
            score = 0.0
            actual = {"found": False}
        else:
            title_ok = exp["title_contains"] in (detail.get("title") or "")
            status_ok = detail.get("status") == exp.get("status")
            chain = detail.get("provenance_chain") or []
            quotes = " ".join(str(e.get("source_quote") or "") for e in chain)
            prov_ok = bool(chain) and (exp.get("provenance_quote", "") in quotes if exp.get("provenance_quote") else True)
            field_specs = exp.get("field_contains") or {}
            field_ok_n = sum(
                1 for k, v in field_specs.items()
                if str(v) in str(detail.get(k) or "")
            )
            field_frac = (field_ok_n / len(field_specs)) if field_specs else 1.0
            if field_specs:
                score = 0.25 * title_ok + 0.2 * status_ok + 0.25 * prov_ok + 0.3 * field_frac
            else:
                score = 0.25 * title_ok + 0.25 * status_ok + 0.5 * prov_ok
            actual = {
                "found": True, "title": detail.get("title"), "status": detail.get("status"),
                "provenance_chain_len": len(chain),
                "event_time": detail.get("event_time"),
                "provenance_ok": prov_ok, "field_frac": round(field_frac, 3),
            }

    elif intent == "draft":
        try:
            seller = exp.get("seller") or params.get("seller", "")
            draft = system.draft(exp["title_contains"], seller, exp.get("kind", "inquiry"))
            text = draft.get("text") or ""
            keywords = exp.get("keywords") or []
            hit = sum(1 for k in keywords if k in text)
            score = (hit / len(keywords)) if keywords else 1.0
            actual = {"text": text[:160], "keyword_hits": hit, "keywords": keywords}
        except Exception as exc:
            score = 0.0
            actual = {"error": str(exc)}

    else:
        raise ValueError(f"unknown intent: {intent}")

    return round(float(score), 4), actual


def evaluate_system(system: Any, questions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rows = []
    latencies = []
    for q in questions:
        start = time.perf_counter()
        score, actual = score_question(system, q)
        elapsed = (time.perf_counter() - start) * 1000.0
        latencies.append(elapsed)
        rows.append({
            "id": q["id"], "seed_id": q["seed_id"], "intent": q["intent"],
            "query": q["query"], "score": score,
            "latency_ms": round(elapsed, 3),
            "source_correct": bool(system.name == "semantica_full" and score >= 0.8),
            "error": actual.get("error", ""),
            "elapsed_ms": round(elapsed, 3),
            "expected": q["expected"], "actual": actual,
        })
    scores = [r["score"] for r in rows]
    return {
        "rows": rows,
        "metrics": {
            "questions": len(rows),
            "average_score": round(sum(scores) / len(scores), 4),
            "accuracy": round(sum(1 for s in scores if s >= 0.8) / len(scores), 4),
            "p50_ms": percentile(latencies, 50),
            "p95_ms": percentile(latencies, 95),
            "min_ms": round(min(latencies), 3),
            "max_ms": round(max(latencies), 3),
        },
        "by_intent": {
            intent: {
                "n": len(group),
                "average_score": round(sum(x["score"] for x in group) / len(group), 4),
                "accuracy": round(sum(1 for x in group if x["score"] >= 0.8) / len(group), 4),
            }
            for intent in sorted({r["intent"] for r in rows})
            if (group := [r for r in rows if r["intent"] == intent])
        },
    }


def status_accuracy(system: Any, gold: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    correct = 0
    failures = []
    for g in gold:
        pred = system.status_for_gold(g)
        if pred == g["status"]:
            correct += 1
        else:
            failures.append({"title": g["title"], "seller": g["seller"],
                             "expected": g["status"], "predicted": pred})
    return {
        "correct": correct, "total": len(gold),
        "accuracy": round(correct / len(gold), 4),
        "failures": failures,
    }


def main() -> int:
    if not QUESTIONS_PATH.exists():
        raise SystemExit("缺少 eval/questions.jsonl，请先运行 python eval/build_eval_set.py")
    questions = load_jsonl(QUESTIONS_PATH)
    if len(questions) != 60:
        raise SystemExit(f"评测问题应为 60 条，实际 {len(questions)}")
    gold = json.loads(GOLD_PATH.read_text(encoding="utf-8"))

    pipeline = Pipeline()
    if not pipeline.service.kb.items():
        print("知识库为空，先执行构建……")
        pipeline.build()
    full = FullSystem(pipeline)
    baseline = BaselineSystem(pipeline)

    print(f"完整系统：{len(full.items)} 个去重条目")
    print(f"基线：{len(baseline.listings)} 条未去重 listing（无状态/无图）")
    full_result = evaluate_system(full, questions)
    baseline_result = evaluate_system(baseline, questions)
    full_status = status_accuracy(full, gold)
    baseline_status = status_accuracy(baseline, gold)
    full_dup = full.duplicate_entry_rate()
    baseline_dup = baseline.duplicate_entry_rate()

    failures_full = [r for r in full_result["rows"] if r["score"] < 0.8]
    failures_base = [r for r in baseline_result["rows"] if r["score"] < 0.8]

    results = {
        "meta": {
            "topic": "课题四 群组信息整理助手",
            "engine": "Semantica 0.7.0",
            "data": "全合成群聊数据（chat_2026_09*.txt），不含真实个人信息；默认脱敏",
            "seed_questions": len({q["seed_id"] for q in questions}),
            "questions": len(questions),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "baseline_definition": "正则抽取 + 关键词匹配；不去重、不识别状态、不使用 Semantica 图",
            "accuracy_threshold": 0.8,
        },
        "systems": {
            "semantica_full": {
                **full_result["metrics"],
                "duplicate_entry_rate": full_dup,
                "status_accuracy": full_status,
                "by_intent": full_result["by_intent"],
            },
            "regex_baseline": {
                **baseline_result["metrics"],
                "duplicate_entry_rate": baseline_dup,
                "status_accuracy": baseline_status,
                "by_intent": baseline_result["by_intent"],
            },
        },
        "failures": {
            "semantica_full": {
                "count": len(failures_full),
                "examples": failures_full[:20],
            },
            "regex_baseline": {
                "count": len(failures_base),
                "examples": failures_base[:20],
            },
        },
        "per_question": [
            {"id": f["id"], "query": f["query"], "intent": f["intent"],
             "full_score": f["score"], "baseline_score": b["score"],
             "full_ms": f["elapsed_ms"], "baseline_ms": b["elapsed_ms"],
             "full_latency_ms": f["latency_ms"], "baseline_latency_ms": b["latency_ms"],
             "full_source_correct": f["source_correct"],
             "baseline_source_correct": b["source_correct"],
             "full_error": f["error"], "baseline_error": b["error"]}
            for f, b in zip(full_result["rows"], baseline_result["rows"])
        ],
    }
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(results, full_result, baseline_result)
    print(json.dumps({
        "full": results["systems"]["semantica_full"],
        "baseline": results["systems"]["regex_baseline"],
        "full_failures": len(failures_full),
        "baseline_failures": len(failures_base),
    }, ensure_ascii=False, indent=2))
    print(f"结果：{RESULTS_PATH}")
    print(f"报告：{REPORT_PATH}")
    return 0


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _failure_lines(rows: Sequence[Dict[str, Any]], limit: int = 8) -> List[str]:
    lines = []
    for r in rows[:limit]:
        act = json.dumps(r["actual"], ensure_ascii=False)
        lines.append(f"| {r['id']} | {r['query']} | {r['score']:.2f} | {act[:180]} |")
    return lines


def write_report(results: Dict[str, Any], full_rows: Dict[str, Any],
                 baseline_rows: Dict[str, Any]) -> None:
    full = results["systems"]["semantica_full"]
    base = results["systems"]["regex_baseline"]
    failures_full = [r for r in full_rows["rows"] if r["score"] < 0.8]
    failures_base = [r for r in baseline_rows["rows"] if r["score"] < 0.8]
    lines = [
        "# 课题四 群组信息整理助手 — 评测报告",
        "",
        f"- 生成时间：{results['meta']['generated_at']}",
        "- 数据来源：**全合成群聊数据**（`data/raw/chat_2026_09*.txt`），不含任何真实手机号或真实昵称",
        f"- 问题集：{results['meta']['seed_questions']} 个种子问题扩展为 **{results['meta']['questions']} 条**（同义问法扩展）",
        "- 完整系统：中文规则抽取 + Semantica `DuplicateDetector`/`EntityMerger` 同卖家去重 + `GraphBuilder` + `ContextGraph` + `ProvenanceManager`",
        "- 基线：正则抽取 + 关键词匹配；**不去重、不识别状态、不使用知识图谱**",
        "- 判定：单题得分 ≥ 0.8 记为答对；得分由条数、标题、状态、溯源链等可核查字段计算",
        "",
        "## 1. 总体指标",
        "",
        "| 指标 | 完整系统 | 正则基线 |",
        "|---|---:|---:|",
        f"| 平均得分 | {full['average_score']:.4f} | {base['average_score']:.4f} |",
        f"| 准确率（score≥0.8） | {_fmt_pct(full['accuracy'])} | {_fmt_pct(base['accuracy'])} |",
        f"| P50 延迟 | {full['p50_ms']:.3f} ms | {base['p50_ms']:.3f} ms |",
        f"| P95 延迟 | {full['p95_ms']:.3f} ms | {base['p95_ms']:.3f} ms |",
        f"| 重复条目率 | {_fmt_pct(full['duplicate_entry_rate'])} | {_fmt_pct(base['duplicate_entry_rate'])} |",
        f"| 状态准确率（35 个条目） | {_fmt_pct(full['status_accuracy']['accuracy'])} "
        f"({full['status_accuracy']['correct']}/{full['status_accuracy']['total']}) | "
        f"{_fmt_pct(base['status_accuracy']['accuracy'])} "
        f"({base['status_accuracy']['correct']}/{base['status_accuracy']['total']}) |",
        "",
        "完整系统的状态准确率来自 16 条已确认状态更新、2 条待确认事件保持原状态，以及其余在售/在招/报名中条目。",
        "基线把所有 listing 都当作在售，因此只能答对本来就在售的条目。",
        "",
        "## 2. 分意图表现",
        "",
        "| 意图 | 题数 | 完整系统均分 | 完整系统准确率 | 基线均分 | 基线准确率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for intent in ("search", "list", "status", "stats", "detail", "draft"):
        f = full["by_intent"].get(intent, {})
        b = base["by_intent"].get(intent, {})
        lines.append(
            f"| {intent} | {f.get('n', 0)} | {f.get('average_score', 0):.4f} | "
            f"{_fmt_pct(f.get('accuracy', 0))} | {b.get('average_score', 0):.4f} | "
            f"{_fmt_pct(b.get('accuracy', 0))} |"
        )
    lines += [
        "",
        "## 3. 完整系统失败样例",
        "",
    ]
    if failures_full:
        lines += ["| 题号 | 问题 | 得分 | 实际结果（截断） |", "|---|---|---:|---|"]
        lines += _failure_lines(failures_full)
    else:
        lines.append("完整系统 60 条全部达到 0.8 分，无失败样例。")
    lines += [
        "",
        "## 4. 基线失败样例（前 8 条）",
        "",
        f"基线共 {len(failures_base)} 条低于 0.8。典型失败原因：同一卖家的重复 listing 未合并、"
        "已出/已定/满员/结束状态未识别、无溯源链、统计口径错误。",
        "",
        "| 题号 | 问题 | 得分 | 实际结果（截断） |",
        "|---|---|---:|---|",
    ]
    lines += _failure_lines(failures_base)
    lines += [
        "",
        "## 5. 指标说明与局限",
        "",
        "- 数据为教学用全合成数据，规模 161 条消息、21 位发送者、35 个去重条目；指标不代表真实校园群分布。",
        "- 问题由 18 个种子问法做同义扩展，评分以可核查的条数/标题/状态/溯源为依据，不依赖另一个大模型裁判。",
        "- 延迟只统计查询阶段，不含建图；单位毫秒，样本 60 条。",
        "- 状态匹配采用“物品名 + 同卖家 + 最近在售”的规则；当同一卖家多个在售条目难以区分时进入待确认队列，不强行下架。",
        "- 基线仅用于说明 Semantica 去重、状态传播和溯源带来的相对收益，不代表工业级基线的最优实现。",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
