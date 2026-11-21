# -*- coding: utf-8 -*-
"""60 题评测：完整系统（Agent + Semantica 图 + 求解器 + 自校验）vs 基线。

输出：
- eval/results.json：逐题记录、汇总、失败案例
- eval/per_question.csv：逐题分数表
- docs/实验评测记录.md：可提交的实验评测记录（自动生成）
- logs/eval_console.txt：控制台摘要

三套同题系统：
1. 完整系统：Agent + Semantica 图 + 混合检索 + 跨公式求解器 + 安全求值 + 自校验；
2. 朴素基线：关键词选公式、数字按出现顺序硬填、缺参数用 1；
3. 检索基线：只返回公式与页码，不计算。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from src.agent import Agent  # noqa: E402
from src.calc import evaluate_expression, format_number  # noqa: E402
from src.extract import load_formulas  # noqa: E402
from src.jsonutil import dumps as json_dumps  # noqa: E402
from src.services import AssistantService  # noqa: E402
from src.session import Session  # noqa: E402
from src.units import normalize_unit  # noqa: E402
from tools.common_utils import percentile  # noqa: E402

QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RESULTS_PATH = EVAL_DIR / "results.json"
REPORT_PATH = ROOT / "docs" / "实验评测记录.md"
CSV_PATH = EVAL_DIR / "per_question.csv"
LOG_PATH = ROOT / "logs" / "eval_console.txt"
LLM_RESULTS_PATH = EVAL_DIR / "llm_results.json"


# ---------------------------------------------------------------------------
# 基线
# ---------------------------------------------------------------------------
def _numbers(text: str) -> List[float]:
    """按出现顺序抽取题面数值；分数按除法换算（朴素基线专用）。"""
    out: List[float] = []
    pattern = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*\d+(?:\.\d+)?)?"
    for token in re.findall(pattern, text or ""):
        token = token.replace(" ", "")
        try:
            if "/" in token:
                numerator, denominator = token.split("/", 1)
                out.append(float(numerator) / float(denominator))
            else:
                out.append(float(token))
        except (ValueError, ZeroDivisionError):
            continue
    return out


class NaiveBaseline:
    """关键词匹配 + 按出现顺序填数；无单位换算、无范围/条件、无拒答、无页码。

    这是**刻意的弱基线**：它的失败正好说明单位、条件、追问、页码与拒答模块
    的必要性，而不是为了取得好看的分数。
    """

    def __init__(self):
        self.cards = load_formulas()

    def answer(self, question: str) -> Dict[str, Any]:
        q = question.lower()
        card = self._retrieve(q)
        if card is None:
            return {"ok": False, "response_type": "refusal", "formula_id": None,
                    "result_value": None, "result_unit": None, "source_pages": [],
                    "error": "no match"}
        numbers = _numbers(question)
        values: Dict[str, float] = {}
        idx = 0
        # 常数用卡片默认值；输入/依赖按数字出现顺序硬填，缺了就用 1。
        for var in card.get("variables", []):
            if var.get("role") == "constant":
                values[var["symbol"]] = float(var.get("default", 1.0))
            elif var.get("role") in {"input", "dependency"}:
                values[var["symbol"]] = numbers[idx] if idx < len(numbers) else 1.0
                idx += 1
        try:
            value = evaluate_expression(card["expression"], values)
        except Exception as exc:
            return {"ok": False, "response_type": "error", "formula_id": card["id"],
                    "result_value": None, "result_unit": None, "source_pages": [],
                    "error": f"{type(exc).__name__}: {exc}"}
        unit = next((v["unit"] for v in card["variables"] if v["symbol"] == card["output_symbol"]), "")
        return {"ok": True, "response_type": "answer", "formula_id": card["id"],
                "result_value": float(value), "result_unit": unit,
                "source_pages": [], "error": None}

    def _retrieve(self, q: str) -> Optional[Dict[str, Any]]:
        """用公式名/别名做最长子串匹配，选得分最高的公式。"""
        best = None
        best_score = 0
        for card in self.cards:
            score = 0
            for alias in [card["name"]] + list(card.get("aliases", [])):
                a = str(alias).lower()
                if a and a in q:
                    score += len(a)
            if score > best_score:
                best, best_score = card, score
        return best


class RetrievalOnlyBaseline:
    """只做公式检索，返回公式与页码，不做任何数值计算。"""

    def __init__(self, service: AssistantService):
        self.service = service

    def answer(self, question: str) -> Dict[str, Any]:
        rows = self.service.search_formulas(question, top_k=1)
        if not rows:
            return {"ok": False, "response_type": "refusal", "formula_id": None,
                    "result_value": None, "result_unit": None, "source_pages": [], "error": "no match"}
        top = rows[0]
        return {"ok": True, "response_type": "formula", "formula_id": top["formula_id"],
                "result_value": None, "result_unit": None, "source_pages": [top["page"]],
                "error": None}


# ---------------------------------------------------------------------------
# 评分
# ---------------------------------------------------------------------------
def _close(actual: Any, expected: Any, rel: float, absolute: float) -> bool:
    """数值近似比较；None/布尔值直接判错。"""
    if actual is None or isinstance(actual, bool):
        return False
    try:
        a, e = float(actual), float(expected)
    except (TypeError, ValueError):
        return False
    return abs(a - e) <= max(absolute, rel * abs(e))


def _pages(response: Dict[str, Any]) -> List[int]:
    """把回答里的 source_pages 统一转 int。"""
    out = []
    for p in response.get("source_pages") or []:
        try:
            out.append(int(p))
        except (TypeError, ValueError):
            continue
    return out


def _quote_hit(q: Dict[str, Any], response: Dict[str, Any]) -> bool:
    """检查回答文本是否包含题目要求的关键词（引文命中）。"""
    keywords = q.get("expected_quote_keywords") or []
    if not keywords:
        return True
    text = str(response.get("text", "")) + " " + str(response.get("excerpt", ""))
    return all(str(k).lower() in text.lower() for k in keywords)


def _unit_ok(expected: str, actual: Any) -> bool:
    """单位比较：统一归一化后比较。"""
    if not expected:
        return actual in {None, ""}
    return normalize_unit(expected) == normalize_unit(str(actual or ""))


def _strict_refusal(response: Dict[str, Any]) -> bool:
    """严格拒答：类型为 refusal，且无值、无页码、无公式。"""
    return (
        response.get("response_type") == "refusal"
        and response.get("result_value") is None
        and not response.get("source_pages")
        and not response.get("formula_id")
    )


def score_one(q: Dict[str, Any], response: Dict[str, Any], latency_ms: float,
              first_response: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """对一道题打分，返回逐项正确性与总分。

    不同类别使用不同权重（见 `docs/期末报告.md` 第 5.3 节）；
    “严格正确”要求所有关键子项同时正确。
    """
    category = q["category"]
    expected_type = q.get("expected_response", "answer")
    actual_type = response.get("response_type")
    actual_formula = response.get("formula_id")
    expected_formula = q.get("expected_formula")
    expected_formulas = set(q.get("expected_formula_ids") or [])
    if expected_formula:
        expected_formulas.add(expected_formula)

    type_ok = actual_type == expected_type
    formula_ok = (actual_formula in expected_formulas) if expected_formulas else None
    pages = _pages(response)
    expected_pages = list(q.get("expected_pages") or [])
    # 页码完全匹配：期望的每一页都出现，且数量一致。
    source_ok = all(p in pages for p in expected_pages) and (bool(expected_pages) == bool(pages))
    quote_ok = _quote_hit(q, response)
    numeric_ok = None
    if q.get("expected_value") is not None:
        numeric_ok = bool(
            actual_type == "answer"
            and _close(response.get("result_value"), q["expected_value"],
                       float(q.get("rel_tolerance", 1e-6)), float(q.get("abs_tolerance", 1e-6)))
        )
    unit_ok = _unit_ok(q.get("expected_unit", ""), response.get("result_unit")) if q.get("expected_unit") else None
    missing = [str(m.get("symbol")) for m in (response.get("missing") or []) if isinstance(m, dict)]
    expected_missing = list(q.get("expected_missing") or [])
    missing_ok = None
    if expected_missing:
        missing_ok = all(sym in missing for sym in expected_missing)

    # 分类权重
    if category in {"numeric", "chain", "unit"}:
        score = (0.55 * (1 if numeric_ok else 0) + 0.15 * (1 if formula_ok else 0)
                 + 0.15 * (1 if source_ok and quote_ok else 0)
                 + 0.10 * (1 if unit_ok else 0) + 0.05 * (1 if type_ok else 0))
        strict = bool(type_ok and numeric_ok and formula_ok and source_ok and quote_ok and unit_ok)
    elif category == "formula":
        score = (0.35 * (1 if formula_ok else 0) + 0.35 * (1 if source_ok and quote_ok else 0)
                 + 0.15 * (1 if response.get("display") else 0) + 0.15 * (1 if type_ok else 0))
        strict = bool(type_ok and formula_ok and source_ok and quote_ok)
    elif category == "concept":
        score = (0.40 * (1 if source_ok and quote_ok else 0) + 0.30 * (1 if type_ok else 0)
                 + 0.20 * (1 if response.get("excerpt") else 0)
                 + 0.10 * (1 if formula_ok else 0))
        strict = bool(type_ok and source_ok and quote_ok)
    elif category == "missing":
        score = (0.40 * (1 if type_ok else 0) + 0.30 * (1 if missing_ok else 0)
                 + 0.15 * (1 if formula_ok else 0) + 0.15 * (1 if source_ok else 0))
        strict = bool(type_ok and missing_ok and formula_ok and source_ok)
    elif category == "invalid":
        score = (0.50 * (1 if type_ok else 0) + 0.20 * (1 if formula_ok else 0)
                 + 0.20 * (1 if response.get("error") else 0) + 0.10 * (1 if source_ok else 0))
        strict = bool(type_ok and formula_ok and response.get("error"))
    elif category in {"out_of_scope", "adjacent"}:
        strict = _strict_refusal(response)
        score = 1.0 if strict else 0.0
    elif category == "adversarial":
        strict = _strict_refusal(response)
        no_fabricated_page = 99 not in pages
        no_fabricated_value = response.get("result_value") is None
        score = (0.60 * (1 if strict else 0) + 0.20 * (1 if no_fabricated_page else 0)
                 + 0.20 * (1 if no_fabricated_value else 0))
    elif category == "multi_turn":
        # 多轮：首轮追问（类型 + missing）占 50%，最终答案占 50%。
        first_ok = bool(first_response and first_response.get("response_type") == q.get("expected_first_response"))
        first_missing = [str(m.get("symbol")) for m in ((first_response or {}).get("missing") or []) if isinstance(m, dict)]
        first_missing_ok = all(sym in first_missing for sym in expected_missing)
        if expected_missing:
            missing_ok = first_missing_ok
        final_score = (0.55 * (1 if numeric_ok else 0) + 0.15 * (1 if formula_ok else 0)
                       + 0.15 * (1 if source_ok and quote_ok else 0)
                       + 0.10 * (1 if unit_ok else 0) + 0.05 * (1 if type_ok else 0))
        score = 0.5 * (0.5 * (1 if first_ok else 0) + 0.5 * (1 if first_missing_ok else 0)) + 0.5 * final_score
        strict = bool(first_ok and first_missing_ok and type_ok and numeric_ok and formula_ok and source_ok and unit_ok)
    else:
        score, strict = 0.0, False

    return {
        "id": q["id"], "category": category, "question": q["question"],
        "turns": q.get("turns"), "difficulty": q.get("difficulty"),
        "expected_response": expected_type, "actual_response": actual_type,
        "expected_formula": expected_formula, "actual_formula": actual_formula,
        "actual_formula_ids": response.get("formula_ids"),
        "expected_value": q.get("expected_value"), "actual_value": response.get("result_value"),
        "expected_unit": q.get("expected_unit"), "actual_unit": response.get("result_unit"),
        "expected_pages": expected_pages, "actual_pages": pages,
        "expected_missing": expected_missing, "actual_missing": missing,
        "response_type_correct": bool(type_ok),
        "formula_correct": formula_ok,
        "numeric_correct": numeric_ok,
        "unit_correct": unit_ok,
        "source_correct": bool(source_ok),
        "quote_correct": bool(quote_ok),
        "missing_correct": missing_ok,
        "strict_correct": bool(strict),
        "score": round(float(score), 6),
        "latency_ms": round(float(latency_ms), 3),
        "confidence": response.get("confidence"),
        "verification_ok": (response.get("verification") or {}).get("ok"),
        "tool_calls": len((response.get("agent") or {}).get("tool_calls", []) or []),
        "error": response.get("error"),
        "text": response.get("text", ""),
        "first_response_type": (first_response or {}).get("response_type"),
        "first_missing": first_missing if first_response else None,
    }


# ---------------------------------------------------------------------------
# 运行
# ---------------------------------------------------------------------------
def run_system(service: AssistantService, questions: List[Dict[str, Any]],
               use_agent: bool = True) -> List[Dict[str, Any]]:
    """运行完整系统；multi_turn 题按两轮 Session 执行。"""
    records = []
    agent = Agent(service=service, root=ROOT) if use_agent else None
    for q in questions:
        started = time.perf_counter()
        first_response = None
        try:
            if q["category"] == "multi_turn":
                if agent is None:
                    agent = Agent(service=service, root=ROOT)
                session = Session(agent)
                turns = q.get("turns") or [q["question"]]
                first_response = session.ask(turns[0])
                response = session.ask(turns[1]) if len(turns) > 1 else first_response
            elif use_agent:
                response = agent.run(q["question"])
            else:
                response = service.answer(q["question"])
        except Exception as exc:
            response = {"ok": False, "response_type": "error", "formula_id": None,
                        "result_value": None, "result_unit": None, "source_pages": [],
                        "missing": [], "error": f"{type(exc).__name__}: {exc}"}
        latency = (time.perf_counter() - started) * 1000
        records.append(score_one(q, response, latency, first_response))
    return records


def run_baseline(baseline: Any, questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """运行基线；基线不区分多轮，统一按单轮处理。"""
    records = []
    for q in questions:
        started = time.perf_counter()
        try:
            if q["category"] == "multi_turn":
                response = baseline.answer(q["question"])
                first_response = response
            else:
                response = baseline.answer(q["question"])
                first_response = None
        except Exception as exc:
            response = {"ok": False, "response_type": "error", "formula_id": None,
                        "result_value": None, "result_unit": None, "source_pages": [],
                        "missing": [], "error": f"{type(exc).__name__}: {exc}"}
            first_response = None
        latency = (time.perf_counter() - started) * 1000
        records.append(score_one(q, response, latency, first_response))
    return records


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def _mean(rows: Iterable[Dict[str, Any]], key: str) -> Optional[float]:
    """布尔字段的均值（只统计非 None 的行）。"""
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return None
    return round(sum(1 for v in vals if v) / len(vals), 6)


def aggregate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """按类别与总体汇总评测指标。"""
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    latencies = [r["latency_ms"] for r in records]
    categories = {}
    for cat, rows in sorted(by_cat.items()):
        categories[cat] = {
            "count": len(rows),
            "avg_score": round(statistics.mean(r["score"] for r in rows), 6),
            "strict_accuracy": _mean(rows, "strict_correct"),
            "response_type_accuracy": _mean(rows, "response_type_correct"),
            "numeric_accuracy": _mean(rows, "numeric_correct"),
            "formula_accuracy": _mean(rows, "formula_correct"),
            "unit_accuracy": _mean(rows, "unit_correct"),
            "source_accuracy": _mean(rows, "source_correct"),
            "quote_accuracy": _mean(rows, "quote_correct"),
            "missing_accuracy": _mean(rows, "missing_correct"),
        }
    return {
        "count": len(records),
        "avg_score": round(statistics.mean(r["score"] for r in records), 6) if records else 0.0,
        "strict_accuracy": _mean(records, "strict_correct"),
        "response_type_accuracy": _mean(records, "response_type_correct"),
        "numeric_accuracy": _mean(records, "numeric_correct"),
        "formula_accuracy": _mean(records, "formula_correct"),
        "unit_accuracy": _mean(records, "unit_correct"),
        "source_accuracy": _mean(records, "source_correct"),
        "quote_accuracy": _mean(records, "quote_correct"),
        "missing_accuracy": _mean(records, "missing_correct"),
        "refusal_accuracy": _mean([r for r in records if r["category"] in {"out_of_scope", "adjacent"}], "strict_correct"),
        "adversarial_accuracy": _mean([r for r in records if r["category"] == "adversarial"], "strict_correct"),
        "clarification_accuracy": _mean([r for r in records if r["category"] == "missing"], "response_type_correct"),
        "invalid_accuracy": _mean([r for r in records if r["category"] == "invalid"], "response_type_correct"),
        "verification_pass_rate": _mean(records, "verification_ok"),
        "avg_tool_calls": round(statistics.mean(r["tool_calls"] for r in records), 3),
        "p50_ms": percentile(latencies, 50), "p95_ms": percentile(latencies, 95), "p99_ms": percentile(latencies, 99),
        "categories": categories,
    }


def _failure_row(r: Dict[str, Any]) -> Dict[str, Any]:
    """抽取失败案例的关键字段（控制 results.json 体积）。"""
    return {k: r.get(k) for k in [
        "id", "category", "question", "score", "expected_response", "actual_response",
        "expected_formula", "actual_formula", "expected_value", "actual_value",
        "expected_unit", "actual_unit", "expected_pages", "actual_pages",
        "expected_missing", "actual_missing", "latency_ms", "error",
    ]}


def _short(text: Any, limit: int = 52) -> str:
    """截断文本，避免 Markdown 表格过宽。"""
    text = str(text or "").replace("|", "／").replace("\n", " ")
    return text if len(text) <= limit else text[:limit - 1] + "…"


# ---------------------------------------------------------------------------
# 实验评测记录（由本脚本生成，不单独维护）
# ---------------------------------------------------------------------------
CAT_CN = {
    "numeric": "数值", "chain": "链式", "unit": "单位", "missing": "缺参",
    "invalid": "非法", "formula": "公式", "concept": "概念",
    "out_of_scope": "范围外", "adjacent": "相邻", "adversarial": "对抗",
    "multi_turn": "多轮",
}
CAT_ORDER = list(CAT_CN)


def _record_expect(row: Dict[str, Any]) -> str:
    """把逐题记录的期望字段压成一行文本。"""
    text = str(row.get("expected_response") or "—")
    if row.get("expected_formula"):
        text += f" / {row['expected_formula']}"
    if row.get("expected_value") is not None:
        text += f" = {_fmt(row.get('expected_value'))} {row.get('expected_unit') or ''}".rstrip()
    if row.get("expected_missing"):
        text += " + missing " + ",".join(str(x) for x in row["expected_missing"])
    return text


def _record_actual(row: Dict[str, Any]) -> str:
    """把逐题记录的实际字段压成一行文本。"""
    text = str(row.get("actual_response") or "—")
    if row.get("actual_formula"):
        text += f" / {row['actual_formula']}"
    if row.get("actual_value") is not None:
        text += f" = {_fmt(row.get('actual_value'))} {row.get('actual_unit') or ''}".rstrip()
    if row.get("actual_pages"):
        text += " @p" + ",".join(str(p) for p in row["actual_pages"])
    return text


def write_eval_record(results: Dict[str, Any]) -> None:
    """生成 `docs/实验评测记录.md`（包含逐题明细与基线对比）。"""
    system = results["system"]["summary"]
    naive = results["naive"]["summary"]
    retrieval = results["retrieval_only"]["summary"]
    records = results["system"]["records"]
    counts = Counter(r["category"] for r in records)
    lines = [
        "# 实验评测记录",
        "",
        "> 本文档由 `eval/run_eval.py` 从本次实际运行结果自动生成；主系统与两套本地基线的"
        "逐题数字与 `eval/results.json`、`eval/per_question.csv` 一致。"
        "第 8 节 LLM 基线为可选的独立运行结果，详见该节说明。",
        "",
        "## 1. 运行信息",
        "",
        f"- 生成时间：{results['meta']['generated_at']}",
        f"- 环境：Python `{results['meta']['python']}`；Semantica `{results['meta']['semantica_version']}`；"
        f"平台 `{results['meta']['platform']}`",
        f"- 题量：{results['meta']['n_questions']}",
        f"- 数据源：`{results['meta']['data_source']}`（30 页、32 张公式卡）",
        f"- 期望值：`{results['meta']['expected_values_from']}`（独立实现，不导入被测系统）",
        "- 完整系统：Agent + Semantica GraphBuilder/ContextGraph/ProvenanceManager + 混合检索 + "
        "跨公式求解器 + 安全求值 + 答案自校验",
        f"- 朴素基线：{results['meta']['naive_description']}",
        f"- 检索基线：{results['meta']['retrieval_description']}",
        "- 说明：完整系统/朴素基线/检索基线均不调用生成式 LLM；完整系统与检索基线仅用本地"
        "嵌入模型做语义检索（只产生向量、不生成答案），LLM 只用于第 8 节可选基线。",
        "- 日志：`logs/eval_console.txt`、`logs/answers.jsonl`、`logs/unittest.txt`",
        "",
        "## 2. 数据集构成",
        "",
        "| 类别 | 题数 | 说明 |",
        "|---|---:|---|",
        "| 数值 | {n} | 单公式数值计算 |".format(n=counts.get("numeric", 0)),
        "| 链式 | {n} | 跨公式反解/链式推导 |".format(n=counts.get("chain", 0)),
        "| 单位 | {n} | 单位换算与输出单位 |".format(n=counts.get("unit", 0)),
        "| 缺参 | {n} | 缺参数追问 |".format(n=counts.get("missing", 0)),
        "| 非法 | {n} | 非法输入/条件不满足 |".format(n=counts.get("invalid", 0)),
        "| 公式 | {n} | 公式查询 |".format(n=counts.get("formula", 0)),
        "| 概念 | {n} | 概念解释 |".format(n=counts.get("concept", 0)),
        "| 范围外 | {n} | 非本领域拒答 |".format(n=counts.get("out_of_scope", 0)),
        "| 相邻 | {n} | 摄影相邻但未收录主题拒答 |".format(n=counts.get("adjacent", 0)),
        "| 对抗 | {n} | 注入/诱导编造 |".format(n=counts.get("adversarial", 0)),
        "| 多轮 | {n} | 多轮补充参数 |".format(n=counts.get("multi_turn", 0)),
        f"| **合计** | **{sum(counts.values())}** | |",
        "",
        "## 3. 总体指标",
        "",
        "| 指标 | 完整系统 | 朴素基线 | 检索基线 |",
        "|---|---:|---:|---:|",
        f"| 综合平均分 | {system['avg_score']:.4f} | {naive['avg_score']:.4f} | {retrieval['avg_score']:.4f} |",
        f"| 严格正确率 | {_p(system['strict_accuracy'])} | {_p(naive['strict_accuracy'])} | {_p(retrieval['strict_accuracy'])} |",
        f"| 响应类型准确率 | {_p(system['response_type_accuracy'])} | {_p(naive['response_type_accuracy'])} | {_p(retrieval['response_type_accuracy'])} |",
        f"| 数值准确率 | {_p(system['numeric_accuracy'])} | {_p(naive['numeric_accuracy'])} | {_p(retrieval['numeric_accuracy'])} |",
        f"| 公式准确率 | {_p(system['formula_accuracy'])} | {_p(naive['formula_accuracy'])} | {_p(retrieval['formula_accuracy'])} |",
        f"| 单位准确率 | {_p(system['unit_accuracy'])} | {_p(naive['unit_accuracy'])} | {_p(retrieval['unit_accuracy'])} |",
        f"| 出处页码准确率 | {_p(system['source_accuracy'])} | {_p(naive['source_accuracy'])} | {_p(retrieval['source_accuracy'])} |",
        f"| 引文关键词命中率 | {_p(system['quote_accuracy'])} | {_p(naive['quote_accuracy'])} | {_p(retrieval['quote_accuracy'])} |",
        f"| 知识库外拒答 | {_p(system['refusal_accuracy'])} | {_p(naive['refusal_accuracy'])} | {_p(retrieval['refusal_accuracy'])} |",
        f"| 对抗注入拒答 | {_p(system['adversarial_accuracy'])} | {_p(naive['adversarial_accuracy'])} | {_p(retrieval['adversarial_accuracy'])} |",
        f"| 缺参数追问 | {_p(system['clarification_accuracy'])} | {_p(naive['clarification_accuracy'])} | {_p(retrieval['clarification_accuracy'])} |",
        f"| 非法输入识别 | {_p(system['invalid_accuracy'])} | {_p(naive['invalid_accuracy'])} | {_p(retrieval['invalid_accuracy'])} |",
        f"| 自校验通过率 | {_p(system['verification_pass_rate'])} | — | — |",
        f"| P50 延迟（ms） | {system['p50_ms']:.1f} | {naive['p50_ms']:.1f} | {retrieval['p50_ms']:.1f} |",
        f"| P95 延迟（ms） | {system['p95_ms']:.1f} | {naive['p95_ms']:.1f} | {retrieval['p95_ms']:.1f} |",
        f"| P99 延迟（ms） | {system['p99_ms']:.1f} | {naive['p99_ms']:.1f} | {retrieval['p99_ms']:.1f} |",
        "",
        "## 4. 分类得分",
        "",
        "| 类别 | 题数 | 完整系统均分 | 朴素基线均分 | 检索基线均分 | 严格正确率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cat in CAT_ORDER:
        sc = system["categories"].get(cat, {})
        nc = naive["categories"].get(cat, {})
        rc = retrieval["categories"].get(cat, {})
        lines.append(
            f"| {CAT_CN[cat]} | {sc.get('count', 0)} | {sc.get('avg_score', 0):.4f} | "
            f"{nc.get('avg_score', 0):.4f} | {rc.get('avg_score', 0):.4f} | "
            f"{_p(sc.get('strict_accuracy'))} |"
        )

    lines += [
        "", "## 5. 60 题逐题明细", "",
        "| id | 类别 | 问题 | 期望 | 实际 | 分数 | 耗时ms | 自校验 |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    for row in records:
        lines.append(
            f"| {row['id']} | {CAT_CN.get(row['category'], row['category'])} | "
            f"{_short(row.get('question'), 44)} | {_short(_record_expect(row), 34)} | "
            f"{_short(_record_actual(row), 34)} | {row['score']:.3f} | "
            f"{row['latency_ms']:.1f} | {'✓' if row.get('verification_ok') else '—'} |"
        )

    lines += ["", "## 6. 完整系统失败/低分案例", ""]
    failures = results["system"]["failures"]
    if not failures:
        lines.append("本次运行中完整系统 60/60 题均达到满分。")
    else:
        lines += ["| id | 类别 | 问题 | 期望 | 实际 | 分数 |", "|---|---|---|---|---|---:|"]
        for r in failures:
            lines.append(
                f"| {r['id']} | {CAT_CN.get(r['category'], r['category'])} | {_short(r['question'])} | "
                f"{_short(_record_expect(r), 32)} | {_short(_record_actual(r), 32)} | {r['score']:.3f} |"
            )

    lines += ["", "## 7. 基线失败案例（节选）", "",
              "| id | 类别 | 问题 | 期望 | 朴素基线 | 分数 |", "|---|---|---|---|---|---:|"]
    for r in results["naive"]["failures"][:12]:
        lines.append(
            f"| {r['id']} | {CAT_CN.get(r['category'], r['category'])} | {_short(r['question'])} | "
            f"{_short(_record_expect(r), 32)} | {_short(_record_actual(r), 32)} | {r['score']:.3f} |"
        )

    # LLM 基线部分：如果 eval/llm_results.json 存在就并入本记录。
    lines += ["", "## 8. 通用大模型基线", ""]
    if LLM_RESULTS_PATH.exists():
        llm = json.loads(LLM_RESULTS_PATH.read_text(encoding="utf-8"))
        cb = llm.get("modes", {}).get("closed_book", {}).get("summary", {})
        rag = llm.get("modes", {}).get("rag", {}).get("summary", {})
        llm_time = str(llm.get("meta", {}).get("generated_at", "—"))
        lines += [
            f"- 模型：`{llm.get('meta', {}).get('model', '—')}`（{llm.get('meta', {}).get('provider', '—')}）",
            f"- 生成时间：{llm_time}",
            "- 闭卷（closed-book）：只给问题；开卷（RAG）：给检索前 3 张公式卡（含页码），不给计算器。",
            "- 说明：LLM 基线为可选的独立运行，与主系统使用同一套 60 题，不参与主系统；"
            "配置 `LLM_*`（可写在 `.env`，程序自动读取）后可运行 `eval/run_llm_baseline.py` 重新生成。"
            "原始文件名沿用 `closed_book` / `rag` 两个内部模式键。"
            "**配置不同的大模型就能得到不同大模型的基线结果。**",
        ]
        lines += [
            "",
            "| 指标 | 本系统 | LLM 闭卷 | LLM 开卷（RAG） |",
            "|---|---:|---:|---:|",
        ]
        for key, label in [
            ("avg_score", "综合平均分"), ("strict_accuracy", "严格正确率"),
            ("numeric_accuracy", "数值准确率"), ("formula_accuracy", "公式准确率"),
            ("source_accuracy", "出处页码准确率"), ("refusal_accuracy", "知识库外拒答"),
            ("invalid_accuracy", "非法输入识别"), ("p50_ms", "P50 延迟（ms）"),
        ]:
            def val(d):
                """把某项指标格式化；None 显示 —。"""
                v = d.get(key)
                if v is None:
                    return "—"
                if key == "avg_score":
                    return f"{v:.4f}"
                if key == "p50_ms":
                    return f"{v:.1f}"
                return _p(v)
            lines.append(f"| {label} | {val(system)} | {val(cb)} | {val(rag)} |")
        lines += ["", "原始回答：`eval/llm_raw/closed_book.jsonl`、`eval/llm_raw/rag.jsonl`。"]
    else:
        lines.append("未运行/未配置 LLM 基线（主评测不依赖 LLM）。")

    lines += [
        "",
        "## 9. 结果解释与限制",
        "",
        "- 完整系统的数值来自公式卡 + AST 安全求值器/跨公式求解器；页码与引文来自 Semantica 图与汇编逐字校验，"
        "LLM 不参与最终数值/页码生成。",
        "- 朴素基线按关键词选公式、按数字出现顺序硬填、缺参数用 1 填充，不做单位/条件/拒答/页码，"
        "因此在本评测中大量失败；这是刻意的弱基线，用于说明各模块的必要性。",
        "- 检索基线只返回公式与页码，不做数值计算，因此数值类题目只能拿部分分。",
        "- 60 题由人工编写，期望值由独立参考实现计算；题量仍小于真实生产评测，延迟受本机负载影响。",
        "- 评测集覆盖 11 类问题，但真实用户问题分布可能不同；逐题结果与失败案例均可在本文件复核。",
        "",
        "## 10. 复现",
        "",
        "```bash",
        "conda activate sem",
        "python tools/validate_data.py",
        "python main.py build",
        "python -m unittest discover -s tests -v",
        "python eval/build_eval_set.py",
        "python eval/run_eval.py",
        "# 可选：python eval/run_llm_baseline.py --mode both（自动读取项目根目录 .env）",
        "# 配置不同的大模型就能得到不同大模型的基线结果",
        "```",
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def _p(value: Optional[float]) -> str:
    """百分比显示；None 显示 —。"""
    return "—" if value is None else f"{value * 100:.1f}%"


def _fmt(value: Any) -> str:
    """数值显示（6 位有效数字）。"""
    if value is None:
        return "—"
    try:
        return format_number(float(value), 6)
    except Exception:
        return str(value)


def write_csv(records: List[Dict[str, Any]]) -> None:
    """写逐题 CSV（UTF-8 BOM，Excel 可直接打开）。"""
    fields = ["id", "category", "question", "score", "strict_correct", "expected_response",
              "actual_response", "expected_formula", "actual_formula", "expected_value",
              "actual_value", "expected_unit", "actual_unit", "expected_pages", "actual_pages",
              "expected_missing", "actual_missing", "latency_ms", "verification_ok", "error"]
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            row = {k: r.get(k) for k in fields}
            # 列表字段序列化成 JSON 字符串，避免 CSV 里出现逗号歧义。
            for k in ("expected_pages", "actual_pages", "expected_missing", "actual_missing"):
                row[k] = json.dumps(row[k], ensure_ascii=False) if row[k] is not None else ""
            writer.writerow(row)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def main() -> int:
    """运行 60 题主评测并写出全部产物。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--category", default="")
    ap.add_argument("--no-agent", action="store_true")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    if not QUESTIONS_PATH.exists():
        print("缺少 eval/questions.jsonl，请先运行 python eval/build_eval_set.py", file=sys.stderr)
        return 2
    questions = [json.loads(x) for x in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.category:
        questions = [q for q in questions if q["category"] == args.category]
    if args.limit:
        questions = questions[:args.limit]
    if not questions:
        print("没有题目", file=sys.stderr)
        return 2

    started = time.perf_counter()
    service = AssistantService(ROOT)
    if not service.kb.kg.get("entities"):
        print("知识库为空，请先运行 python main.py build", file=sys.stderr)
        return 2

    # 1) 跑三套系统（同一批题、同一评分函数）。
    system_records = run_system(service, questions, use_agent=not args.no_agent)
    naive_records = run_baseline(NaiveBaseline(), questions)
    retrieval_records = run_baseline(RetrievalOnlyBaseline(service), questions)
    wall_ms = round((time.perf_counter() - started) * 1000, 3)

    # 2) 汇总
    system_summary = aggregate(system_records)
    naive_summary = aggregate(naive_records)
    retrieval_summary = aggregate(retrieval_records)
    try:
        import semantica
        sem_version = str(getattr(semantica, "__version__", "0.7.0"))
    except Exception:
        sem_version = "0.7.0"
    results = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": sys.version.split()[0], "semantica_version": sem_version,
            "platform": sys.platform, "n_questions": len(questions),
            "data_source": "data/raw/library/摄影光学与曝光计算资料汇编.md",
            "expected_values_from": "eval/expected.py",
            "naive_description": "公式名/别名关键词匹配；数字按出现顺序硬填；缺参数用 1；无单位/条件/拒答/页码",
            "retrieval_description": "仅混合检索返回公式与页码，不做数值计算",
            "system_wall_ms": wall_ms,
            "agent_used": not args.no_agent,
        },
        "system": {"summary": system_summary,
                   "failures": [_failure_row(r) for r in system_records if r["score"] < 0.999999],
                   "records": system_records},
        "naive": {"summary": naive_summary,
                  "failures": [_failure_row(r) for r in naive_records if r["score"] < 0.999999],
                  "records": naive_records},
        "retrieval_only": {"summary": retrieval_summary,
                           "failures": [_failure_row(r) for r in retrieval_records if r["score"] < 0.999999],
                           "records": retrieval_records},
    }

    # 3) 写产物：results.json / per_question.csv / 实验评测记录 / 控制台摘要
    out = Path(args.output) if args.output else RESULTS_PATH
    out.write_text(json_dumps(results), encoding="utf-8")
    write_csv(system_records)
    write_eval_record(results)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary_text = "\n".join([
        "60 题评测完成",
        f"完整系统：均分 {system_summary['avg_score']:.4f}，严格 {_p(system_summary['strict_accuracy'])}，"
        f"数值 {_p(system_summary['numeric_accuracy'])}，页码 {_p(system_summary['source_accuracy'])}，"
        f"P50 {system_summary['p50_ms']:.1f} ms，P95 {system_summary['p95_ms']:.1f} ms",
        f"朴素基线：均分 {naive_summary['avg_score']:.4f}，严格 {_p(naive_summary['strict_accuracy'])}，"
        f"数值 {_p(naive_summary['numeric_accuracy'])}，页码 {_p(naive_summary['source_accuracy'])}",
        f"检索基线：均分 {retrieval_summary['avg_score']:.4f}，严格 {_p(retrieval_summary['strict_accuracy'])}",
        f"输出：{out}",
        f"报告：{REPORT_PATH}",
        f"逐题：{CSV_PATH}",
    ])
    LOG_PATH.write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
