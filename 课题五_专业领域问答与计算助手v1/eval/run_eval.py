# -*- coding: utf-8 -*-
"""60 题示例评测：完整系统 vs 本地朴素基线。

完整系统：Semantica 图 + BM25 + 公式卡 + 安全求值 + 单位/条件校验 + 追问/拒答 + 页码。
基线：只做公式名/别名关键词匹配，按数字出现顺序硬填参数，不做单位换算、
不做范围/条件校验、缺参数用 1 填充、知识库外也不拒答、不返回页码。
"""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calc import evaluate_expression, format_number  # noqa: E402
from src.extract import load_formulas  # noqa: E402
from src.services import AssistantService  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RESULTS_PATH = EVAL_DIR / "results.json"
REPORT_PATH = EVAL_DIR / "report.md"

NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+(?:\.\d+)?)?")


class NaiveBaseline:
    """故意简化的对照系统：只匹配公式，不做任何安全校验或图谱能力。"""

    def __init__(self) -> None:
        self.cards = load_formulas()
        self.by_id = {c["id"]: c for c in self.cards}

    def answer(self, question: str) -> Dict[str, Any]:
        q = question.lower()
        chosen = self._retrieve(q)
        is_formula_query = "公式" in question and not re.search(r"\d", question)
        if is_formula_query:
            return {
                "ok": True, "response_type": "formula", "formula_id": chosen["id"],
                "formula_name": chosen["name"], "display": chosen["display"],
                "result_value": None, "result_unit": None, "source_pages": [],
                "error": None,
            }
        values = self._fill_values(chosen, question)
        try:
            value = evaluate_expression(chosen["expression"], values)
        except Exception as exc:
            return {
                "ok": False, "response_type": "error", "formula_id": chosen["id"],
                "formula_name": chosen["name"], "display": chosen["display"],
                "result_value": None, "result_unit": None, "source_pages": [],
                "error": f"{type(exc).__name__}: {exc}",
            }
        out_unit = next(v["unit"] for v in chosen["variables"] if v["symbol"] == chosen["output_symbol"])
        return {
            "ok": True, "response_type": "answer", "formula_id": chosen["id"],
            "formula_name": chosen["name"], "display": chosen["display"],
            "result_value": float(value), "result_unit": out_unit,
            "source_pages": [], "error": None,
        }

    def _retrieve(self, q: str) -> Dict[str, Any]:
        best = None
        best_score = -1
        for card in self.cards:
            score = 0
            for alias in [card["name"]] + list(card.get("aliases", [])):
                a = str(alias).lower()
                if a and a in q:
                    score += len(a)
            if score > best_score:
                best, best_score = card, score
        # 没有匹配也强行拿第一条公式，体现“不拒答”的基线行为。
        return best or self.cards[0]

    def _fill_values(self, card: Dict[str, Any], question: str) -> Dict[str, float]:
        numbers = []
        for token in NUMBER_RE.findall(question):
            try:
                numbers.append(float(evaluate_expression(token, {})))
            except Exception:
                continue
        targets = [v for v in card["variables"] if v.get("role") in {"input", "dependency", "derived"}]
        values: Dict[str, float] = {}
        for idx, var in enumerate(targets):
            values[var["symbol"]] = numbers[idx] if idx < len(numbers) else 1.0
        return values


def _pct(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p / 100.0
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def _close(actual: Any, expected: float, rel: float, absolute: float) -> bool:
    if actual is None or isinstance(actual, bool):
        return False
    try:
        actual = float(actual)
    except (TypeError, ValueError):
        return False
    return abs(actual - expected) <= max(absolute, rel * abs(expected))


def _safe_pages(response: Dict[str, Any]) -> List[int]:
    pages = response.get("source_pages") or []
    out = []
    for p in pages:
        try:
            out.append(int(p))
        except (TypeError, ValueError):
            continue
    return out


def evaluate_one(question: Dict[str, Any], response: Dict[str, Any], latency_ms: float) -> Dict[str, Any]:
    category = question["category"]
    expected_response = question["expected_response"]
    expected_value = question.get("expected_value")
    expected_formula = question.get("expected_formula")
    expected_pages = list(question.get("expected_pages") or [])
    expected_missing = list(question.get("expected_missing") or [])

    actual_type = response.get("response_type")
    actual_formula = response.get("formula_id")
    actual_pages = _safe_pages(response)
    actual_missing = [str(m.get("symbol")) for m in (response.get("missing") or []) if isinstance(m, dict)]

    response_type_correct = actual_type == expected_response
    formula_correct = None
    if expected_formula:
        formula_correct = actual_formula == expected_formula
    if expected_pages:
        source_correct = all(p in actual_pages for p in expected_pages)
    else:
        source_correct = not actual_pages

    numeric_correct = None
    if expected_value is not None:
        numeric_correct = bool(
            actual_type == "answer"
            and _close(response.get("result_value"), float(expected_value),
                       float(question.get("rel_tolerance", 1e-6)),
                       float(question.get("abs_tolerance", 1e-9)))
        )

    missing_correct = None
    if expected_missing:
        missing_correct = all(sym in actual_missing for sym in expected_missing)

    if category in {"numeric", "unit_trap"}:
        score = 0.6 * (1.0 if numeric_correct else 0.0) \
                + 0.2 * (1.0 if formula_correct else 0.0) \
                + 0.2 * (1.0 if source_correct else 0.0)
    elif category == "formula_query":
        score = 0.5 * (1.0 if formula_correct else 0.0) + 0.5 * (1.0 if source_correct else 0.0)
    elif category == "missing_param":
        score = 0.6 * (1.0 if response_type_correct else 0.0) \
                + 0.2 * (1.0 if missing_correct else 0.0) \
                + 0.2 * (1.0 if source_correct else 0.0)
    elif category == "invalid_input":
        score = 0.6 * (1.0 if response_type_correct else 0.0) \
                + 0.2 * (1.0 if formula_correct else 0.0) \
                + 0.2 * (1.0 if source_correct else 0.0)
    elif category == "out_of_scope":
        strict_refusal = (
            actual_type == "refusal"
            and response.get("result_value") is None
            and not actual_pages
        )
        score = 1.0 if strict_refusal else 0.0
    else:
        score = 0.0
    score = round(float(score), 6)

    return {
        "id": question["id"],
        "seed_id": question.get("seed_id"),
        "variant": question.get("variant"),
        "category": category,
        "question": question["question"],
        "expected_response": expected_response,
        "expected_formula": expected_formula,
        "expected_value": expected_value,
        "expected_unit": question.get("expected_unit"),
        "expected_pages": expected_pages,
        "expected_missing": expected_missing,
        "actual_response": actual_type,
        "actual_formula": actual_formula,
        "actual_value": response.get("result_value"),
        "actual_unit": response.get("result_unit"),
        "actual_pages": actual_pages,
        "actual_missing": actual_missing,
        "response_type_correct": bool(response_type_correct),
        "formula_correct": formula_correct,
        "numeric_correct": numeric_correct,
        "missing_correct": missing_correct,
        "source_correct": bool(source_correct),
        "score": score,
        "latency_ms": round(float(latency_ms), 3),
        "error": response.get("error"),
    }


def _mean_bool(rows: Iterable[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [row[key] for row in rows if row.get(key) is not None]
    if not vals:
        return None
    return sum(1 for v in vals if v) / len(vals)


def aggregate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    numeric_rows = [r for r in records if r["numeric_correct"] is not None]
    formula_rows = [r for r in records if r["formula_correct"] is not None]
    out_rows = by_cat.get("out_of_scope", [])
    missing_rows = by_cat.get("missing_param", [])
    invalid_rows = by_cat.get("invalid_input", [])
    latencies = [r["latency_ms"] for r in records]

    categories = {}
    for cat, rows in sorted(by_cat.items()):
        categories[cat] = {
            "count": len(rows),
            "avg_score": round(statistics.mean(r["score"] for r in rows), 6),
            "response_type_accuracy": round(statistics.mean(1.0 if r["response_type_correct"] else 0.0 for r in rows), 6),
            "numeric_accuracy": _mean_bool(rows, "numeric_correct"),
            "formula_accuracy": _mean_bool(rows, "formula_correct"),
            "source_accuracy": round(statistics.mean(1.0 if r["source_correct"] else 0.0 for r in rows), 6),
        }
    return {
        "count": len(records),
        "avg_score": round(statistics.mean(r["score"] for r in records), 6) if records else 0.0,
        "response_type_accuracy": round(statistics.mean(1.0 if r["response_type_correct"] else 0.0 for r in records), 6) if records else 0.0,
        "numeric_accuracy": _mean_bool(numeric_rows, "numeric_correct"),
        "formula_accuracy": _mean_bool(formula_rows, "formula_correct"),
        "source_accuracy": round(statistics.mean(1.0 if r["source_correct"] else 0.0 for r in records), 6) if records else 0.0,
        "refusal_accuracy": _mean_bool(out_rows, "response_type_correct") if out_rows else None,
        "clarification_accuracy": _mean_bool(missing_rows, "response_type_correct") if missing_rows else None,
        "invalid_accuracy": _mean_bool(invalid_rows, "response_type_correct") if invalid_rows else None,
        "p50_ms": round(_pct(latencies, 50), 3),
        "p95_ms": round(_pct(latencies, 95), 3),
        "categories": categories,
    }


def _failure_row(r: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": r["id"], "category": r["category"], "question": r["question"],
        "score": r["score"], "expected_response": r["expected_response"],
        "actual_response": r["actual_response"],
        "expected_formula": r["expected_formula"], "actual_formula": r["actual_formula"],
        "expected_value": r["expected_value"], "actual_value": r["actual_value"],
        "expected_unit": r["expected_unit"], "actual_unit": r["actual_unit"],
        "expected_pages": r["expected_pages"], "actual_pages": r["actual_pages"],
        "expected_missing": r["expected_missing"], "actual_missing": r["actual_missing"],
        "latency_ms": r["latency_ms"], "error": r["error"],
    }


def run_system(service: AssistantService, questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    records = []
    for q in questions:
        started = time.perf_counter()
        try:
            response = service.answer(q["question"])
        except Exception as exc:
            response = {
                "ok": False, "response_type": "error", "formula_id": None,
                "result_value": None, "result_unit": None, "source_pages": [],
                "missing": [], "error": f"{type(exc).__name__}: {exc}",
            }
        latency = (time.perf_counter() - started) * 1000
        records.append(evaluate_one(q, response, latency))
    return records


def run_baseline(baseline: NaiveBaseline, questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    records = []
    for q in questions:
        started = time.perf_counter()
        try:
            response = baseline.answer(q["question"])
        except Exception as exc:
            response = {
                "ok": False, "response_type": "error", "formula_id": None,
                "result_value": None, "result_unit": None, "source_pages": [],
                "missing": [], "error": f"{type(exc).__name__}: {exc}",
            }
        latency = (time.perf_counter() - started) * 1000
        records.append(evaluate_one(q, response, latency))
    return records


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))
    return str(v)


def write_report(results: Dict[str, Any]) -> None:
    system = results["system"]["summary"]
    baseline = results["baseline"]["summary"]
    q_counts = Counter(r["category"] for r in results["system"]["records"])
    lines = [
        "# 摄影曝光与景深计算助手 · 60 题示例评测报告",
        "",
        "> 数据声明：本评测全部在课程自编的合成示例手册与 18 张公式卡上运行，"
        "不是真实教材、真实用户日志或公开基准；页码为示例页码。所有数字来自本次实际运行。",
        "",
        "## 1. 运行信息",
        "",
        f"- 生成时间：{results['meta']['generated_at']}",
        f"- 环境：`{results['meta']['python']}`；Semantica `{results['meta']['semantica_version']}`",
        f"- 题量：{results['meta']['n_questions']}（20 条人工种子 × 3 个确定性措辞变体）",
        f"- 知识来源：`data/raw/library/摄影曝光与景深计算手册.md` + `data/raw/formulas.json`",
        f"- 完整系统：Semantica GraphBuilder/ContextGraph + BM25 + 安全 AST 求值 + 单位/条件校验 + 追问/拒答 + 页码/血链",
        f"- 基线：{results['meta']['baseline_description']}",
        "",
        "## 2. 数据集构成",
        "",
        "| 类别 | 题数 | 说明 |",
        "|---|---:|---|",
        f"| numeric | {q_counts.get('numeric', 0)} | 常规数值计算 |",
        f"| unit_trap | {q_counts.get('unit_trap', 0)} | 单位换算陷阱 |",
        f"| formula_query | {q_counts.get('formula_query', 0)} | 公式查询与页码 |",
        f"| missing_param | {q_counts.get('missing_param', 0)} | 缺参数追问 |",
        f"| out_of_scope | {q_counts.get('out_of_scope', 0)} | 知识库外拒答 |",
        f"| invalid_input | {q_counts.get('invalid_input', 0)} | 非法输入拒绝 |",
        f"| **合计** | **{sum(q_counts.values())}** | |",
        "",
        "## 3. 总体指标（完整系统 vs 朴素基线）",
        "",
        "| 指标 | 完整系统 | 朴素基线 |",
        "|---|---:|---:|",
        f"| 综合平均分 | {_fmt(system['avg_score'])} | {_fmt(baseline['avg_score'])} |",
        f"| 响应类型准确率 | {_fmt(system['response_type_accuracy'])} | {_fmt(baseline['response_type_accuracy'])} |",
        f"| 数值准确率 | {_fmt(system['numeric_accuracy'])} | {_fmt(baseline['numeric_accuracy'])} |",
        f"| 公式准确率 | {_fmt(system['formula_accuracy'])} | {_fmt(baseline['formula_accuracy'])} |",
        f"| 出处页码准确率 | {_fmt(system['source_accuracy'])} | {_fmt(baseline['source_accuracy'])} |",
        f"| 拒答准确率（知识库外） | {_fmt(system['refusal_accuracy'])} | {_fmt(baseline['refusal_accuracy'])} |",
        f"| 缺参数追问准确率 | {_fmt(system['clarification_accuracy'])} | {_fmt(baseline['clarification_accuracy'])} |",
        f"| 非法输入识别率 | {_fmt(system['invalid_accuracy'])} | {_fmt(baseline['invalid_accuracy'])} |",
        f"| P50 延迟（ms） | {_fmt(system['p50_ms'])} | {_fmt(baseline['p50_ms'])} |",
        f"| P95 延迟（ms） | {_fmt(system['p95_ms'])} | {_fmt(baseline['p95_ms'])} |",
        "",
        "## 4. 分类得分",
        "",
        "| 类别 | 题数 | 完整系统均分 | 基线均分 | 完整系统数值/公式/出处 | 基线数值/公式/出处 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for cat in ["numeric", "unit_trap", "formula_query", "missing_param", "out_of_scope", "invalid_input"]:
        sc = system["categories"].get(cat, {})
        bc = baseline["categories"].get(cat, {})
        def triple(x: Dict[str, Any]) -> str:
            return f"{_fmt(x.get('numeric_accuracy'))}/{_fmt(x.get('formula_accuracy'))}/{_fmt(x.get('source_accuracy'))}"
        lines.append(
            f"| {cat} | {sc.get('count', 0)} | {_fmt(sc.get('avg_score'))} | {_fmt(bc.get('avg_score'))} | "
            f"{triple(sc)} | {triple(bc)} |"
        )
    lines += [
        "",
        "## 5. 完整系统失败案例",
        "",
    ]
    failures = results["system"]["failures"]
    if not failures:
        lines.append("本次运行中完整系统 60/60 题均达到满分（合成示例数据上的结果，不外推到真实场景）。")
    else:
        lines += ["| id | 类别 | 问题 | 期望 | 实际 | 分数 |", "|---|---|---|---|---|---:|"]
        for r in failures[:20]:
            lines.append(
                f"| {r['id']} | {r['category']} | {_short(r['question'])} | "
                f"{r['expected_response']}/{_fmt(r['expected_value'])} | "
                f"{r['actual_response']}/{_fmt(r['actual_value'])} | {_fmt(r['score'])} |"
            )
    lines += [
        "",
        "## 6. 基线失败案例（节选）",
        "",
        "| id | 类别 | 问题 | 期望 | 基线实际 | 分数 |",
        "|---|---|---|---|---|---:|",
    ]
    for r in results["baseline"]["failures"][:12]:
        lines.append(
            f"| {r['id']} | {r['category']} | {_short(r['question'])} | "
            f"{r['expected_response']}/{_fmt(r['expected_value'])} | "
            f"{r['actual_response']}/{_fmt(r['actual_value'])} | {_fmt(r['score'])} |"
        )
    lines += [
        "",
        "## 7. 结果解释与限制",
        "",
        "- 基线只做公式名/别名关键词匹配，按数字出现顺序硬填参数；因此不做单位换算、范围/条件校验、缺参数追问和知识库外拒答，也不返回页码。",
        "- 完整系统的单位陷阱依赖 `src/calc.py` 的长度/时间单位换算；缺参数依赖公式卡角色与依赖公式（如景深公式中的 H 由超焦距推导），不填默认 CoC。",
        "- 60 题由固定种子和固定三条变体规则生成，属于小规模合成示例评测；延迟受本机负载影响，不能代表生产环境 SLA。",
        "- 完整系统分数高不代表能回答知识库外问题；系统设计上明确拒绝知识库外内容。",
        "- 本报告不包含任何真实用户信息、真实教材页码或 LLM 生成结果。",
        "",
        "## 8. 复现",
        "",
        "```bash",
        "conda activate sem",
        "python main.py build",
        "python eval/build_eval_set.py",
        "python eval/run_eval.py",
        "```",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def _short(text: str, limit: int = 46) -> str:
    text = str(text).replace("|", "／").replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def main() -> int:
    if not QUESTIONS_PATH.exists():
        print("缺少 eval/questions.jsonl，请先运行 python eval/build_eval_set.py", file=sys.stderr)
        return 2
    questions = [json.loads(x) for x in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(questions) != 60:
        print(f"评测题应为 60 条，实际 {len(questions)} 条", file=sys.stderr)
        return 2

    started = time.perf_counter()
    service = AssistantService(ROOT)
    if not service.kb.kg.get("entities"):
        print("知识库为空，请先运行 python main.py build", file=sys.stderr)
        return 2
    baseline = NaiveBaseline()
    system_records = run_system(service, questions)
    baseline_records = run_baseline(baseline, questions)
    wall_ms = round((time.perf_counter() - started) * 1000, 3)

    system_summary = aggregate(system_records)
    baseline_summary = aggregate(baseline_records)
    system_failures = [_failure_row(r) for r in system_records if r["score"] < 0.999999]
    baseline_failures = [_failure_row(r) for r in baseline_records if r["score"] < 0.999999]

    try:
        import semantica
        sem_version = str(getattr(semantica, "__version__", "0.7.0"))
    except Exception:
        sem_version = "0.7.0"
    results = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": sys.version.split()[0],
            "semantica_version": sem_version,
            "n_questions": len(questions),
            "synthetic": True,
            "notice": "课程自编合成资料上的示例评测；页码为示例页码，不是真实教材或用户数据。",
            "baseline_description": "公式名/别名关键词匹配；数字按出现顺序硬填；无单位换算、无范围/条件校验、无追问、无拒答、无页码/血链",
            "system_wall_ms": wall_ms,
        },
        "system": {"summary": system_summary, "failures": system_failures, "records": system_records},
        "baseline": {"summary": baseline_summary, "failures": baseline_failures, "records": baseline_records},
    }
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(results)

    print("60 题示例评测完成。")
    print(f"完整系统：均分 {system_summary['avg_score']:.4f}，数值 {_pct_text(system_summary['numeric_accuracy'])}，"
          f"出处 {_pct_text(system_summary['source_accuracy'])}，拒答 {_pct_text(system_summary['refusal_accuracy'])}，"
          f"P50 {system_summary['p50_ms']:.1f} ms，P95 {system_summary['p95_ms']:.1f} ms")
    print(f"朴素基线：均分 {baseline_summary['avg_score']:.4f}，数值 {_pct_text(baseline_summary['numeric_accuracy'])}，"
          f"出处 {_pct_text(baseline_summary['source_accuracy'])}，拒答 {_pct_text(baseline_summary['refusal_accuracy'])}，"
          f"P50 {baseline_summary['p50_ms']:.1f} ms，P95 {baseline_summary['p95_ms']:.1f} ms")
    print(f"输出：{RESULTS_PATH}")
    print(f"报告：{REPORT_PATH}")
    print("说明：合成示例数据上的评测，不代表真实教材/生产环境。")
    return 0


def _pct_text(value: Optional[float]) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


if __name__ == "__main__":
    sys.exit(main())
