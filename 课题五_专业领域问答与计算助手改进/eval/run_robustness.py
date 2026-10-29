# -*- coding: utf-8 -*-
"""鲁棒性评测：对 60 题做安全的等价改写，检查分数下降。"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from src.jsonutil import dumps as json_dumps  # noqa: E402
from src.services import AssistantService  # noqa: E402
from run_eval import aggregate, score_one  # noqa: E402

QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RESULTS_PATH = EVAL_DIR / "robustness_results.json"
REPORT_PATH = EVAL_DIR / "robustness_report.md"


def perturb_units(q: str) -> str:
    """只替换“数值后面的单位”，避免把 stops/变量 s= 误替换。"""
    text = q
    # 长的先换，避免 mm 被 m 抢先
    rules = [
        (r"(?<=\d)\s*nm(?![A-Za-z])", "纳米"),
        (r"(?<=\d)\s*[uµμ]m(?![A-Za-z])", "微米"),
        (r"(?<=\d)\s*ms(?![A-Za-z])", "毫秒"),
        (r"(?<=\d)\s*mm(?![A-Za-z])", "毫米"),
        (r"(?<=\d)\s*cm(?![A-Za-z])", "厘米"),
        (r"(?<=\d)\s*m(?![A-Za-z])", "米"),
        (r"(?<=\d)\s*s(?![A-Za-z])", "秒"),
    ]
    for pat, rep in rules:
        text = re.sub(pat, rep, text)
    return text


def perturb_symbols(q: str) -> str:
    text = q
    text = re.sub(r"(?<![A-Za-z])f/(\d+(?:\.\d+)?)", lambda m: f"光圈{m.group(1)}", text)
    text = re.sub(r"ISO\s*(\d+)", r"ISO\1", text)
    text = text.replace("求", "请帮我计算")
    text = text.replace("是多少", "等于几")
    return text


def perturb_spaces(q: str) -> str:
    text = unicodedata.normalize("NFKC", q)
    text = text.replace("，", " ， ").replace("、", " 、 ").replace("。", " 。 ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


PERTURBATIONS = {
    "units_cn": perturb_units,
    "symbols": perturb_symbols,
    "spaces": perturb_spaces,
}


def main() -> int:
    questions = [json.loads(x) for x in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
    questions = [q for q in questions if q["category"] != "multi_turn"]
    service = AssistantService(ROOT)
    if not service.kb.kg.get("entities"):
        print("知识库为空，请先运行 python main.py build", file=sys.stderr)
        return 2

    results: Dict[str, Any] = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_questions": len(questions),
            "perturbations": list(PERTURBATIONS),
        },
        "runs": {},
    }
    for name, fn in PERTURBATIONS.items():
        records = []
        for q in questions:
            question = fn(q["question"])
            try:
                response = service.answer(question)
            except Exception as exc:
                response = {"ok": False, "response_type": "error", "formula_id": None,
                            "result_value": None, "result_unit": None, "source_pages": [],
                            "missing": [], "error": f"{type(exc).__name__}: {exc}"}
            record = score_one(q, response, 0.0)
            record["perturbed_question"] = question
            records.append(record)
        results["runs"][name] = {"summary": aggregate(records), "records": records}
        print(f"{name}: avg={results['runs'][name]['summary']['avg_score']:.4f} "
              f"strict={results['runs'][name]['summary']['strict_accuracy']:.3f}")

    # 原题基线（仅这些非多轮题）
    base_records = []
    for q in questions:
        response = service.answer(q["question"])
        base_records.append(score_one(q, response, 0.0))
    results["baseline"] = {"summary": aggregate(base_records), "records": base_records}

    RESULTS_PATH.write_text(json_dumps(results), encoding="utf-8")
    _write_report(results)
    print(f"输出：{RESULTS_PATH}")
    print(f"报告：{REPORT_PATH}")
    return 0


def _write_report(results: Dict[str, Any]) -> None:
    base = results["baseline"]["summary"]
    lines = [
        "# 鲁棒性评测报告",
        "",
        f"- 生成时间：{results['meta']['generated_at']}",
        f"- 题量：{results['meta']['n_questions']}（不含多轮）",
        "- 改写均为等价变换：单位中文化、符号写法变化、空格/全角标点变化。",
        "",
        "| 变换 | 综合均分 | 严格正确率 | 相对原题 Δ |",
        "|---|---:|---:|---:|",
        f"| 原题 | {base['avg_score']:.4f} | {base['strict_accuracy']:.3f} | — |",
    ]
    for name in results["meta"]["perturbations"]:
        s = results["runs"][name]["summary"]
        lines.append(
            f"| {name} | {s['avg_score']:.4f} | {s['strict_accuracy']:.3f} | "
            f"{s['avg_score'] - base['avg_score']:+.4f} |"
        )
    lines += [
        "",
        "## 典型失败",
        "",
    ]
    for name in results["meta"]["perturbations"]:
        fails = [r for r in results["runs"][name]["records"] if r["score"] < 0.999999]
        lines.append(f"### {name}（{len(fails)} 题低分）")
        lines.append("")
        if not fails:
            lines.append("无。")
        else:
            lines += ["| id | 类别 | 改写后问题 | 分数 |", "|---|---|---|---:|"]
            for r in fails[:10]:
                lines.append(f"| {r['id']} | {r['category']} | {str(r.get('perturbed_question', ''))[:60]} | {r['score']:.3f} |")
        lines.append("")
    lines += [
        "## 解释",
        "",
        "- 单位中文化、空格/全角标点变化由 NFKC 与单位别名处理；",
        "- 符号写法变化由 `f/`、`光圈`、ISO 边界等规则处理；",
        "- 仍有少量改写会改变语义或触发不同的目标词，报告保留真实结果，不做事后修饰。",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
