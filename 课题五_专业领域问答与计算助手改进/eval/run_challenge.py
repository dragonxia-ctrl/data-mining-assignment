# -*- coding: utf-8 -*-
"""24 题挑战集：未参与主 60 题调参的改写/反解题。"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from src.jsonutil import dumps as json_dumps  # noqa: E402
from src.services import AssistantService  # noqa: E402
from run_eval import aggregate, run_system  # noqa: E402

Q_PATH = EVAL_DIR / "challenge_questions.jsonl"
R_PATH = EVAL_DIR / "challenge_results.json"
REPORT = EVAL_DIR / "challenge_report.md"


def main() -> int:
    questions = [json.loads(x) for x in Q_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
    service = AssistantService(ROOT)
    records = run_system(service, questions, use_agent=False)
    summary = aggregate(records)
    results = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_questions": len(questions),
            "note": "挑战集，未参与主 60 题调参；期望值由 eval/expected.py 独立计算。",
        },
        "summary": summary,
        "failures": [{k: r.get(k) for k in [
            "id", "category", "question", "score", "expected_response", "actual_response",
            "expected_formula", "actual_formula", "expected_value", "actual_value",
            "expected_unit", "actual_unit", "expected_pages", "actual_pages", "error",
        ]} for r in records if r["score"] < 0.999999],
        "records": records,
    }
    R_PATH.write_text(json_dumps(results), encoding="utf-8")
    lines = [
        "# 挑战集评测报告（24 题）",
        "",
        "> 这 24 题未参与主 60 题的调参，用于检查系统对改写、反解和混合表示的泛化。"
        "期望值由 `eval/expected.py` 独立计算。",
        "",
        f"- 生成时间：{results['meta']['generated_at']}",
        f"- 题量：{len(questions)}",
        f"- 综合平均分：**{summary['avg_score']:.4f}**（严格 {summary['strict_accuracy']:.1%}）",
        f"- 数值准确率：{summary['numeric_accuracy']}",
        f"- 公式准确率：{summary['formula_accuracy']}",
        f"- 页码准确率：{summary['source_accuracy']}",
        f"- P50 / P95：{summary['p50_ms']:.1f} / {summary['p95_ms']:.1f} ms",
        "",
        "## 逐题",
        "",
        "| id | 问题 | 期望 | 实际 | 分数 |",
        "|---|---|---|---|---:|",
    ]
    for r in records:
        exp = f"{r.get('expected_formula')} = {r.get('expected_value')} {r.get('expected_unit')}"
        act = f"{r.get('actual_response')}/{r.get('actual_formula')} = {r.get('actual_value')} {r.get('actual_unit')}"
        lines.append(f"| {r['id']} | {r['question'][:46]} | {exp[:34]} | {act[:34]} | {r['score']:.3f} |")
    lines += ["", "## 失败案例", ""]
    if results["failures"]:
        for r in results["failures"]:
            lines.append(f"- **{r['id']}** {r['question']}：期望 {r.get('expected_response')} / "
                         f"{r.get('expected_formula')} = {r.get('expected_value')}，实际 "
                         f"{r.get('actual_response')} / {r.get('actual_formula')} = {r.get('actual_value')}；"
                         f"分数 {r['score']:.3f}。")
    else:
        lines.append("无。")
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"挑战集：{len(questions)} 题，均分 {summary['avg_score']:.4f}，"
          f"严格 {summary['strict_accuracy']:.1%}，P50 {summary['p50_ms']:.1f} ms")
    print(f"输出：{R_PATH}")
    print(f"报告：{REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
