# -*- coding: utf-8 -*-
"""消融实验：完整系统 vs 去图扩展 / 去求解器 / 去字符 TF-IDF。"""
from __future__ import annotations

import json
import sys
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
from src.solver import SolveResult  # noqa: E402
from run_eval import aggregate, run_system  # noqa: E402

QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RESULTS_PATH = EVAL_DIR / "ablation_results.json"
REPORT_PATH = EVAL_DIR / "ablation_report.md"


def _run(service: AssistantService, questions: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    records = run_system(service, questions, use_agent=False)
    summary = aggregate(records)
    return {"label": label, "summary": summary,
            "failures": [{"id": r["id"], "category": r["category"], "score": r["score"],
                          "question": r["question"]} for r in records if r["score"] < 0.999999]}


def main() -> int:
    questions = [json.loads(x) for x in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
    service = AssistantService(ROOT)
    if not service.kb.kg.get("entities"):
        print("知识库为空，请先运行 python main.py build", file=sys.stderr)
        return 2

    results: Dict[str, Any] = {"meta": {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_questions": len(questions),
        "note": "同一 60 题、同一评分脚本；每次只关闭一个组件。",
    }}

    results["full"] = _run(service, questions, "full")

    # 去图扩展
    old_cg = service.kb.cg
    old_retriever_kb = service.retriever.kb
    service.kb.cg = None
    service.retriever.kb = None
    try:
        results["no_graph"] = _run(service, questions, "no_graph")
    finally:
        service.kb.cg = old_cg
        service.retriever.kb = old_retriever_kb

    # 去求解器
    original_solve = service.solver.solve
    def disabled_solve(target, known, units=None, preferred_formula=None, max_depth=4):
        return SolveResult(False, target, error="求解器已禁用（消融）", error_code="disabled")
    service.solver.solve = disabled_solve  # type: ignore[assignment]
    try:
        results["no_solver"] = _run(service, questions, "no_solver")
    finally:
        service.solver.solve = original_solve  # type: ignore[assignment]

    # 去字符 TF-IDF
    original_tfidf_scores = service.retriever.tfidf.scores
    service.retriever.tfidf.scores = lambda query: [0.0] * len(service.retriever.cards)  # type: ignore[assignment]
    try:
        results["no_tfidf"] = _run(service, questions, "no_tfidf")
    finally:
        service.retriever.tfidf.scores = original_tfidf_scores  # type: ignore[assignment]

    RESULTS_PATH.write_text(json_dumps(results), encoding="utf-8")
    _write_report(results)
    print("消融完成：")
    for key in ("full", "no_graph", "no_solver", "no_tfidf"):
        s = results[key]["summary"]
        print(f"  {key:10} avg={s['avg_score']:.4f} strict={s['strict_accuracy']:.3f} "
              f"p50={s['p50_ms']:.1f}ms")
    print(f"输出：{RESULTS_PATH}")
    print(f"报告：{REPORT_PATH}")
    return 0


def _write_report(results: Dict[str, Any]) -> None:
    full = results["full"]["summary"]
    lines = [
        "# 消融实验报告",
        "",
        f"- 生成时间：{results['meta']['generated_at']}",
        f"- 题量：{results['meta']['n_questions']}",
        "- 说明：每次只关闭一个组件，其余流程与评分不变。",
        "",
        "| 配置 | 综合均分 | 严格正确率 | 数值准确率 | 页码准确率 | P50（ms） | Δ均分 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in [("full", "完整系统"), ("no_graph", "去图扩展"),
                       ("no_solver", "去跨公式求解器"), ("no_tfidf", "去字符 TF-IDF")]:
        s = results[key]["summary"]
        delta = s["avg_score"] - full["avg_score"]
        lines.append(
            f"| {label} | {s['avg_score']:.4f} | {s['strict_accuracy']:.3f} | "
            f"{_p(s['numeric_accuracy'])} | {_p(s['source_accuracy'])} | {s['p50_ms']:.1f} | "
            f"{delta:+.4f} |"
        )
    lines += [
        "",
        "## 解释",
        "",
        "- 去图扩展主要影响概念检索、公式邻居上下文与出处血链；在 60 题上公式别名信号很强，"
        "因此均分变化有限，但图仍是 ContextGraph/Provenance/路径查询的基础。",
        "- 去求解器后，chain 类题目与反解类题目无法完成，均分下降最明显；这说明“会查公式”"
        "不等于“会算”，跨公式链式/反解是计算助手的核心增量。",
        "- 去字符 TF-IDF 后，中文改写与近义表达的召回下降；别名仍能覆盖大部分标准问法。",
        "",
        "## 失败案例（去求解器，节选）",
        "",
        "| id | 类别 | 问题 | 分数 |",
        "|---|---|---|---:|",
    ]
    for r in results["no_solver"]["failures"][:15]:
        lines.append(f"| {r['id']} | {r['category']} | {str(r['question'])[:60]} | {r['score']:.3f} |")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def _p(v):
    return "—" if v is None else f"{v * 100:.1f}%"


if __name__ == "__main__":
    sys.exit(main())
