# -*- coding: utf-8 -*-
"""公式检索评测：Recall@1/3/5、MRR、nDCG@5，以及图扩展消融。"""
from __future__ import annotations

import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from src.jsonutil import dumps as json_dumps  # noqa: E402
from src.services import AssistantService  # noqa: E402

QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RESULTS_PATH = EVAL_DIR / "retrieval_results.json"
REPORT_PATH = EVAL_DIR / "retrieval_report.md"


def _relevant(q: Dict[str, Any]) -> set:
    out = set(q.get("expected_formula_ids") or [])
    if q.get("expected_formula"):
        out.add(q["expected_formula"])
    return out


def _metrics(rank: Optional[int], k: int) -> Dict[str, float]:
    hit = 1.0 if rank is not None and rank <= k else 0.0
    mrr = 1.0 / rank if rank else 0.0
    ndcg = (1.0 / math.log2(rank + 1)) if rank else 0.0
    return {"hit": hit, "mrr": mrr, "ndcg": ndcg}


def evaluate(service: AssistantService, questions: List[Dict[str, Any]],
             retriever: Any, label: str) -> Dict[str, Any]:
    rows = []
    for q in questions:
        rel = _relevant(q)
        if not rel:
            continue
        results = retriever.score(q["question"], top_k=5)
        ids = [r["formula_id"] for r in results]
        rank = None
        for i, fid in enumerate(ids, 1):
            if fid in rel:
                rank = i
                break
        rows.append({
            "id": q["id"], "category": q["category"], "question": q["question"],
            "relevant": sorted(rel), "top5": ids, "rank": rank,
            "top_score": results[0]["score"] if results else 0.0,
            "top_formula": ids[0] if ids else None,
        })
    n = len(rows)
    summary = {
        "label": label, "n": n,
        "recall@1": round(sum(1 for r in rows if r["rank"] == 1) / n, 6) if n else 0.0,
        "recall@3": round(sum(1 for r in rows if r["rank"] and r["rank"] <= 3) / n, 6) if n else 0.0,
        "recall@5": round(sum(1 for r in rows if r["rank"] and r["rank"] <= 5) / n, 6) if n else 0.0,
        "mrr": round(statistics.mean(1 / r["rank"] if r["rank"] else 0.0 for r in rows), 6) if n else 0.0,
        "ndcg@5": round(statistics.mean(1 / math.log2(r["rank"] + 1) if r["rank"] else 0.0 for r in rows), 6) if n else 0.0,
    }
    cats: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r)
    summary["categories"] = {
        cat: {
            "n": len(items),
            "recall@1": round(sum(1 for r in items if r["rank"] == 1) / len(items), 6),
            "recall@3": round(sum(1 for r in items if r["rank"] and r["rank"] <= 3) / len(items), 6),
            "mrr": round(statistics.mean(1 / r["rank"] if r["rank"] else 0.0 for r in items), 6),
        }
        for cat, items in sorted(cats.items())
    }
    return {"summary": summary, "rows": rows}


def main() -> int:
    if not QUESTIONS_PATH.exists():
        print("缺少 eval/questions.jsonl", file=sys.stderr)
        return 2
    questions = [json.loads(x) for x in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
    service = AssistantService(ROOT)
    if not service.kb.kg.get("entities"):
        print("知识库为空，请先运行 python main.py build", file=sys.stderr)
        return 2

    full = evaluate(service, questions, service.retriever, "full")
    # 图扩展消融：把检索器的 kb 置空（BM25 + TF-IDF + 别名仍在）
    no_graph_retriever = service.retriever
    old_kb = no_graph_retriever.kb
    no_graph_retriever.kb = None
    try:
        no_graph = evaluate(service, questions, no_graph_retriever, "no_graph")
    finally:
        no_graph_retriever.kb = old_kb

    # 拒绝阈值参考：范围外题目的最高检索分
    oos = [q for q in questions if q["category"] in {"out_of_scope", "adjacent"}]
    oos_scores = []
    for q in oos:
        rows = service.retriever.score(q["question"], top_k=1)
        oos_scores.append(rows[0]["score"] if rows else 0.0)
    ins = [r for r in full["rows"] if r["category"] not in {"out_of_scope", "adjacent"}]
    in_scores = [r["top_score"] for r in ins]

    results = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_questions": len(questions),
            "n_retrieval_questions": full["summary"]["n"],
            "method": "别名/变量/关键词 + BM25 + 字符 TF-IDF + ContextGraph 图扩展",
        },
        "full": full,
        "no_graph": no_graph,
        "refusal_scores": {
            "out_of_scope_max": round(max(oos_scores), 6) if oos_scores else None,
            "out_of_scope_mean": round(statistics.mean(oos_scores), 6) if oos_scores else None,
            "in_domain_min": round(min(in_scores), 6) if in_scores else None,
            "in_domain_mean": round(statistics.mean(in_scores), 6) if in_scores else None,
        },
    }
    RESULTS_PATH.write_text(json_dumps(results), encoding="utf-8")
    _write_report(results)
    s = full["summary"]
    print(f"检索评测：n={s['n']} Recall@1={s['recall@1']:.3f} Recall@3={s['recall@3']:.3f} "
          f"Recall@5={s['recall@5']:.3f} MRR={s['mrr']:.3f} nDCG@5={s['ndcg@5']:.3f}")
    print(f"无图扩展：Recall@1={no_graph['summary']['recall@1']:.3f} MRR={no_graph['summary']['mrr']:.3f}")
    print(f"输出：{RESULTS_PATH}")
    print(f"报告：{REPORT_PATH}")
    return 0


def _write_report(results: Dict[str, Any]) -> None:
    f = results["full"]["summary"]
    g = results["no_graph"]["summary"]
    rs = results["refusal_scores"]
    lines = [
        "# 公式检索评测报告",
        "",
        f"- 生成时间：{results['meta']['generated_at']}",
        f"- 方法：{results['meta']['method']}",
        f"- 有期望公式的题目：{results['meta']['n_retrieval_questions']} / {results['meta']['n_questions']}",
        "",
        "## 总体指标",
        "",
        "| 指标 | 完整检索 | 去掉图扩展 |",
        "|---|---:|---:|",
        f"| Recall@1 | {f['recall@1']:.4f} | {g['recall@1']:.4f} |",
        f"| Recall@3 | {f['recall@3']:.4f} | {g['recall@3']:.4f} |",
        f"| Recall@5 | {f['recall@5']:.4f} | {g['recall@5']:.4f} |",
        f"| MRR | {f['mrr']:.4f} | {g['mrr']:.4f} |",
        f"| nDCG@5 | {f['ndcg@5']:.4f} | {g['ndcg@5']:.4f} |",
        "",
        "## 分类 Recall@1 / MRR",
        "",
        "| 类别 | n | Recall@1 | Recall@3 | MRR |",
        "|---|---:|---:|---:|---:|",
    ]
    for cat, row in f["categories"].items():
        lines.append(f"| {cat} | {row['n']} | {row['recall@1']:.4f} | {row['recall@3']:.4f} | {row['mrr']:.4f} |")
    lines += [
        "",
        "## 拒答阈值参考",
        "",
        f"- 范围外题目（out_of_scope + adjacent）最高检索分：{rs['out_of_scope_max']}，均值 {rs['out_of_scope_mean']}",
        f"- 范围内题目最低检索分：{rs['in_domain_min']}，均值 {rs['in_domain_mean']}",
        "",
        "系统使用 `RETRIEVAL_MIN_SCORE` 与“无目标/无标记”规则共同拒答；检索分只是其中一道门槛，"
        "不是唯一判据。",
        "",
        "## 复现",
        "",
        "```bash",
        "python main.py build",
        "python eval/run_retrieval_eval.py",
        "```",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
