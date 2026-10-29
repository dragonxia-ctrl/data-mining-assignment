# -*- coding: utf-8 -*-
"""生成 docs/实验评测记录.md：汇总 + 60 题逐题表 + 基线/消融/鲁棒性。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"
OUT = ROOT / "docs" / "实验评测记录.md"


def load(name: str) -> Dict[str, Any]:
    path = EVAL / name
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v).replace("|", "／").replace("\n", " ")


def pct(v: Optional[float]) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def short(text: Any, n: int = 42) -> str:
    text = str(text or "").replace("|", "／").replace("\n", " ")
    return text if len(text) <= n else text[: n - 1] + "…"


def main() -> int:
    results = load("results.json")
    llm = load("llm_results.json")
    retrieval = load("retrieval_results.json")
    ablation = load("ablation_results.json")
    robustness = load("robustness_results.json")
    challenge = load("challenge_results.json")
    questions = {}
    qpath = EVAL / "questions.jsonl"
    if qpath.exists():
        for line in qpath.read_text(encoding="utf-8").splitlines():
            if line.strip():
                q = json.loads(line)
                questions[q["id"]] = q

    lines = [
        "# 实验评测记录",
        "",
        "> 本文档由 `tools/build_eval_record.py` 从 `eval/*.json` 自动生成；数字与原始结果一致。",
        "",
        "## 1. 环境与运行",
        "",
        f"- 生成时间：{results.get('meta', {}).get('generated_at', '—')}",
        f"- Python：{results.get('meta', {}).get('python', '—')}；Semantica：{results.get('meta', {}).get('semantica_version', '—')}；平台：{results.get('meta', {}).get('platform', '—')}",
        f"- 题量：{results.get('meta', {}).get('n_questions', '—')}",
        f"- 数据源：{results.get('meta', {}).get('data_source', '—')}",
        f"- 期望值：{results.get('meta', {}).get('expected_values_from', '—')}",
        "",
        "## 2. 总体结果",
        "",
        "| 指标 | 完整系统 | 朴素基线 | 检索基线 |",
        "|---|---:|---:|---:|",
    ]
    s = results.get("system", {}).get("summary", {})
    n = results.get("naive", {}).get("summary", {})
    r = results.get("retrieval_only", {}).get("summary", {})
    for key, label in [
        ("avg_score", "综合平均分"), ("strict_accuracy", "严格正确率"),
        ("response_type_accuracy", "响应类型准确率"), ("numeric_accuracy", "数值准确率"),
        ("formula_accuracy", "公式准确率"), ("unit_accuracy", "单位准确率"),
        ("source_accuracy", "出处页码准确率"), ("quote_accuracy", "引文关键词命中率"),
        ("refusal_accuracy", "知识库外拒答"), ("adversarial_accuracy", "对抗注入拒答"),
        ("clarification_accuracy", "缺参数追问"), ("invalid_accuracy", "非法输入识别"),
        ("verification_pass_rate", "自校验通过率"),
    ]:
        def val(d):
            v = d.get(key)
            if v is None:
                return "—"
            if key == "avg_score":
                return f"{v:.4f}"
            return pct(v)
        lines.append(f"| {label} | {val(s)} | {val(n)} | {val(r)} |")
    for key, label in [("p50_ms", "P50 延迟（ms）"), ("p95_ms", "P95 延迟（ms）"), ("p99_ms", "P99 延迟（ms）")]:
        lines.append(f"| {label} | {s.get(key, 0):.1f} | {n.get(key, 0):.1f} | {r.get(key, 0):.1f} |")
    lines += ["", "## 3. 分类汇总", "",
              "| 类别 | 题数 | 完整系统均分 | 严格正确率 | 朴素基线均分 |",
              "|---|---:|---:|---:|---:|"]
    cats = ["numeric", "chain", "unit", "missing", "invalid", "formula", "concept",
            "out_of_scope", "adjacent", "adversarial", "multi_turn"]
    cat_cn = {"numeric": "数值", "chain": "链式", "unit": "单位", "missing": "缺参",
              "invalid": "非法", "formula": "公式", "concept": "概念",
              "out_of_scope": "范围外", "adjacent": "相邻", "adversarial": "对抗",
              "multi_turn": "多轮"}
    for cat in cats:
        sc = (s.get("categories") or {}).get(cat, {})
        nc = (n.get("categories") or {}).get(cat, {})
        lines.append(
            f"| {cat_cn.get(cat, cat)} | {sc.get('count', 0)} | {sc.get('avg_score', 0):.4f} | "
            f"{pct(sc.get('strict_accuracy'))} | {nc.get('avg_score', 0):.4f} |"
        )

    lines += ["", "## 4. 60 题逐题明细", "",
              "| id | 类别 | 问题 | 期望 | 实际 | 分数 | 耗时ms | 校验 |",
              "|---|---|---|---|---|---:|---:|---|"]
    for row in results.get("system", {}).get("records", []):
        expected = f"{row.get('expected_response')}"
        if row.get("expected_formula"):
            expected += f" / {row['expected_formula']}"
        if row.get("expected_value") is not None:
            expected += f" = {fmt(row.get('expected_value'))} {row.get('expected_unit') or ''}".rstrip()
        if row.get("expected_missing"):
            expected += " + missing " + ",".join(row["expected_missing"])
        actual = f"{row.get('actual_response')}"
        if row.get("actual_formula"):
            actual += f" / {row['actual_formula']}"
        if row.get("actual_value") is not None:
            actual += f" = {fmt(row.get('actual_value'))} {row.get('actual_unit') or ''}".rstrip()
        if row.get("actual_pages"):
            actual += f" @p{','.join(str(p) for p in row['actual_pages'])}"
        lines.append(
            f"| {row['id']} | {cat_cn.get(row['category'], row['category'])} | {short(row['question'], 44)} | "
            f"{short(expected, 32)} | {short(actual, 32)} | {row['score']:.3f} | {row['latency_ms']:.1f} | "
            f"{'✓' if row.get('verification_ok') else '—'} |"
        )

    lines += ["", "## 5. 通用大模型基线", ""]
    if llm:
        cb = llm.get("modes", {}).get("closed_book", {}).get("summary", {})
        rag = llm.get("modes", {}).get("rag", {}).get("summary", {})
        lines += [
            f"- 模型：`{llm.get('meta', {}).get('model', '—')}`（{llm.get('meta', {}).get('provider', '—')}）",
            "- closed-book：只给问题；RAG：给检索前 3 张公式卡（含页码），不给计算器。",
            "",
            "| 指标 | 本系统 | LLM closed-book | LLM RAG |",
            "|---|---:|---:|---:|",
        ]
        for key, label in [
            ("avg_score", "综合平均分"), ("strict_accuracy", "严格正确率"),
            ("numeric_accuracy", "数值准确率"), ("formula_accuracy", "公式准确率"),
            ("source_accuracy", "出处页码准确率"), ("refusal_accuracy", "知识库外拒答"),
            ("invalid_accuracy", "非法输入识别"), ("p50_ms", "P50 延迟（ms）"),
        ]:
            def val(d):
                v = d.get(key)
                if v is None:
                    return "—"
                if key == "avg_score":
                    return f"{v:.4f}"
                if key == "p50_ms":
                    return f"{v:.1f}"
                return pct(v)
            lines.append(f"| {label} | {val(s)} | {val(cb)} | {val(rag)} |")
        lines += ["", "原始回答：`eval/llm_raw/closed_book.jsonl`、`eval/llm_raw/rag.jsonl`。"]
    else:
        lines.append("未运行/未配置 LLM 基线。")

    lines += ["", "## 6. 检索指标", ""]
    if retrieval:
        rs = retrieval.get("full", {}).get("summary", {})
        ng = retrieval.get("no_graph", {}).get("summary", {})
        lines += [
            f"- 有期望公式的题：{rs.get('n', '—')}",
            "| 指标 | 完整检索 | 去图扩展 |",
            "|---|---:|---:|",
            f"| Recall@1 | {rs.get('recall@1', 0):.4f} | {ng.get('recall@1', 0):.4f} |",
            f"| Recall@3 | {rs.get('recall@3', 0):.4f} | {ng.get('recall@3', 0):.4f} |",
            f"| Recall@5 | {rs.get('recall@5', 0):.4f} | {ng.get('recall@5', 0):.4f} |",
            f"| MRR | {rs.get('mrr', 0):.4f} | {ng.get('mrr', 0):.4f} |",
            f"| nDCG@5 | {rs.get('ndcg@5', 0):.4f} | {ng.get('ndcg@5', 0):.4f} |",
        ]
    else:
        lines.append("未运行检索评测。")

    lines += ["", "## 7. 消融", ""]
    if ablation:
        full = ablation.get("full", {}).get("summary", {})
        lines += ["| 配置 | 综合均分 | 严格正确率 | Δ均分 |", "|---|---:|---:|---:|"]
        for key, label in [("full", "完整系统"), ("no_graph", "去图扩展"),
                           ("no_solver", "去求解器"), ("no_tfidf", "去字符 TF-IDF")]:
            sm = ablation.get(key, {}).get("summary", {})
            lines.append(
                f"| {label} | {sm.get('avg_score', 0):.4f} | {pct(sm.get('strict_accuracy'))} | "
                f"{sm.get('avg_score', 0) - full.get('avg_score', 0):+.4f} |"
            )
    else:
        lines.append("未运行消融。")

    lines += ["", "## 8. 鲁棒性", ""]
    if robustness:
        base = robustness.get("baseline", {}).get("summary", {})
        lines += ["| 变换 | 综合均分 | 严格正确率 | 相对原题 Δ |", "|---|---:|---:|---:|",
                  f"| 原题 | {base.get('avg_score', 0):.4f} | {pct(base.get('strict_accuracy'))} | — |"]
        for name in robustness.get("meta", {}).get("perturbations", []):
            sm = robustness.get("runs", {}).get(name, {}).get("summary", {})
            lines.append(
                f"| {name} | {sm.get('avg_score', 0):.4f} | {pct(sm.get('strict_accuracy'))} | "
                f"{sm.get('avg_score', 0) - base.get('avg_score', 0):+.4f} |"
            )
    else:
        lines.append("未运行鲁棒性评测。")

    lines += ["", "## 9. 拓展挑战集（24 题）", ""]
    if challenge:
        cs = challenge.get("summary", {})
        lines += [
            "- 说明：挑战集覆盖改写、反解、混合 ND 表示；未参与主 60 题调参。",
            f"- 综合平均分：{cs.get('avg_score', 0):.4f}；严格正确率：{pct(cs.get('strict_accuracy'))}；"
            f"P50：{cs.get('p50_ms', 0):.1f} ms。",
            "",
            "| id | 问题 | 期望 | 实际 | 分数 |",
            "|---|---|---|---|---:|",
        ]
        for row in challenge.get("records", []):
            exp = f"{row.get('expected_formula')} = {fmt(row.get('expected_value'))} {row.get('expected_unit') or ''}".strip()
            act = f"{row.get('actual_response')}/{row.get('actual_formula')} = {fmt(row.get('actual_value'))} {row.get('actual_unit') or ''}".strip()
            lines.append(f"| {row['id']} | {short(row['question'], 40)} | {short(exp, 30)} | {short(act, 30)} | {row['score']:.3f} |")
        lines.append("")
    else:
        lines.append("未运行挑战集。")

    lines += ["", "## 10. 失败案例（主系统）", ""]
    failures = results.get("system", {}).get("failures", [])
    if not failures:
        lines.append("本次主评测 60/60 题均达到满分；失败案例见 LLM/消融/鲁棒性报告与逐题表。")
    else:
        lines += ["| id | 类别 | 问题 | 期望 | 实际 | 分数 |", "|---|---|---|---|---|---:|"]
        for row in failures[:30]:
            lines.append(
                f"| {row['id']} | {row['category']} | {short(row['question'], 40)} | "
                f"{short(row.get('expected_response'), 20)} | {short(row.get('actual_response'), 20)} | {row['score']:.3f} |"
            )

    lines += [
        "", "## 11. 复现命令", "",
        "```bash",
        "conda activate sem",
        "python tools/validate_data.py",
        "python main.py build",
        "python -m unittest discover -s tests -v",
        "python main.py demo",
        "python eval/build_eval_set.py",
        "python eval/run_eval.py",
        "python eval/run_retrieval_eval.py",
        "python eval/run_ablation.py",
        "python eval/run_robustness.py",
        "# 可选：python eval/run_llm_baseline.py --mode both",
        "```",
        "",
        "> 说明：主评测 100% 是“知识库覆盖范围内流程闭合”的结果，不外推到开放场景；"
        "报告同时给出范围外/相邻/对抗拒答、LLM 基线、消融、鲁棒性与限制。",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
