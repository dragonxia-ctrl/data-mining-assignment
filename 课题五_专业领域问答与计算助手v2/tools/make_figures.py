# -*- coding: utf-8 -*-
"""生成报告图表（matplotlib，静态 PNG，供 Word 报告/评测报告引用）。

配色使用 dataviz 参考调色板的前三个已验证类别色（蓝/橙/青），
不依赖运行时主题；所有图在浅色纸张上阅读。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "eval" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
MAGENTA = "#e87ba4"
GRAY = "#8a8984"


def style_ax(ax):
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#b9b8b3")
    ax.spines["bottom"].set_color("#b9b8b3")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def pct(v):
    return "—" if v is None else f"{v * 100:.0f}%"


def save(fig, name: str):
    path = FIG_DIR / name
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"- {path}")


def fig_overall(results: Dict[str, Any]):
    system = results["system"]["summary"]
    naive = results["naive"]["summary"]
    retrieval = results["retrieval_only"]["summary"]
    metrics = [
        ("综合均分", "avg_score", 1.0),
        ("严格正确率", "strict_accuracy", 1.0),
        ("数值准确率", "numeric_accuracy", 1.0),
        ("页码准确率", "source_accuracy", 1.0),
        ("知识库外拒答", "refusal_accuracy", 1.0),
    ]
    labels = [m[0] for m in metrics]
    x = np.arange(len(metrics))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    style_ax(ax)
    for i, (name, summary, color) in enumerate([
        ("完整系统", system, BLUE), ("朴素基线", naive, ORANGE), ("检索基线", retrieval, AQUA),
    ]):
        vals = [float(summary.get(key) or 0) for _, key, _ in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=color,
                      edgecolor=SURFACE, linewidth=1.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("分数 / 比例", color=MUTED, fontsize=10)
    ax.set_title("60 题总体指标：完整系统 vs 两个基线", fontsize=13, color=INK, pad=12)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=9)
    save(fig, "fig_overall_scores.png")


def fig_categories(results: Dict[str, Any]):
    system = results["system"]["summary"]["categories"]
    naive = results["naive"]["summary"]["categories"]
    cats = ["numeric", "chain", "unit", "missing", "invalid", "formula", "concept",
            "out_of_scope", "adjacent", "adversarial", "multi_turn"]
    labels = ["数值", "链式", "单位", "缺参", "非法", "公式", "概念",
              "范围外", "相邻", "对抗", "多轮"]
    y = np.arange(len(cats))
    h = 0.36
    fig, ax = plt.subplots(figsize=(9.6, 7.2))
    style_ax(ax)
    for i, (name, summary, color) in enumerate([
        ("完整系统", system, BLUE), ("朴素基线", naive, ORANGE),
    ]):
        vals = [float((summary.get(c) or {}).get("avg_score") or 0) for c in cats]
        bars = ax.barh(y + (i - 0.5) * h, vals, h, label=name, color=color,
                       edgecolor=SURFACE, linewidth=1.2)
        for bar, v in zip(bars, vals):
            if v > 0.005:
                ax.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.2f}",
                        va="center", fontsize=7.5, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(0, 1.10)
    ax.invert_yaxis()
    ax.set_title("分类平均分：完整系统 vs 朴素基线", fontsize=13, color=INK, pad=12)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.10), fontsize=9)
    save(fig, "fig_category_scores.png")


def fig_llm(results: Dict[str, Any], llm: Dict[str, Any]):
    system = results["system"]["summary"]
    cb = (llm.get("modes", {}).get("closed_book", {}) or {}).get("summary", {})
    rag = (llm.get("modes", {}).get("rag", {}) or {}).get("summary", {})
    metrics = [("综合均分", "avg_score"), ("严格正确率", "strict_accuracy"),
               ("数值准确率", "numeric_accuracy"), ("页码准确率", "source_accuracy"),
               ("知识库外拒答", "refusal_accuracy")]
    labels = [m[0] for m in metrics]
    x = np.arange(len(metrics))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    style_ax(ax)
    for i, (name, summary, color) in enumerate([
        ("本系统", system, BLUE), ("通用 LLM（closed-book）", cb, ORANGE),
        ("通用 LLM（RAG）", rag, AQUA),
    ]):
        vals = [float(summary.get(key) or 0) for _, key in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=color,
                      edgecolor=SURFACE, linewidth=1.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("分数 / 比例", color=MUTED, fontsize=10)
    ax.set_title("与通用大模型的 60 题对比", fontsize=13, color=INK, pad=12)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8.5)
    save(fig, "fig_llm_comparison.png")


def fig_ablation(results: Dict[str, Any]):
    rows = [("完整系统", results["full"]["summary"]["avg_score"], BLUE),
            ("去图扩展", results["no_graph"]["summary"]["avg_score"], ORANGE),
            ("去求解器", results["no_solver"]["summary"]["avg_score"], ORANGE),
            ("去 TF-IDF", results["no_tfidf"]["summary"]["avg_score"], ORANGE)]
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    style_ax(ax)
    bars = ax.bar(np.arange(len(rows)), vals, 0.55, color=colors, edgecolor=SURFACE, linewidth=1.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(np.arange(len(rows)))
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("综合平均分", color=MUTED, fontsize=10)
    ax.set_title("消融实验：各组件对总分的贡献", fontsize=13, color=INK, pad=12)
    save(fig, "fig_ablation.png")


def fig_latency(results: Dict[str, Any], llm: Dict[str, Any]):
    rows = [
        ("本系统", results["system"]["summary"], BLUE),
        ("朴素基线", results["naive"]["summary"], ORANGE),
        ("检索基线", results["retrieval_only"]["summary"], AQUA),
        ("LLM RAG", (llm.get("modes", {}).get("rag", {}) or {}).get("summary", {}), YELLOW),
    ]
    metrics = [("P50", "p50_ms"), ("P95", "p95_ms"), ("P99", "p99_ms")]
    x = np.arange(len(metrics))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    style_ax(ax)
    for i, (name, summary, color) in enumerate(rows):
        vals = [max(0.01, float(summary.get(key) or 0.01)) for _, key in metrics]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=name, color=color,
                      edgecolor=SURFACE, linewidth=1.2)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.12, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=9.5)
    ax.set_ylabel("延迟（ms，对数轴）", color=MUTED, fontsize=10)
    ax.set_title("端到端延迟分布", fontsize=13, color=INK, pad=12)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8.5)
    save(fig, "fig_latency.png")


def fig_retrieval(retrieval: Dict[str, Any]):
    s = retrieval["full"]["summary"]
    metrics = [("Recall@1", s["recall@1"]), ("Recall@3", s["recall@3"]),
               ("Recall@5", s["recall@5"]), ("MRR", s["mrr"]), ("nDCG@5", s["ndcg@5"])]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    style_ax(ax)
    bars = ax.bar([m[0] for m in metrics], [m[1] for m in metrics], 0.52,
                  color=BLUE, edgecolor=SURFACE, linewidth=1.5)
    for bar, (_, v) in zip(bars, metrics):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("指标值", color=MUTED, fontsize=10)
    ax.set_title("公式检索质量（51 道有期望公式的题）", fontsize=13, color=INK, pad=12)
    save(fig, "fig_retrieval.png")


def fig_centrality(build: Dict[str, Any]):
    rankings = (build.get("centrality_top") or [])[:15]
    if not rankings:
        return
    names = [str(r["node"]).replace("FORMULA:", "").replace("VAR:", "") for r in rankings]
    vals = [float(r["score"]) for r in rankings]
    types = [r.get("type", "UNKNOWN") for r in rankings]
    color_map = {"FORMULA": BLUE, "VARIABLE": ORANGE, "CONDITION": AQUA,
                 "SOURCE": YELLOW, "CATEGORY": MAGENTA, "UNIT": GRAY}
    colors = [color_map.get(t, GRAY) for t in types]
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    style_ax(ax)
    y = np.arange(len(names))
    bars = ax.barh(y, vals, 0.55, color=colors, edgecolor=SURFACE, linewidth=1.2)
    for bar, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=7.5, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([n[:34] for n in names], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("度中心性", color=MUTED, fontsize=10)
    ax.set_title("Semantica 度中心性 Top 15", fontsize=13, color=INK, pad=12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in color_map.values()]
    ax.legend(handles, list(color_map.keys()), frameon=False, fontsize=8,
              loc="lower right")
    save(fig, "fig_centrality.png")


def fig_graph():
    """用按类别排序的邻接矩阵展示公式相关关系，比力导向图更易读。"""
    kg = load(ROOT / "data" / "knowledge" / "kg.json")
    if not kg.get("entities"):
        return
    formulas = {str(e["id"]): e for e in kg["entities"] if e.get("type") == "FORMULA"}
    cat_order = {"曝光": 0, "滤镜": 1, "闪光": 2, "拍摄": 3, "景深": 4, "微距": 5, "画幅": 6, "衍射": 7}
    order = sorted(formulas, key=lambda fid: (
        cat_order.get(formulas[fid].get("metadata", {}).get("category", ""), 99),
        formulas[fid].get("name", ""),
    ))
    idx = {fid: i for i, fid in enumerate(order)}
    n = len(order)
    mat = np.zeros((n, n))
    for r in kg.get("relationships", []):
        if r.get("type") == "RELATED_TO":
            a, b = str(r.get("source")), str(r.get("target"))
            if a in idx and b in idx:
                mat[idx[a], idx[b]] = 1
                mat[idx[b], idx[a]] = 1
    labels = []
    for fid in order:
        name = str(formulas[fid].get("name", fid))
        labels.append(name[:15])
    fig, ax = plt.subplots(figsize=(10.2, 9.0))
    ax.set_facecolor(SURFACE)
    fig.set_facecolor(SURFACE)
    im = ax.imshow(mat, cmap="Blues", interpolation="nearest", vmin=0, vmax=1)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=6.5, color=MUTED)
    ax.set_yticklabels(labels, fontsize=6.5, color=MUTED)
    # 类别分隔线
    cats = [formulas[fid].get("metadata", {}).get("category", "") for fid in order]
    for i in range(1, n):
        if cats[i] != cats[i - 1]:
            ax.axhline(i - 0.5, color="#ffffff", linewidth=2.5)
            ax.axvline(i - 0.5, color="#ffffff", linewidth=2.5)
    ax.set_title("32 张公式卡的相关关系矩阵（按类别排序）", fontsize=13, color=INK, pad=12)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, "fig_formula_graph.png")


def fig_architecture():
    fig, ax = plt.subplots(figsize=(11.0, 7.2))
    ax.set_facecolor(SURFACE)
    fig.set_facecolor(SURFACE)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#ffffff",
                             linewidth=2.0, alpha=0.14, zorder=1)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top",
                fontsize=10.5, color=INK, weight="bold", zorder=2)
        ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top",
                fontsize=7.8, color=MUTED, zorder=2, linespacing=1.5)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#6f8fa6", lw=1.5), zorder=3)

    box(0.3, 4.9, 2.0, 1.5, "用户问题", "自然语言\n中文/符号/单位", BLUE)
    box(2.7, 4.9, 2.2, 1.5, "CLI / Agent", "工具注册 · 规划\n重试 · 轨迹 JSONL", ORANGE)
    box(5.3, 4.9, 2.2, 1.5, "解析器", "目标/意图/数值\n单位 → 规范单位", AQUA)
    box(7.9, 4.9, 2.7, 1.5, "检索器", "别名/变量 + BM25\n+ 字符 TF-IDF + 图扩展", YELLOW)
    box(2.7, 2.9, 2.4, 1.5, "求解器", "前向链式\n单变量数值反解", BLUE)
    box(5.5, 2.9, 2.2, 1.5, "安全求值", "AST 白名单\n范围/条件/单位", ORANGE)
    box(8.1, 2.9, 2.5, 1.5, "渲染 + 自校验", "结论/过程/出处\n重算 · 引文 · 页码", AQUA)
    box(0.3, 0.7, 3.4, 1.6, "Semantica 知识层", "GraphBuilder · ContextGraph\nProvenanceManager · 导出器", AQUA)
    box(4.0, 0.7, 3.2, 1.6, "数据层", "30 页资料汇编\n32 张公式卡 + 来源元数据", ORANGE)
    box(7.6, 0.7, 3.0, 1.6, "评测层", "60 题 + 独立期望值\n基线/消融/鲁棒性", BLUE)

    arrow(2.3, 5.65, 2.7, 5.65)
    arrow(4.9, 5.65, 5.3, 5.65)
    arrow(7.5, 5.65, 7.9, 5.65)
    arrow(9.2, 4.9, 9.2, 4.4)
    arrow(7.9, 3.65, 7.7, 3.65)
    arrow(5.5, 3.65, 5.1, 3.65)
    arrow(3.9, 3.65, 3.9, 4.05)
    arrow(9.2, 4.4, 9.35, 4.4)
    arrow(1.9, 2.9, 1.9, 2.3)
    arrow(4.0, 2.9, 4.0, 2.3)
    arrow(9.2, 2.9, 9.2, 2.3)
    ax.text(5.5, 6.9, "摄影光学与曝光计算助手：系统架构", ha="center",
            fontsize=15, color=INK, weight="bold")
    save(fig, "fig_architecture.png")


def fig_pipeline():
    stages = [
        ("① 读进来", "FileIngestor\nTextSplitter", "30 页 Markdown → 57 分块\n保留页码/章节/来源标记"),
        ("② 提炼", "规则抽取器", "公式/变量/单位/条件\n来源/类别/常数"),
        ("③ 连成网", "GraphBuilder\n+ EntityResolver", "214 实体 / 427 关系\n合并同义变量、保留别名"),
        ("④ 用起来", "ContextGraph\nProvenanceManager", "邻居/路径/决策审计\n公式→页码→引文血链"),
    ]
    fig, ax = plt.subplots(figsize=(11.0, 3.6))
    ax.set_facecolor(SURFACE)
    fig.set_facecolor(SURFACE)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    colors = [BLUE, ORANGE, AQUA, YELLOW]
    for i, (title, comp, desc) in enumerate(stages):
        x = 0.25 + i * 2.95
        rect = plt.Rectangle((x, 0.45), 2.65, 2.5, facecolor=colors[i], alpha=0.14,
                             edgecolor="#ffffff", linewidth=2)
        ax.add_patch(rect)
        ax.text(x + 1.325, 2.62, title, ha="center", va="top", fontsize=12,
                color=INK, weight="bold")
        ax.text(x + 1.325, 2.1, comp, ha="center", va="top", fontsize=9,
                color=colors[i], weight="bold", linespacing=1.4)
        ax.text(x + 1.325, 1.25, desc, ha="center", va="top", fontsize=8,
                color=MUTED, linespacing=1.5)
        if i < 3:
            ax.annotate("", xy=(x + 2.95, 1.7), xytext=(x + 2.65, 1.7),
                        arrowprops=dict(arrowstyle="->", color="#6f8fa6", lw=1.8))
    ax.text(6.0, 3.35, "Semantica 四阶段流水线与本项目落地", ha="center",
            fontsize=15, color=INK, weight="bold")
    save(fig, "fig_pipeline.png")


def main() -> int:
    results = load(ROOT / "eval" / "results.json")
    llm = load(ROOT / "eval" / "llm_results.json")
    ablation = load(ROOT / "eval" / "ablation_results.json")
    retrieval = load(ROOT / "eval" / "retrieval_results.json")
    build = load(ROOT / "data" / "knowledge" / "build_report.json")
    if not results:
        print("缺少 eval/results.json，请先运行 python eval/run_eval.py")
        return 2
    fig_overall(results)
    fig_categories(results)
    if llm:
        fig_llm(results, llm)
        fig_latency(results, llm)
    else:
        fig_latency(results, {})
    if ablation:
        fig_ablation(ablation)
    if retrieval:
        fig_retrieval(retrieval)
    if build:
        fig_centrality(build)
    fig_graph()
    fig_architecture()
    fig_pipeline()
    print(f"图表目录：{FIG_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
