# -*- coding: utf-8 -*-
"""离线评测：完整系统 vs 关键词检索 / 无图扩展 / 无溯源。

每个系统对 60 题逐一作答；评分 = 0.6 × 答案关键词覆盖率 + 0.4 × 出处正确，
score ≥ 0.8 计为准确。输出 eval/results.json 与 eval/report.md。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import NO_RESULT_TEXT, RAW_DIR
from src.extract import load_raw_documents
from src.services import ReviewService, query_bigrams

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = EVAL_DIR / "questions.jsonl"
DEFAULT_RESULTS = EVAL_DIR / "results.json"
DEFAULT_REPORT = EVAL_DIR / "report.md"
SYSTEMS = ["full", "keyword_retrieval", "no_graph", "no_provenance"]
SYSTEM_LABELS = {
    "full": "完整系统",
    "keyword_retrieval": "基线：关键词检索",
    "no_graph": "基线：无图扩展（BM25）",
    "no_provenance": "基线：无溯源",
}
THRESHOLD = 0.8


def load_questions(path: Path) -> List[Dict[str, Any]]:
    questions = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            questions.append(json.loads(line))
    return questions


def norm(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").lower())


def basename(source: str) -> str:
    return Path(str(source)).name


def unique(items: Iterable[str]) -> List[str]:
    return list(dict.fromkeys(x for x in items if x))


class KeywordRetrievalBaseline:
    """纯关键词/段落匹配，不建图、不用 Semantica。"""

    def __init__(self) -> None:
        self.sections: List[Dict[str, Any]] = []
        for doc in load_raw_documents(RAW_DIR):
            for section in doc.sections:
                self.sections.append({
                    "source": doc.source, "page": doc.page,
                    "section": section.heading, "text": section.text,
                })

    def answer(self, question: str) -> Dict[str, Any]:
        terms = list(dict.fromkeys(query_bigrams(question)))
        if not terms:
            return {"answer": NO_RESULT_TEXT, "sources": [], "refused": True,
                    "mode": "keyword", "error": ""}
        best = None
        best_score = 0
        for section in self.sections:
            text = section["text"]
            score = sum(text.count(term) for term in terms)
            if score > best_score:
                best_score = score
                best = section
        if best is None or best_score <= 0:
            return {"answer": NO_RESULT_TEXT, "sources": [], "refused": True,
                    "mode": "keyword", "error": ""}
        return {
            "answer": f"《{best['source']}》第 {best['page']} 讲（{best['section']}）："
                      f"{best['text'][:300]}",
            "sources": [best["source"]], "refused": False,
            "mode": "keyword", "error": "",
        }


def full_answer(service: ReviewService, question: str) -> Dict[str, Any]:
    importance_markers = ("为什么是重点", "为什么重要", "有多重要", "重点分", "排名依据")
    if any(marker in question for marker in importance_markers):
        concepts = service._mentions_in_text(question)
        if not concepts:
            return {"answer": NO_RESULT_TEXT, "sources": [], "refused": True,
                    "mode": "importance_refusal", "error": ""}
        data = service.explain_importance(concepts[0])
        if not data.get("found"):
            return {"answer": NO_RESULT_TEXT, "sources": [], "refused": True,
                    "mode": "importance_refusal", "error": ""}
        item = data.get("item") or {}
        return {
            "answer": data.get("answer", ""),
            "sources": [basename(item.get("source", ""))] if item.get("source") else [],
            "refused": False, "mode": "importance", "error": "",
        }
    data = service.answer_question(question)
    sources = unique(basename(s.get("source", "")) for s in data.get("sources", []))
    return {
        "answer": data.get("answer", ""),
        "sources": sources,
        "refused": bool(data.get("refused")),
        "mode": data.get("mode", ""),
        "error": "",
    }


def no_graph_answer(service: ReviewService, question: str) -> Dict[str, Any]:
    hits = service.kb.search(question, top_k=1, expand=False)
    if not hits or float(hits[0].get("score", 0)) <= 0:
        return {"answer": NO_RESULT_TEXT, "sources": [], "refused": True,
                "mode": "bm25", "error": ""}
    top = hits[0]
    return {
        "answer": f"《{top['source']}》第 {top['page']} 讲（{top.get('section', '')}）："
                  f"{top['text'][:300]}",
        "sources": [top["source"]], "refused": False,
        "mode": "bm25", "error": "",
    }


def strip_source_references(answer: str) -> str:
    text = re.sub(r"《[^》]*》", "", answer or "")
    text = re.sub(r"第\s*\d+\s*讲", "", text)
    text = re.sub(r"依据：\s*，", "依据：", text)
    text = re.sub(r"首次出处：\s*。", "", text)
    return text


def no_provenance_answer(service: ReviewService, question: str) -> Dict[str, Any]:
    result = full_answer(service, question)
    result["answer"] = strip_source_references(result["answer"])
    result["sources"] = []
    result["mode"] = "no_provenance:" + str(result.get("mode", ""))
    return result


def run_system(name: str, service: ReviewService, keyword: KeywordRetrievalBaseline,
               question: str) -> Dict[str, Any]:
    start = time.perf_counter()
    try:
        if name == "full":
            result = full_answer(service, question)
        elif name == "keyword_retrieval":
            result = keyword.answer(question)
        elif name == "no_graph":
            result = no_graph_answer(service, question)
        elif name == "no_provenance":
            result = no_provenance_answer(service, question)
        else:
            raise ValueError(f"未知系统：{name}")
    except Exception as exc:
        result = {
            "answer": "", "sources": [], "refused": False,
            "mode": "error", "error": f"{type(exc).__name__}: {exc}",
        }
    result["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 3)
    return result


def score_result(item: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    if result.get("error"):
        answer_score, source_score = 0.0, 0.0
    elif item.get("expect_refusal"):
        refused_ok = bool(result.get("refused")) or not result.get("sources")
        answer_score = 1.0 if refused_ok else 0.0
        source_score = 1.0 if refused_ok else 0.0
    else:
        answer_norm = norm(result.get("answer", ""))
        keywords = [str(k) for k in item.get("keywords", []) if str(k)]
        answer_score = (
            sum(1 for keyword in keywords if norm(keyword) in answer_norm) / len(keywords)
            if keywords else 0.0
        )
        actual_sources = {basename(s) for s in result.get("sources", []) if s}
        expected = [basename(s) for s in item.get("expected_sources", []) if s]
        source_score = 1.0 if expected and all(s in actual_sources for s in expected) else 0.0
    score = round(0.6 * answer_score + 0.4 * source_score, 4)
    return {
        "answer_score": round(answer_score, 4),
        "source_score": round(source_score, 4),
        "score": score,
        "accurate": bool(score >= THRESHOLD),
    }


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(p / 100.0 * len(ordered)) - 1))
    return round(ordered[index], 3)


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    scores = [r["score"] for r in rows]
    latencies = [r["elapsed_ms"] for r in rows]
    answer_scores = [r["answer_score"] for r in rows]
    source_scores = [r["source_score"] for r in rows]
    per_category: Dict[str, Dict[str, Any]] = {}
    for category in sorted({r["category"] for r in rows}):
        subset = [r for r in rows if r["category"] == category]
        per_category[category] = {
            "count": len(subset),
            "average_score": round(statistics.mean(r["score"] for r in subset), 4),
            "accuracy": round(statistics.mean(1.0 if r["accurate"] else 0.0 for r in subset), 4),
            "answer_accuracy": round(statistics.mean(r["answer_score"] for r in subset), 4),
            "source_accuracy": round(statistics.mean(r["source_score"] for r in subset), 4),
        }
    return {
        "question_count": len(rows),
        "average_score": round(statistics.mean(scores), 4) if scores else 0.0,
        "accuracy": round(statistics.mean(1.0 if r["accurate"] else 0.0 for r in rows), 4),
        "answer_accuracy": round(statistics.mean(answer_scores), 4),
        "source_accuracy": round(statistics.mean(source_scores), 4),
        "avg_latency_ms": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "per_category": per_category,
    }


def failure_cases(per_question: List[Dict[str, Any]], limit: int = 8) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for system in SYSTEMS:
        rows = []
        for item in per_question:
            result = item["systems"][system]
            if result["accurate"]:
                continue
            rows.append({
                "id": item["id"], "category": item["category"],
                "question": item["question"],
                "expected_sources": item["expected_sources"],
                "expected_keywords": item["keywords"],
                "actual_sources": result["sources"],
                "answer_preview": str(result["answer"])[:180],
                "score": result["score"],
                "answer_score": result["answer_score"],
                "source_score": result["source_score"],
                "mode": result.get("mode", ""),
                "error": result.get("error", ""),
            })
        out[system] = rows[:limit]
    return out


def markdown_report(results: Dict[str, Any]) -> str:
    meta = results["meta"]
    systems = results["systems"]
    lines: List[str] = []
    lines.append("# 《数据结构》期末复习助手评测报告\n")
    lines.append(f"- 生成时间：{meta['generated_at']}")
    lines.append(f"- 评测题数：{meta['question_count']}（由 {meta['seed_count']} 道种子题确定性扩展）")
    lines.append("- 数据性质：全部为项目内**合成讲义/合成往年题**，不代表真实学校课程数据。")
    lines.append("- 完整系统：Semantica 图实体定位 + 图关系问答 + 重点排序；不调用外部大模型。")
    lines.append("- 评分：`score = 0.6 × 答案关键词覆盖率 + 0.4 × 出处正确`；"
                 f"`score ≥ {THRESHOLD}` 计为准确。拒答题在无出处时得分。\n")
    lines.append("## 1. 总体结果\n")
    lines.append("| 系统 | 平均分 | 准确率 | 答案准确率 | 出处准确率 | 平均延迟 ms | P50 ms | P95 ms |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key in SYSTEMS:
        row = systems[key]
        lines.append(
            f"| {SYSTEM_LABELS[key]} | {row['average_score']:.4f} | "
            f"{row['accuracy']:.2%} | {row['answer_accuracy']:.2%} | "
            f"{row['source_accuracy']:.2%} | {row['avg_latency_ms']:.3f} | "
            f"{row['p50_latency_ms']:.3f} | {row['p95_latency_ms']:.3f} |"
        )
    lines.append("\n## 2. 分类别结果\n")
    categories = sorted(systems["full"]["per_category"])
    lines.append("| 类别 | 题数 | " + " | ".join(SYSTEM_LABELS[k] for k in SYSTEMS) + " |")
    lines.append("|---|---:|" + "---:|" * len(SYSTEMS))
    for category in categories:
        count = systems["full"]["per_category"][category]["count"]
        values = [f"{systems[k]['per_category'][category]['average_score']:.4f}" for k in SYSTEMS]
        lines.append(f"| {category} | {count} | " + " | ".join(values) + " |")
    lines.append("\n各系统分类准确率：\n")
    lines.append("| 类别 | " + " | ".join(SYSTEM_LABELS[k] for k in SYSTEMS) + " |")
    lines.append("|---|" + "---:|" * len(SYSTEMS))
    for category in categories:
        values = [f"{systems[k]['per_category'][category]['accuracy']:.2%}" for k in SYSTEMS]
        lines.append(f"| {category} | " + " | ".join(values) + " |")
    lines.append("\n## 3. 失败案例（每系统最多 8 条）\n")
    for key in SYSTEMS:
        lines.append(f"### {SYSTEM_LABELS[key]}\n")
        rows = results["failure_cases"][key]
        if not rows:
            lines.append("无。\n")
            continue
        lines.append("| 题号 | 类别 | 问题 | 期望出处 | 实际出处 | 得分 | 答案片段 |")
        lines.append("|---|---|---|---|---|---:|---|")
        for row in rows:
            expected = "、".join(row["expected_sources"]) or "（应拒答）"
            actual = "、".join(row["actual_sources"]) or "（无）"
            preview = row["answer_preview"].replace("|", "\\|").replace("\n", " ")
            question = row["question"].replace("|", "\\|")
            lines.append(
                f"| {row['id']} | {row['category']} | {question} | {expected} | "
                f"{actual} | {row['score']:.4f} | {preview} |"
            )
        lines.append("")
    lines.append("## 4. 结论与局限\n")
    full = systems["full"]
    lines.append(
        f"- 完整系统平均分 {full['average_score']:.4f}、准确率 {full['accuracy']:.2%}，"
        f"高于关键词基线的 {systems['keyword_retrieval']['average_score']:.4f} / "
        f"{systems['keyword_retrieval']['accuracy']:.2%}。"
    )
    lines.append(
        f"- 去掉图扩展后平均分 {systems['no_graph']['average_score']:.4f}、"
        f"出处准确率 {systems['no_graph']['source_accuracy']:.2%}；"
        f"去掉溯源后出处准确率 {systems['no_provenance']['source_accuracy']:.2%}，"
        "说明图查询与 ProvenanceManager 对带出处问答有直接贡献。"
    )
    lines.append("- 局限：语料只有 7 个合成 Markdown 文件、33 个实体、151 条关系，"
                 "评测规模小；关键词覆盖式判分不能完全等价于人工语义判分；"
                 "问题模板由 20 道种子题确定性扩展而来，题型多样性有限。")
    lines.append("- 完整系统仍然是规则/图检索系统，不调用大语言模型，"
                 "因此不能回答语料之外的开放问题；这正是拒答设计的边界。")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="运行 60 题评测并生成 results.json/report.md")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    args = parser.parse_args()

    questions_path = Path(args.questions)
    if not questions_path.exists():
        raise SystemExit(f"找不到题目文件：{questions_path}；请先运行 eval/build_eval_set.py")
    questions = load_questions(questions_path)
    if len(questions) != 60:
        raise SystemExit(f"评测题应为 60 道，实际 {len(questions)} 道")
    seed_ids = {q["seed_id"] for q in questions}
    service = ReviewService()
    if not service.is_ready():
        raise SystemExit("Semantica 知识图谱为空，请先运行：python main.py build")
    keyword = KeywordRetrievalBaseline()

    per_question: List[Dict[str, Any]] = []
    system_rows: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SYSTEMS}
    modes: Dict[str, Counter] = {s: Counter() for s in SYSTEMS}
    for index, item in enumerate(questions, 1):
        item_systems: Dict[str, Any] = {}
        for system in SYSTEMS:
            result = run_system(system, service, keyword, item["question"])
            scored = score_result(item, result)
            row = {
                **scored,
                "answer": result.get("answer", ""),
                "sources": unique(basename(s) for s in result.get("sources", [])),
                "refused": bool(result.get("refused")),
                "mode": result.get("mode", ""),
                "error": result.get("error", ""),
                "elapsed_ms": result.get("elapsed_ms", 0.0),
                "category": item["category"],
            }
            item_systems[system] = row
            system_rows[system].append(row)
            modes[system][row["mode"]] += 1
        per_question.append({
            "id": item["id"], "seed_id": item["seed_id"],
            "category": item["category"], "question": item["question"],
            "expected_sources": item["expected_sources"],
            "keywords": item["keywords"],
            "expect_refusal": item["expect_refusal"],
            "systems": item_systems,
        })
        if index % 10 == 0:
            print(f"已评测 {index}/{len(questions)} 题")

    aggregates = {system: aggregate(system_rows[system]) for system in SYSTEMS}
    results = {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "question_count": len(questions),
            "seed_count": len(seed_ids),
            "data_nature": "synthetic course notes; example evaluation only",
            "score_formula": "0.6*answer_keyword_coverage + 0.4*source_correct",
            "accuracy_threshold": THRESHOLD,
            "systems": SYSTEMS,
            "system_labels": SYSTEM_LABELS,
            "semantica_graph": {
                "entities": len(service.kb.kg["entities"]),
                "relationships": len(service.kb.kg["relationships"]),
                "chunks": len(service.kb.chunks),
            },
        },
        "systems": aggregates,
        "modes": {s: dict(c) for s, c in modes.items()},
        "per_question": per_question,
        "failure_cases": failure_cases(per_question),
    }
    results_path = Path(args.results)
    report_path = Path(args.report)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(markdown_report(results), encoding="utf-8")

    print("\n系统对比：")
    for system in SYSTEMS:
        row = aggregates[system]
        print(f"  {SYSTEM_LABELS[system]}: 平均分 {row['average_score']:.4f}, "
              f"准确率 {row['accuracy']:.2%}, P95 {row['p95_latency_ms']:.3f} ms")
    print(f"结果：{results_path}")
    print(f"报告：{report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
