# -*- coding: utf-8 -*-
"""命令行入口：build / demo / outline / quiz / answer / wrongbook / ask /
stats / provenance / batch。"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .agent import Agent
from .config import LOGS_DIR, PROJECT_ROOT
from .services import NO_RESULT_TEXT, ReviewService


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def _print_sources(sources: Sequence[Dict[str, Any]]) -> None:
    for source in sources:
        concept = source.get("concept") or "片段"
        print(f"  出处：{concept} → 《{source.get('source', '')}》"
              f"第 {source.get('page', '?')} 讲 / {source.get('section', '')}")
        quote = str(source.get("quote", ""))
        if quote:
            print(f"  原文：{quote}")


def _provenance_lines(service: ReviewService, entity: str, limit: int = 6) -> List[str]:
    summary = service.kb.provenance_summary(entity)
    lines = [
        f"溯源实体：{summary.get('entity_id', entity)}",
        f"lineage_chain_length={summary.get('lineage_chain_length', 0)}",
        "涉及来源：" + "、".join(summary.get("sources", [])[:10]),
    ]
    lineage = summary.get("lineage", {})
    chain = lineage.get("lineage_chain", []) if isinstance(lineage, dict) else []
    for i, item in enumerate(chain[:limit], 1):
        lines.append(
            f"  [{i}] {item.get('activity_id', '')} | "
            f"{item.get('source_document', '')} | "
            f"{item.get('source_location', '')} | "
            f"{(item.get('source_quote') or '')[:100]}"
        )
    return lines


# ----------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------
def cmd_build(args: argparse.Namespace) -> int:
    service = ReviewService()
    summary = service.build_knowledge(rebuild=True)
    print("Semantica 知识图谱构建完成")
    print(f"工程目录：{PROJECT_ROOT}")
    print(f"实体：{summary['semantica']['entities']}，"
          f"关系：{summary['semantica']['relationships']}，"
          f"文本块：{summary['semantica']['chunks']}")
    print(f"密度：{summary['semantica'].get('density')}，"
          f"平均度：{summary['semantica'].get('avg_degree')}")
    print("中心性 Top5：")
    for row in summary["semantica"].get("top_nodes", [])[:5]:
        print(f"  {row.get('node')}: {row.get('score')}")
    print("导出文件：")
    for name, ok in summary.get("files", {}).items():
        print(f"  {name}: {'OK' if ok else 'MISSING'}")
    extraction = summary.get("extraction", {})
    print(f"抽取统计：{extraction.get('lectures')} 讲，"
          f"{extraction.get('sections')} 节，"
          f"{extraction.get('mentions')} 次提及，"
          f"{extraction.get('relationships')} 条关系")
    if summary.get("ingest_errors"):
        print(f"摄入告警：{summary['ingest_errors']}")
    if summary.get("export_errors"):
        print(f"导出错误：{summary['export_errors']}")
    return 0 if summary.get("ok") and all(summary.get("files", {}).values()) else 1


def cmd_outline(args: argparse.Namespace) -> int:
    service = ReviewService()
    data = service.review_outline()
    if args.json:
        print(_json(data))
        return 0
    print(data["title"])
    print(f"依据：{data['source']}\n")
    for lecture in data["lectures"]:
        print(f"第 {lecture['lecture']} 讲 {lecture['title']}（{lecture['source']}）")
        for c in lecture["concepts"]:
            print(f"  - {c['concept']} | 本讲 {c['mentions_in_lecture']} 次 | "
                  f"综合重点 {c['global_importance']:.4f} | "
                  f"{c['section']}")
        print()
    return 0


def cmd_quiz(args: argparse.Namespace) -> int:
    service = ReviewService()
    types = [x.strip() for x in args.types.split(",") if x.strip()] if args.types else None
    data = service.generate_quiz(n=args.n, seed=args.seed, types=types)
    if args.json:
        print(_json(data))
        return 0
    print(f"{data['title']}（共 {len(data['questions'])} 题，seed={args.seed}）")
    print(f"生成依据：{data['generated_from']}\n")
    for q in data["questions"]:
        print(f"[{q['id']}] {q['type']} | 知识点：{q['concept']}")
        print(q["question"])
        if q.get("options"):
            for option in q["options"]:
                print("  " + option)
        if args.show_answers:
            print(f"  答案：{q['answer']}")
            print(f"  解析：{q['explanation']}")
            print(f"  来源：{q['source']} 第 {q['page']} 讲 / {q['section']}")
        print()
    if not args.show_answers:
        print("提示：加 --show-answers 查看答案、解析与出处；也可用 answer --qid ... --answer ... 提交。")
    return 0


def cmd_answer(args: argparse.Namespace) -> int:
    service = ReviewService()
    data = service.generate_quiz(n=30, seed=args.seed)
    question = next((q for q in data["questions"] if q["id"] == args.qid), None)
    if not question:
        print(f"未找到题目 {args.qid}；可用 quiz --seed {args.seed} 查看题号。")
        return 1
    result = service.submit_answer(question, args.answer)
    grade = result["grade"]
    print(f"题目：{question['question']}")
    print(f"你的答案：{args.answer}")
    print(f"判分：{grade['score']:.2f}（{'正确' if grade['correct'] else '错误'}）")
    print(f"参考答案：{grade['expected_answer']}")
    print(f"反馈：{grade['feedback']}")
    print(f"解析：{question['explanation']}")
    print(f"来源：{question['source']} 第 {question['page']} 讲 / {question['section']}")
    if result.get("wrongbook_entry"):
        wb = result["wrongbook_entry"]
        print(f"错题本：{wb['concept']} 累计错 {wb['wrong_count']} 次；"
              f"最近错误答案：{wb['last_user_answer']}")
    return 0


def cmd_wrongbook(args: argparse.Namespace) -> int:
    service = ReviewService()
    rows = service.wrongbook()
    if args.json:
        print(_json(rows))
        return 0
    if not rows:
        print("错题本为空。")
        return 0
    print(f"错题本（{len(rows)} 个知识点）")
    for row in rows:
        print(f"- {row['concept']}：错 {row['wrong_count']} 次；"
              f"最近题目 {row.get('last_question_id', '')}；"
              f"最近错误答案 {row.get('last_user_answer', '')}；"
              f"正确答案 {row.get('last_correct_answer', '')}")
        if row.get("source"):
            print(f"  出处：《{row['source']}》")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    service = ReviewService()
    data = service.answer_question(args.question)
    if args.json:
        print(_json(data))
        return 0
    print(data["answer"])
    if data.get("sources"):
        print()
        _print_sources(data["sources"])
    if data.get("refused"):
        print("（未找到可核验出处，按规则拒答，未生成任何推测性出处。）")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    service = ReviewService()
    stats = service.kb.stats()
    importance = service.importance()["items"][:10]
    store = service.store.summary()
    if args.json:
        print(_json({"semantica": stats, "importance_top10": importance,
                     "business_state": store}))
        return 0
    print("=== Semantica 图规模 ===")
    print(f"实体 {stats['entities']}，关系 {stats['relationships']}，文本块 {stats['chunks']}")
    print(f"密度 {stats.get('density')}，平均度 {stats.get('avg_degree')}")
    print("\n=== 度中心性 Top10（CentralityCalculator） ===")
    for row in stats.get("top_nodes", [])[:10]:
        print(f"  {row.get('node')}: {row.get('score')}")
    print("\n=== 综合重点 Top10（0.4 提及 + 0.3 中心性 + 0.3 往年题） ===")
    for row in importance:
        print(f"  {row['rank']}. {row['concept']} {row['score']:.4f} "
              f"(提及 {row['mentions']}, 中心性 {row['degree_centrality']}, "
              f"往年题 {row['exam_hits']})")
    print("\n=== 业务状态（SQLite，仅作答/错题） ===")
    print(store)
    return 0


def cmd_provenance(args: argparse.Namespace) -> int:
    service = ReviewService()
    summary = service.kb.provenance_summary(args.entity)
    if args.json:
        print(_json(summary))
        return 0
    print("\n".join(_provenance_lines(service, args.entity, limit=args.limit)))
    return 0 if summary.get("lineage_chain_length") else 1


def _load_batch_input(path: Path) -> List[Any]:
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return []
    if Path(path).suffix.lower() == ".jsonl":
        rows = []
        for line in stripped.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return [line.strip() for line in stripped.splitlines() if line.strip()]
    if isinstance(data, dict) and isinstance(data.get("questions"), list):
        return list(data["questions"])
    return list(data) if isinstance(data, list) else [data]


def cmd_batch(args: argparse.Namespace) -> int:
    service = ReviewService()
    rows = _load_batch_input(Path(args.input))
    data = service.batch_answer(rows)
    out_path = Path(args.output) if args.output else LOGS_DIR / "batch_output.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_json(data), encoding="utf-8")
    print(f"批量问答：{data['total']} 条，成功 {data['ok']}，失败 {data['failed']}")
    for item in data["results"]:
        if item.get("ok"):
            print(f"[{item['index']}] {item['question']} -> "
                  f"{str(item.get('answer', ''))[:110].replace(chr(10), ' | ')}")
        else:
            print(f"[{item['index']}] {item['question']} -> ERROR {item.get('error')}")
    print(f"完整结果：{out_path}")
    return 0 if data["failed"] == 0 else 1


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def cmd_demo(args: argparse.Namespace) -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    demo_path = LOGS_DIR / "demo_output.txt"
    service = ReviewService()
    service.store.reset_business()
    agent = Agent(service)
    buffer = io.StringIO()
    real_stdout = sys.stdout
    try:
        with contextlib.redirect_stdout(_Tee(real_stdout, buffer)):
            print("=" * 78)
            print("《数据结构》期末复习助手 —— 端到端演示")
            print("=" * 78)
            print("\n[1/7] 构建 Semantica 知识图谱")
            summary = service.build_knowledge(rebuild=True)
            sem = summary["semantica"]
            ext = summary["extraction"]
            print(f"  实体 {sem['entities']}，关系 {sem['relationships']}，文本块 {sem['chunks']}")
            print(f"  图分析：密度 {sem.get('density')}，平均度 {sem.get('avg_degree')}")
            print("  中心性 Top5：")
            for row in sem.get("top_nodes", [])[:5]:
                print(f"    {row['node']}: {row['score']}")
            print(f"  讲义：{ext.get('lectures')} 讲 / {ext.get('sections')} 节 / "
                  f"{ext.get('mentions')} 次提及 / {ext.get('relationships')} 条关系")
            print("  导出：" + "，".join(f"{k}={'OK' if v else 'MISSING'}"
                                          for k, v in summary.get("files", {}).items()))

            print("\n[2/7] 生成按讲次复习提纲")
            outline = service.review_outline()
            for lecture in outline["lectures"]:
                print(f"  第 {lecture['lecture']} 讲 {lecture['title']}："
                      f"重点 {', '.join(lecture['focus'])}")

            print("\n[3/7] 自动出题（填空/选择/简答）")
            quiz = service.generate_quiz(n=max(6, args.n), seed=42)
            for q in quiz["questions"]:
                print(f"  [{q['id']}] {q['type']} {q['concept']}：{q['question'][:90]}")
                if q.get("options"):
                    print("    " + " | ".join(q["options"][:2]) + " | ...")

            print("\n[4/7] 提交作答并判分")
            first = quiz["questions"][0]
            second = quiz["questions"][1] if len(quiz["questions"]) > 1 else first
            wrong_answer = "Z" if second["type"] == "choice" else "完全不会"
            r1 = service.submit_answer(first, first["answer"])
            r2 = service.submit_answer(second, wrong_answer)
            print(f"  第1题 {first['id']} 提交“{first['answer']}” → 得分 "
                  f"{r1['grade']['score']:.2f}，出处 {first['source']} 第 {first['page']} 讲")
            print(f"  第2题 {second['id']} 提交“{wrong_answer}” → 得分 "
                  f"{r2['grade']['score']:.2f}，参考答案 {second['answer']}")

            print("\n[5/7] 错题本（错误次数 + 最近一次错误）")
            wrongbook = service.wrongbook()
            if not wrongbook:
                print("  错题本为空。")
            for row in wrongbook:
                print(f"  {row['concept']}：错 {row['wrong_count']} 次，"
                      f"最近错答“{row.get('last_user_answer', '')}”，"
                      f"正确答案“{row.get('last_correct_answer', '')}”，"
                      f"出处《{row.get('source', '')}》")

            print("\n[6/7] 概念定位问答（Agent + Semantica 溯源）")
            locate = agent.run("栈在哪一讲")
            result = locate["result"] if isinstance(locate["result"], dict) else {}
            print("  " + str(result.get("answer", "")).replace("\n", "\n  "))
            for source in result.get("sources", []):
                print(f"  出处：《{source.get('source')}》第 {source.get('page')} 讲 / "
                      f"{source.get('section')}")
            print(f"  Agent：run_id={locate['run_id']}，steps={len(locate['steps'])}，"
                  f"decision_id={locate['decision_id']}")
            prov_entity = (result.get("concepts") or ["栈"])[0]
            prov = service.kb.provenance_summary(prov_entity)
            print(f"  Provenance：{prov_entity} lineage_chain_length="
                  f"{prov.get('lineage_chain_length')}，来源 {prov.get('sources', [])[:5]}")
            chain = (prov.get("lineage") or {}).get("lineage_chain", [])
            primary = next((x for x in chain if str(x.get("source_document", "")).startswith("第2讲")), None)
            if primary:
                print(f"  一条溯源链节点：{primary.get('source_document')} | "
                      f"{primary.get('source_location')} | "
                      f"{primary.get('source_quote', '')[:80]}")

            print("\n[7/7] 图规模与召回")
            stats = service.kb.stats()
            print(f"  Semantica：实体 {stats['entities']}，关系 {stats['relationships']}，"
                  f"文本块 {stats['chunks']}，密度 {stats.get('density')}，"
                  f"平均度 {stats.get('avg_degree')}")
            hits = service.search("快速排序的时间复杂度", top_k=2)
            for hit in hits:
                print(f"  检索命中 {hit['score']}：《{hit['source']}》"
                      f"第 {hit['page']} 讲 / {hit['section']} | "
                      f"图扩展={hit.get('graph_expanded')}")
            print("\nDEMO_OK")
    finally:
        demo_path.write_text(buffer.getvalue(), encoding="utf-8")
    print(f"\n演示日志已保存：{demo_path}")
    return 0


# ----------------------------------------------------------------------
# parser
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="《数据结构》期末复习助手（Semantica 知识图谱）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="清空并重建 Semantica 知识图谱")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("demo", help="端到端演示，输出 logs/demo_output.txt")
    p.add_argument("--n", type=int, default=6, help="演示出题数量（默认 6）")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("outline", help="按讲次生成复习提纲")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_outline)

    p = sub.add_parser("quiz", help="自动生成填空题/选择题/简答题")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--types", default="", help="如 fill,choice,short")
    p.add_argument("--show-answers", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_quiz)

    p = sub.add_parser("answer", help="提交一道 quiz 题并判分")
    p.add_argument("--qid", required=True, help="题号，例如 Q042-01")
    p.add_argument("--answer", required=True, help="用户答案")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_answer)

    p = sub.add_parser("wrongbook", help="查看错题本")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_wrongbook)

    p = sub.add_parser("ask", help="概念定位问答，必须带出处")
    p.add_argument("question")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("stats", help="图规模、中心性、重点排序与业务状态")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("provenance", help="查看实体的 Semantica 溯源链")
    p.add_argument("entity")
    p.add_argument("--limit", type=int, default=6)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_provenance)

    p = sub.add_parser("batch", help="批量问答，输入 JSON/JSONL/纯文本")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="")
    p.set_defaults(func=cmd_batch)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"命令执行失败：{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
