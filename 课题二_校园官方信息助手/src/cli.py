# -*- coding: utf-8 -*-
"""命令行入口：build / demo / sync / list / todo / detail / monitor / search /
stats / provenance / batch。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .agent import Agent
from .config import (
    AGENT_TRACE_PATH, DB_PATH, DEMO_LOG_PATH, KNOWLEDGE_DIR, LOGS_DIR,
    PAGES_DIR, PAGES_V2_DIR, PROFILE_PATH, PROJECT_ROOT, SOURCES_PATH,
    SOURCES_V2_PATH, parse_now,
)
from .semantica_kb import SemanticaKB
from .services import CampusService, Profile
from .store import NoticeStore, notice_status


def _setup_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def _fmt_size(num: int) -> str:
    if num >= 1024 * 1024:
        return f"{num / 1024 / 1024:.1f} MB"
    if num >= 1024:
        return f"{num / 1024:.1f} KB"
    return f"{num} B"


class App:
    def __init__(self, now_raw: Optional[str] = None):
        self.now = parse_now(now_raw)
        self.profile = Profile.load(PROFILE_PATH)
        self.kb = SemanticaKB(PROJECT_ROOT)
        self.store = NoticeStore(DB_PATH)
        self.service = CampusService(PROJECT_ROOT, self.kb, self.store, self.profile, self.now)
        self.agent = Agent(self.service, self.kb, AGENT_TRACE_PATH, now=self.now)

    def require_notices(self) -> bool:
        if self.store.count_notices() == 0:
            print("[ERROR] 业务库为空，请先运行：python main.py build")
            return False
        if not self.kb.kg.get("entities"):
            print("[ERROR] Semantica 知识图谱为空，请先运行：python main.py build")
            return False
        return True


def _print_graph(graph: Dict[str, Any]) -> None:
    metrics = graph.get("metrics") or {}
    print(f"Semantica 图规模：实体 {graph.get('entities', 0)}，"
          f"关系 {graph.get('relationships', 0)}，文本块 {graph.get('chunks', 0)}")
    if metrics:
        print(f"  图指标：密度 {metrics.get('density', 0):.4f}，"
              f"平均度 {metrics.get('avg_degree', 0):.2f}，"
              f"最大度 {metrics.get('max_degree', 0)}")
    top = graph.get("top_nodes") or []
    if top:
        print("  中心性 Top：" + "，".join(
            f"{n.get('node')}({float(n.get('score') or 0):.3f})" for n in top[:5]))
    if graph.get("chunk_errors"):
        for err in graph["chunk_errors"]:
            print(f"  [WARN] 文本块：{err}")


def _print_knowledge_files(files: List[str]) -> None:
    print("知识文件：")
    for name in files:
        path = KNOWLEDGE_DIR / name
        size = path.stat().st_size if path.exists() else 0
        print(f"  - data/knowledge/{name} ({_fmt_size(size)})")


# ----------------------------------------------------------------------
# 命令
# ----------------------------------------------------------------------
def cmd_build(app: App, args: argparse.Namespace) -> int:
    try:
        result = app.service.build_knowledge(args.pages, args.sources,
                                            reset=not args.keep)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] 构建失败：{type(exc).__name__}: {exc}")
        print("已保留原始抽取结果，请检查 data/knowledge/kg_raw.json 与日志。")
        return 1
    print(f"画像：{app.profile.summary()}")
    print(f"构建完成：数据源 {result['sources']} 条，成功抽取 {result['extracted']} 条，"
          f"失败 {result['failed']} 条。")
    for err in result["errors"]:
        print(f"  [ERROR] {err}")
    _print_graph(result["graph"])
    _print_knowledge_files(result["knowledge_files"])
    print(f"知识图谱文件：{KNOWLEDGE_DIR}")
    return 0


def cmd_sync(app: App, args: argparse.Namespace) -> int:
    if app.store.count_notices() == 0:
        print("[ERROR] 业务库为空，请先运行：python main.py build")
        return 1
    try:
        result = app.service.sync(args.pages, args.sources)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] 同步失败：{type(exc).__name__}: {exc}")
        return 1
    print(f"同步完成：解析 {result['extracted']} 条，失败 {result['failed']} 条。")
    for err in result["errors"]:
        print(f"  [ERROR] {err}")
    print(f"变化事件 {len(result['changes'])} 条，其中相关提醒 {len(result['alerts'])} 条，"
          f"无关忽略 {len(result['ignored'])} 条。")
    for c in result["alerts"]:
        print(f"  [相关] {c.get('change_type')}：{c.get('description')}")
    for c in result["ignored"]:
        print(f"  [忽略] {c.get('description')}")
    if result.get("graph_error"):
        print(f"[ERROR] Semantica 图重建失败：{result['graph_error']}")
        return 1
    _print_graph(result["graph"])
    _print_knowledge_files(result["knowledge_files"])
    return 0


def cmd_list(app: App, args: argparse.Namespace) -> int:
    if not app.require_notices():
        return 1
    items = app.service.list_relevant(limit=args.limit, include_expired=args.all,
                                      min_score=args.min_score)
    scope = "含过期" if args.all else "有效"
    print(f"画像：{app.profile.summary()}")
    print(f"匹配通知：{len(items)} 条（{scope}，按相关性排序）")
    for i, n in enumerate(items, 1):
        expired = " [已过期]" if n.get("is_expired") else ""
        print(f"{i}. [{n.get('notice_id')}] {n.get('title')}{expired}")
        print(f"   匹配分 {n.get('match_score'):.2f} | 截止 {n.get('deadline_display')} | "
              f"图召回 {'是' if n.get('graph_candidate') else '否'}")
        print(f"   理由：{n.get('reason_text')}")
        print(f"   原文：{n.get('url')}")
    return 0


def cmd_todo(app: App, args: argparse.Namespace) -> int:
    if not app.require_notices():
        return 1
    result = app.service.make_todo(export=not args.no_export)
    items = result["items"]
    print(f"待办清单：{len(items)} 项（按截止时间排序）")
    for i, it in enumerate(items, 1):
        print(f"{i}. {it['deadline_display']} | {it['title']} | 优先级 {it['priority']}")
        print(f"   待办：{it['action']}")
        print(f"   材料：{'、'.join(it['materials']) or '无明确材料要求'}")
        print(f"   原文：{it['url']}")
    if not args.no_export:
        print(f"Markdown：{result['markdown']}")
        print(f"ICS：{result['ics']}")
    return 0


def cmd_detail(app: App, args: argparse.Namespace) -> int:
    if not app.require_notices():
        return 1
    detail = app.service.notice_detail(args.key)
    if not detail:
        print(f"[ERROR] 未找到通知：{args.key}")
        return 1
    if args.json:
        _print_json(detail)
        return 0
    n = detail["notice"]
    ev = detail["evaluation"]
    print(f"《{n.get('title')}》")
    print(f"  通知编号：{n.get('notice_id')}")
    print(f"  发布单位：{n.get('organization')}")
    print(f"  发布时间：{n.get('posted_at')}（原文：{n.get('posted_text')}）")
    print(f"  面向对象：{n.get('audience_text')}")
    print(f"  截止时间：{n.get('deadline')}（原文：{n.get('deadline_text')}）")
    print(f"  活动时间：{n.get('event_time') or '未注明'}")
    print(f"  地点：{n.get('location') or '未注明'}")
    print(f"  联系人：{n.get('contact') or '未注明'}")
    print(f"  材料：{'、'.join(n.get('materials') or []) or '无明确材料要求'}")
    print(f"  主题：{'、'.join(n.get('topics') or [])}")
    print(f"  状态：{ev.get('status')} | 匹配分 {ev.get('match_score')} | "
          f"图召回 {'是' if ev.get('graph_candidate') else '否'}")
    print(f"  匹配理由：{ev.get('reason_text')}")
    print(f"  原文链接：{n.get('url')}")
    print(f"  摘要：{n.get('summary')}")
    print("  Semantica 图邻居：")
    for rel, rows in detail["relations"].items():
        names = "、".join(str(r.get("name")) for r in rows[:6])
        print(f"    {rel}: {names}")
    print("  Semantica 溯源（字段 → 原文）：")
    for p in detail["provenance"]:
        print(f"    - {p.get('entity_id')}：{p.get('quote')} "
              f"[{p.get('location')}] → {p.get('url')}")
    print("  字段证据：")
    for field, rows in detail["field_evidence"].items():
        for row in rows[:2]:
            print(f"    - {field}: “{row.get('quote')}” [{row.get('location')}]")
    return 0


def cmd_monitor(app: App, args: argparse.Namespace) -> int:
    if app.store.count_notices() == 0:
        print("[ERROR] 业务库为空，请先运行：python main.py build")
        return 1
    try:
        result = app.service.check_changes(args.pages, args.sources)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] 变化监测失败：{type(exc).__name__}: {exc}")
        return 1
    if args.json:
        _print_json(result)
        return 0
    print(f"变化监测：检查 {result['extracted']} 条，变化 {len(result['changes'])} 处，"
          f"相关提醒 {len(result['alerts'])} 条，无关忽略 {len(result['ignored'])} 条。")
    print("\n相关提醒：")
    for c in result["alerts"]:
        print(f"  - [{c.get('change_type')}] {c.get('notice_id')} {c.get('title')}")
        print(f"    {c.get('description')}")
        print(f"    原文：{c.get('url')}")
    if result["ignored"]:
        print("\n已过滤的无关变化：")
        for c in result["ignored"]:
            print(f"  - {c.get('title')}：{c.get('description')}")
    if result.get("graph_error"):
        print(f"[ERROR] Semantica 图重建失败：{result['graph_error']}")
        return 1
    _print_graph(result["graph"])
    return 0


def cmd_search(app: App, args: argparse.Namespace) -> int:
    if not app.require_notices():
        return 1
    results = app.service.search_notices(args.query, top_k=args.top_k,
                                         respect_profile=not args.no_profile_filter)
    if args.json:
        _print_json(results)
        return 0
    print(f"检索：{args.query}（语义/关键词与图扩展；画像过滤："
          f"{'关闭' if args.no_profile_filter else '开启'}）")
    if not results:
        print("未检索到匹配通知。")
        return 0
    for i, r in enumerate(results, 1):
        print(f"{i}. [{r.get('notice_id')}] {r.get('title')} "
              f"（{r.get('status')}，分数 {r.get('match_score')}）")
        print(f"   {r.get('snippet')}")
        print(f"   命中：{'、'.join(r.get('matched_terms') or []) or '图扩展'}")
        print(f"   原文：{r.get('url')}")
    return 0


def cmd_stats(app: App, args: argparse.Namespace) -> int:
    if not app.require_notices():
        return 1
    data = app.service.stats()
    if args.json:
        _print_json(data)
        return 0
    print(f"当前时间：{data['now']}")
    print(f"画像：{app.profile.summary()}")
    g = data["graph"]
    print(f"Semantica 图：实体 {g['entities']}，关系 {g['relationships']}，"
          f"文本块 {g['chunks']}")
    if g.get("metrics"):
        m = g["metrics"]
        print(f"  图指标：密度 {m.get('density', 0):.4f}，平均度 {m.get('avg_degree', 0):.2f}，"
              f"最大度 {m.get('max_degree', 0)}")
    print("  中心性 Top：" + "，".join(
        f"{n.get('node')}({float(n.get('score') or 0):.3f})" for n in g.get("top_nodes", [])[:8]))
    s = data["store"]
    print(f"业务库：通知 {s['notices']}，快照 {s['snapshots']}，变化 {s['changes']} "
          f"（相关 {s['relevant_changes']}）")
    print(f"  状态分布：{s['by_status']}")
    print(f"  类别分布：{s['by_category']}")
    print(f"相关有效通知：{data['relevant_count']} 条；"
          f"已过期：{data['expired_count']} 条；未发布：{data['future_count']} 条")
    print(f"知识文件：{'、'.join(data['knowledge_files'])}")
    return 0


def cmd_provenance(app: App, args: argparse.Namespace) -> int:
    if not app.require_notices():
        return 1
    data = app.service.provenance(args.entity)
    if args.json:
        _print_json(data)
        return 0
    print(f"Semantica 溯源：{args.entity}")
    if not data:
        print("未找到该实体的溯源记录。可尝试 p01、deadline:p01、org:本科生院 等。")
        return 1
    chain = data.get("lineage_chain") or []
    if not chain:
        print("该实体暂无溯源链。")
        return 1
    print(f"解析后的实体 ID：{data.get('resolved_id') or data.get('entity_id')}")
    print(f"来源 URL：{'、'.join(data.get('urls') or [])}")
    for i, row in enumerate(chain, 1):
        print(f"{i}. 来源：{row.get('source_document')}")
        print(f"   位置：{row.get('source_location')} | 类型：{row.get('entity_type')} | "
              f"置信度：{row.get('confidence')}")
        print(f"   原文片段：{row.get('source_quote')}")
    return 0


def cmd_batch(app: App, args: argparse.Namespace) -> int:
    if not app.require_notices():
        return 1
    source = Path(args.input)
    if not source.exists():
        print(f"[ERROR] 输入文件不存在：{source}")
        return 1
    questions: List[str] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = {"question": line}
        q = row.get("question") or row.get("q")
        if q:
            questions.append(str(q))
    if args.limit:
        questions = questions[: args.limit]
    outputs = []
    app.agent.reset_trace()
    for i, q in enumerate(questions, 1):
        result = app.agent.run(q)
        outputs.append({"question": q, "answer": result["answer"],
                        "tool_calls": result["tool_calls"],
                        "errors": result["errors"], "decision_id": result["decision_id"]})
        print(f"[{i}/{len(questions)}] {q}")
        print(f"  工具：{' → '.join(result['tool_calls'])}；错误 {len(result['errors'])}")
    out_path = LOGS_DIR / "batch_results.json"
    out_path.write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"批量结果已保存：{out_path}")
    return 0


def cmd_demo(app: App, args: argparse.Namespace) -> int:
    lines: List[str] = []

    def emit(text: Any = "") -> None:
        s = str(text)
        print(s)
        lines.extend(s.splitlines())

    app.agent.reset_trace()
    try:
        emit("=" * 78)
        emit("课题二 校园官方信息助手 · 端到端演示（全部为合成示例数据）")
        emit(f"固定演示时间：{app.now.isoformat(timespec='seconds')}")
        emit(f"画像：{app.profile.summary()}")
        emit("=" * 78)
        emit("")
        emit("【1】构建 v1 知识库（HTML 解析 → Semantica 图谱 → 溯源 → 导出）")
        result = app.service.build_knowledge(PAGES_DIR, SOURCES_PATH, reset=True)
        emit(f"数据源 {result['sources']} 条，成功抽取 {result['extracted']} 条，"
             f"失败 {result['failed']} 条。")
        _print_graph(result["graph"])
        g1 = result["graph"]
        emit(f"知识文件：{'、'.join(result['knowledge_files'])}")
        emit("")

        emit("【2】画像硬过滤 + 相关性排序")
        relevant = app.service.list_relevant()
        emit(f"有效相关通知 {len(relevant)} 条（已过滤过期与受众不匹配通知）：")
        for n in relevant:
            emit(f"  - [{n.get('notice_id')}] {n.get('title')} | "
                 f"分数 {n.get('match_score'):.2f} | 截止 {n.get('deadline_display')}")
            emit(f"    理由：{n.get('reason_text')}")
        emit("")

        emit("【3】生成待办清单（Markdown / ICS）")
        todo = app.service.make_todo(export=True)
        emit(f"待办 {todo['count']} 项：")
        for it in todo["items"]:
            emit(f"  - {it['deadline_display']} | {it['title']} | "
                 f"材料：{'、'.join(it['materials']) or '无明确材料要求'}")
        emit(f"Markdown：{todo['markdown']}")
        emit(f"ICS：{todo['ics']}")
        emit("")

        emit("【4】监测 v2 变化（内容哈希 + 字段级 diff + 相关性过滤）")
        sync = app.service.check_changes(PAGES_V2_DIR, SOURCES_V2_PATH)
        if sync.get("graph_error"):
            emit(f"  [ERROR] 图重建失败：{sync['graph_error']}")
        emit(f"变化事件 {len(sync['changes'])} 处；相关提醒 {len(sync['alerts'])} 条；"
             f"无关变化已忽略 {len(sync['ignored'])} 条。")
        for c in sync["alerts"]:
            emit(f"  [相关] {c.get('change_type')}：{c.get('description')}")
        for c in sync["ignored"]:
            emit(f"  [忽略] {c.get('description')}")
        emit("")
        emit("v2 重建后的 Semantica 图：")
        _print_graph(sync["graph"])
        active = app.service.list_relevant()
        emit(f"更新后有效相关通知 {len(active)} 条："
             + "、".join(str(n.get("notice_id")) for n in active))
        emit("")

        emit("【5】Agent 工具调用（意图 → 工具链 → 轨迹 → 决策审计）")
        agent_result = app.agent.run("程序设计竞赛报名需要什么材料？")
        emit(f"工具链：{' → '.join(agent_result['tool_calls'])}")
        emit(agent_result["answer"])
        emit(f"决策审计 ID：{agent_result['decision_id'] or '未写入'}")
        emit(f"Agent 轨迹：{AGENT_TRACE_PATH}")
        emit("")

        emit("【6】Semantica 溯源示例（p01 程序设计竞赛）")
        detail = app.service.notice_detail("p01")
        if detail:
            n = detail["notice"]
            emit(f"通知：{n.get('title')}")
            emit("图邻居：" + "；".join(
                f"{rel} {len(rows)} 个" for rel, rows in detail["relations"].items()))
            for p in detail["provenance"][:5]:
                emit(f"  - {p.get('entity_id')}：{p.get('quote')} "
                     f"[{p.get('location')}] → {p.get('url')}")
            emit(f"溯源条数：{len(detail['provenance'])}")
        else:
            emit("  [ERROR] 未能读取 p01 详情")
        emit("")
        emit("【7】演示摘要")
        emit(f"Semantica 图规模：实体 {g1.get('entities')} → "
             f"{sync['graph'].get('entities')}，关系 {g1.get('relationships')} → "
             f"{sync['graph'].get('relationships')}，"
             f"文本块 {g1.get('chunks')} → {sync['graph'].get('chunks')}")
        emit(f"相关提醒：{len(sync['alerts'])} 条；待办：{todo['count']} 项；"
             f"Agent 工具：{len(app.agent.registry.names())} 个")
        emit("演示完成。以上数据均为合成数据，不代表任何真实学校或通知。")
    except Exception as exc:  # noqa: BLE001
        emit("")
        emit(f"[ERROR] 演示失败：{type(exc).__name__}: {exc}")
        try:
            DEMO_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            DEMO_LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError:
            pass
        return 1
    DEMO_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEMO_LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n演示日志已保存：{DEMO_LOG_PATH}")
    return 0


# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--now", default=None,
                        help="覆盖当前时间（ISO，例如 2026-10-27T09:00:00）")
    parser = argparse.ArgumentParser(
        prog="campus-assistant",
        description="课题二 校园官方信息助手（Semantica 0.7.0，离线合成数据）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", parents=[common], help="构建 v1 知识库")
    p.add_argument("--pages", default=str(PAGES_DIR))
    p.add_argument("--sources", default=str(SOURCES_PATH))
    p.add_argument("--keep", action="store_true", help="保留现有 SQLite，不重置")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("demo", parents=[common], help="运行端到端演示并保存日志")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("sync", parents=[common], help="同步 v2（默认）")
    p.add_argument("--pages", default=str(PAGES_V2_DIR))
    p.add_argument("--sources", default=str(SOURCES_V2_PATH))
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("list", parents=[common], help="列出画像相关通知")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--all", action="store_true", help="包含已过期通知")
    p.add_argument("--min-score", type=float, default=0.0)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("todo", parents=[common], help="生成待办清单")
    p.add_argument("--no-export", action="store_true")
    p.set_defaults(func=cmd_todo)

    p = sub.add_parser("detail", parents=[common], help="通知详情与溯源")
    p.add_argument("key", help="notice_id、URL 或标题")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_detail)

    p = sub.add_parser("monitor", parents=[common], help="变化监测（默认 v2）")
    p.add_argument("--pages", default=str(PAGES_V2_DIR))
    p.add_argument("--sources", default=str(SOURCES_V2_PATH))
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_monitor)

    p = sub.add_parser("search", parents=[common], help="BM25 + 图扩展检索")
    p.add_argument("query")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--no-profile-filter", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("stats", parents=[common], help="图与业务库统计")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("provenance", parents=[common], help="查看实体溯源链")
    p.add_argument("entity", nargs="?", default="p01",
                   help="实体 ID，例如 p01、deadline:p01、org:本科生院")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_provenance)

    p = sub.add_parser("batch", parents=[common], help="批量运行 Agent 问题")
    p.add_argument("--input", default=str(PROJECT_ROOT / "eval" / "seed_questions.jsonl"))
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_batch)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _setup_encoding()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        app = App(args.now)
        return int(args.func(app, args) or 0)
    except KeyboardInterrupt:
        print("\n已取消。")
        return 130
    except Exception as exc:  # noqa: BLE001 - 顶层统一错误出口
        print(f"[ERROR] {type(exc).__name__}: {exc}")
        import traceback
        traceback.print_exc()
        return 1
