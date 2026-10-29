# -*- coding: utf-8 -*-
"""命令行入口：build / demo / ingest / list / search / detail / draft / stats / provenance / batch。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .agent import Agent
from .config import LOG_DIR, RAW_DIR, discover_raw_files, ensure_dirs
from .pipeline import Pipeline


def _json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _item_line(it: Dict[str, Any]) -> str:
    price = "-" if it.get("price") is None else f"{it['price']:g}元"
    extra = it.get("company") or it.get("event_time") or it.get("condition") or ""
    return (f"{it.get('item_id', ''):22} {it.get('category', ''):5} "
            f"{it.get('status_label', ''):5} {price:>7} "
            f"{(it.get('display_name') or it.get('title') or '')[:34]:36} {extra}")


def _print_items(items: Sequence[Dict[str, Any]]) -> None:
    if not items:
        print("（没有符合条件的条目）")
        return
    print(f"共 {len(items)} 条：")
    print(f"{'ID':22} {'类别':5} {'状态':5} {'价格':>7} {'标题':36} 备注")
    for it in items:
        print(_item_line(it))


def _print_summary(summary: Dict[str, Any]) -> None:
    print("构建完成")
    print(f"  消息：{summary.get('messages')} 条；发送者：{summary.get('senders')} 人；"
          f"条目：{summary.get('items')} 个")
    print(f"  知识图谱：{summary.get('entities')} 个实体，{summary.get('relationships')} 条关系；"
          f"Semantica 文本块：{summary.get('chunks')}")
    st = summary.get("status", {})
    print(f"  状态更新：识别 {st.get('status_messages', 0)} 条，成功 {st.get('applied', 0)} 条，"
          f"待确认 {st.get('pending', 0)} 条")
    dd = summary.get("dedupe", {})
    if dd:
        print(f"  Semantica 去重：{dd.get('input_listings', 0)} 条 listing → "
              f"{dd.get('output_listings', 0)} 个条目；合并 {dd.get('merged_groups', 0)} 组，"
              f"消除 {dd.get('merged_listings', 0)} 条重复")
    for f in summary.get("knowledge_files", []):
        mark = "OK" if f.get("exists") else "MISSING"
        print(f"  [{mark}] data/knowledge/{f['name']} ({f['size']} bytes)")
    print(f"  汇总：data/processed/build_summary.json")
    print(f"  CSV：{summary.get('exports', {}).get('csv', '')}")


def _demo(pipeline: Pipeline) -> str:
    svc = pipeline.service
    if not svc.kb.items():
        pipeline.build()
    lines: List[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    summary = pipeline.last_summary or json.loads(
        (pipeline.root / "data" / "processed" / "build_summary.json").read_text(encoding="utf-8")
    )
    out("=" * 78)
    out("课题四 群组信息整理助手 — Semantica 真实运行演示")
    out("=" * 78)
    out(f"消息 {summary['messages']} 条 / 发送者 {summary['senders']} 人 / "
        f"条目 {summary['items']} 个 / 图实体 {summary['entities']} / 关系 {summary['relationships']}")
    dd = summary.get("dedupe", {})
    out("")
    out("[1] Semantica 同卖家去重（DuplicateDetector → EntityMerger）")
    out(f"    输入 listing {dd.get('input_listings', 0)} 条，Detector 候选对 {dd.get('detector_pairs', 0)}，"
        f"领域校验确认 {dd.get('confirmed_pairs', 0)}，拒绝 {dd.get('rejected_pairs', 0)}")
    out(f"    合并 {dd.get('merged_groups', 0)} 组 / 消除重复 {dd.get('merged_listings', 0)} 条 / "
        f"输出 {dd.get('output_listings', 0)} 个条目")
    for g in (dd.get("groups") or [])[:5]:
        out(f"      - {g['seller']} · {g['canonical']} {g.get('edition','')}："
            f"{g['merged']} 条 listing → 1 个条目")
    out("")
    out("[2] 在售/在招/报名中列表（ContextGraph 查询，已排除已出/已定/已满/已结束）")
    items = svc.list_items()
    for cat in ("二手书", "二手物品", "招聘", "活动", "拼单"):
        group = [x for x in items if x["category"] == cat]
        out(f"    {cat}（{len(group)}）")
        for x in group:
            price = "-" if x.get("price") is None else f"{x['price']:g}元"
            out(f"      {x['display_name']} | {price} | {x['first_seen']} | {x['status_label']}")
    out("")
    out("[3] 状态匹配：已确认更新")
    for e in summary.get("status", {}).get("events", [])[:10]:
        out(f"    {e['timestamp']} {e['target']} → {e['status']}（{e['method']}）")
    out("")
    out("[4] 待确认队列（匹配不到 / 多个候选，不下架）")
    pending = pipeline.store.list_pending()
    if not pending:
        out("    （空）")
    for p in pending:
        out(f"    {p['timestamp']} {p['sender_alias']}：{p['text']}")
        out(f"      原因：{p['reason']}")
    out("")
    target = None
    for it in svc.kb.items():
        if it["merge_count"] > 0 and "高等数学上册" in it["title"] and it["status"] == "sold":
            target = it
            break
    if target is None:
        target = next((it for it in svc.kb.items() if it["merge_count"] > 0), svc.kb.items()[0])
    detail = svc.item_detail(target["item_id"])
    out("[5] 条目详情 + ContextGraph.get_neighbors + ProvenanceManager 溯源")
    out(f"    条目：{detail['display_name']}（{detail['item_id']}）")
    out(f"    状态：{detail['status_label']}；图邻居 {len(detail['neighbors'])} 个；"
        f"溯源链 {len(detail['provenance_chain'])} 条")
    for n in detail["neighbors"]:
        if n.get("type") in ("Seller", "Status", "Category", "Item"):
            out(f"      邻居 {n.get('type')}: {n.get('content')} ({n.get('relationship')})")
    for ev in detail["provenance_chain"]:
        src = Path(str(ev.get("source_document") or "")).name
        quote = str(ev.get("source_quote") or "").replace("\n", " ")[:70]
        out(f"      溯源 {src} | {ev.get('source_location')} | {quote}")
    out("")
    out("[6] 自然语言搜索：有没有人出自行车？")
    results = svc.search_items("有没有人出自行车")
    for it in results:
        out(f"    {it['display_name']} | {it['status_label']} | {it.get('price')}元 | "
            f"score={it.get('score')} via={it.get('via_graph')}")
    out("")
    out("[7] 草稿：向在售自行车卖家询价")
    if results:
        draft = svc.draft_message(results[0]["item_id"], "inquiry")
        out("    " + draft["text"])
    out("")
    out("[8] 统计")
    stats = svc.stats()
    out(f"    总条目 {stats['items_total']}，在售 {stats['active_total']}，"
        f"二手成交率 {stats['sold_rate_second_hand']:.1%}，待确认 {stats['pending_status']}")
    out(f"    价格分布 {stats['price_distribution']['buckets']}，"
        f"中位数 {stats['price_distribution']['median']}")
    out("=" * 78)
    text = "\n".join(lines) + "\n"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "demo_output.txt").write_text(text, encoding="utf-8")
    print(f"\n演示输出已保存：{LOG_DIR / 'demo_output.txt'}")
    return text


def _provenance(pipeline: Pipeline, key: str) -> Dict[str, Any]:
    item = pipeline.service._resolve_item(key)
    if not item:
        raise SystemExit(f"未找到条目：{key}")
    prov = pipeline.kb.provenance(item["item_id"])
    return {
        "item_id": item["item_id"],
        "title": item["title"],
        "seller": item["seller_alias"],
        "status": item["status_label"],
        "provenance": prov,
        "lineage_chain": [
            {
                "source_document": e.get("source_document"),
                "source_location": e.get("source_location"),
                "source_quote": e.get("source_quote"),
                "confidence": e.get("confidence"),
                "timestamp": e.get("timestamp"),
            }
            for e in (prov.get("lineage_chain") or [])
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="课题四 群组信息整理助手（Semantica）")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("build", help="清空并全量构建知识库")
    sub.add_parser("demo", help="运行演示并保存 logs/demo_output.txt")

    pa = sub.add_parser("ask", help="自然语言提问（Agent 路由到工具）")
    pa.add_argument("text")
    pa.add_argument("--json", action="store_true")

    pi = sub.add_parser("ingest", help="增量导入一个或多个群聊文件")
    pi.add_argument("paths", nargs="+")

    pb = sub.add_parser("batch", help="批量导入目录中的群聊文件")
    pb.add_argument("--dir", default=str(RAW_DIR), help="群聊 txt 所在目录")

    pl = sub.add_parser("list", help="列出条目")
    pl.add_argument("--category", default=None)
    pl.add_argument("--status", default=None)
    pl.add_argument("--min-price", type=float, default=None)
    pl.add_argument("--max-price", type=float, default=None)
    pl.add_argument("--since", default=None)
    pl.add_argument("--until", default=None)
    pl.add_argument("--include-sold", action="store_true")
    pl.add_argument("--limit", type=int, default=50)
    pl.add_argument("--json", action="store_true")

    ps = sub.add_parser("search", help="模糊搜索条目")
    ps.add_argument("query")
    ps.add_argument("--category", default=None)
    ps.add_argument("--max-price", type=float, default=None)
    ps.add_argument("--include-sold", action="store_true")
    ps.add_argument("--limit", type=int, default=20)
    ps.add_argument("--json", action="store_true")

    pd = sub.add_parser("detail", help="条目详情、图邻居与溯源")
    pd.add_argument("key")
    pd.add_argument("--json", action="store_true")

    pdr = sub.add_parser("draft", help="生成询价/详情/报名草稿")
    pdr.add_argument("key")
    pdr.add_argument("--kind", choices=["inquiry", "detail", "signup"], default="inquiry")
    pdr.add_argument("--json", action="store_true")

    pst = sub.add_parser("stats", help="统计信息")
    pst.add_argument("--json", action="store_true")

    pp = sub.add_parser("provenance", help="查看条目溯源链")
    pp.add_argument("key")
    pp.add_argument("--json", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass
    args = build_parser().parse_args(argv)
    ensure_dirs()
    pipeline = Pipeline()

    if args.command == "build":
        _print_summary(pipeline.build())
        return 0
    if args.command == "demo":
        _demo(pipeline)
        return 0
    if args.command == "ask":
        out = Agent(pipeline).handle(args.text)
        if args.json:
            print(_json(out))
        elif not out.get("ok"):
            print(out.get("error") or "处理失败", file=sys.stderr)
            return 1
        else:
            data = out.get("data")
            if isinstance(data, list):
                _print_items(data)
            elif out.get("tool") == "stats" and isinstance(data, dict):
                print(_json({k: data[k] for k in (
                    "items_total", "active_total", "status_counts", "category_counts",
                    "sold_rate_second_hand", "pending_status",
                )}))
            elif out.get("tool") == "draft_message" and isinstance(data, dict):
                print(data.get("text", ""))
            elif out.get("tool") == "item_detail" and isinstance(data, dict):
                print(_format_detail(data))
            else:
                print(_json(data))
        return 0
    if args.command == "ingest":
        summary = pipeline.ingest_incremental([Path(x) for x in args.paths])
        print(json.dumps(summary.get("ingest", {}), ensure_ascii=False, indent=2))
        _print_summary(summary)
        return 0
    if args.command == "batch":
        d = Path(args.dir)
        paths = sorted(d.glob("*.txt")) if d.is_dir() else [d]
        if not paths:
            print(f"目录中没有 txt：{d}", file=sys.stderr)
            return 1
        summary = pipeline.ingest_incremental(paths)
        print(f"批量导入 {len(paths)} 个文件：")
        for p in paths:
            print(f"  - {p.name}")
        print(json.dumps(summary.get("ingest", {}), ensure_ascii=False, indent=2))
        _print_summary(summary)
        return 0
    if args.command == "list":
        items = pipeline.service.list_items(
            category=args.category, status=args.status, min_price=args.min_price,
            max_price=args.max_price, since=args.since, until=args.until,
            include_sold=args.include_sold, limit=args.limit,
        )
        if args.json:
            print(_json(items))
        else:
            _print_items(items)
        return 0
    if args.command == "search":
        items = pipeline.service.search_items(
            args.query, category=args.category, max_price=args.max_price,
            include_sold=args.include_sold, limit=args.limit,
        )
        if args.json:
            print(_json(items))
        else:
            _print_items(items)
        return 0
    if args.command == "detail":
        detail = pipeline.service.item_detail(args.key)
        if not detail:
            print(f"未找到条目：{args.key}", file=sys.stderr)
            return 1
        print(_json(detail) if args.json else _format_detail(detail))
        return 0
    if args.command == "draft":
        try:
            draft = pipeline.service.draft_message(args.key, args.kind)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(_json(draft) if args.json else draft["text"])
        return 0
    if args.command == "stats":
        stats = pipeline.service.stats()
        if args.json:
            print(_json(stats))
        else:
            print(json.dumps({k: stats[k] for k in (
                "items_total", "active_total", "status_counts", "category_counts",
                "sold_rate_second_hand", "price_distribution", "pending_status",
            )}, ensure_ascii=False, indent=2))
            print(f"图规模：{stats['graph']['entities']} 实体 / {stats['graph']['relationships']} 关系")
        return 0
    if args.command == "provenance":
        try:
            data = _provenance(pipeline, args.key)
        except SystemExit as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(_json(data))
        return 0
    return 2


def _format_detail(detail: Dict[str, Any]) -> str:
    lines = [
        f"条目：{detail.get('display_name')}（{detail.get('item_id')}）",
        f"类别：{detail.get('category')}；状态：{detail.get('status_label')}；"
        f"价格：{detail.get('price')}；卖家：{detail.get('seller_alias')}",
        f"首次出现：{detail.get('first_seen')}；最后出现：{detail.get('last_seen')}；"
        f"合并 listing：{detail.get('merge_count', 0)} 条",
        f"地点：{detail.get('location') or '-'}；成色：{detail.get('condition') or '-'}",
        f"招聘/活动信息：公司={detail.get('company') or '-'} 薪资={detail.get('salary') or '-'} "
        f"时间={detail.get('event_time') or '-'} 地点={detail.get('event_location') or '-'}",
        "",
        "图邻居：",
    ]
    for n in detail.get("neighbors", []):
        lines.append(f"  - {n.get('type')} | {n.get('content')} | {n.get('relationship')}")
    lines.append("")
    lines.append("溯源链：")
    for ev in detail.get("provenance_chain", []):
        lines.append(f"  - {Path(str(ev.get('source_document') or '')).name} | "
                     f"{ev.get('source_location')} | {ev.get('source_quote')}")
    return "\n".join(lines)
