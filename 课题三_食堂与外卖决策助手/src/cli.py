# -*- coding: utf-8 -*-
"""命令行入口：build / demo / profile / menu / recommend / rate /
history / order / stats / provenance / batch。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, TextIO

from .agent import DecisionAgent
from .config import PROJECT_ROOT, write_json
from .extract import build_knowledge_base
from .semantica_kb import SemanticaKB
from .services import DecisionService
from .store import AppStore


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def _app_store(root: Path) -> AppStore:
    return AppStore(
        root / "data" / "app_state.db",
        raw_ratings_path=root / "data" / "raw" / "ratings.json",
    )


def _load_service(root: Path) -> DecisionService:
    store = _app_store(root)
    kb = SemanticaKB(root, namespace="canteen_delivery")
    built = None
    if not kb.kg.get("entities"):
        built = build_knowledge_base(root, kb=kb, ratings_summary=store.all_dish_rating_summary())
    return DecisionService(
        root, kb=kb, store=store,
        menu=built["menu"] if built else None,
        preferences=built["preferences"] if built else None,
        auto_build=False,
    )


def _format_constraints(data: Dict[str, Any]) -> str:
    c = data.get("constraints") or {}
    return (
        f"预算≤{c.get('budget')}元｜辣度≤{c.get('spicy_tolerance')}｜"
        f"过敏原={c.get('allergens') or []}｜忌口={c.get('avoid_ingredients') or []}｜"
        f"目标={c.get('goals') or []}"
    )


def print_recommendation(data: Dict[str, Any], out: TextIO = sys.stdout) -> None:
    print(f"查询：{data.get('query') or '（使用默认偏好）'}", file=out)
    print("约束：" + _format_constraints(data), file=out)
    notes = data.get("notes") or []
    for note in notes:
        print(f"提示：{note}", file=out)
    excluded = data.get("excluded_summary") or {}
    print(
        "硬过滤：候选 {candidates}/{total}｜过敏冲突 {allergen_conflict}｜"
        "忌口冲突 {avoid_conflict}｜未知过敏原 {unknown_allergen}｜预算超限 {over_budget}｜"
        "辣度超限 {too_spicy}｜黑名单窗口 {blacklisted_venue}｜图校验失败 {graph_unverified}".format(
            **{k: excluded.get(k, 0) for k in (
                "candidates", "total", "allergen_conflict", "avoid_conflict",
                "unknown_allergen", "over_budget", "too_spicy",
                "blacklisted_venue", "graph_unverified",
            )}
        ),
        file=out,
    )
    if data.get("no_result"):
        print("结果：没有可用推荐。", file=out)
        return
    print(f"结果：{len(data.get('recommendations') or [])} 个推荐（MMR 多样性选择）", file=out)
    for idx, rec in enumerate(data.get("recommendations") or [], 1):
        print(
            f"\n{idx}. [{rec['dish_id']}] {rec['name']}｜¥{rec['price']:.1f}｜"
            f"{rec['venue_name']}（{rec.get('venue_type')}）｜综合得分 {rec['score']:.3f}",
            file=out,
        )
        print(
            f"   辣度 {rec['spicy']}｜标签 {'、'.join(rec.get('tags') or [])}｜"
            f"蛋白质 {rec['protein_g']}g｜蔬菜 {rec['vegetable_g']}g｜"
            f"评分 {rec['rating']}/5（{rec['rating_count']}）",
            file=out,
        )
        print("   推荐理由：", file=out)
        for reason in rec.get("reasons") or []:
            print(f"   - {reason}", file=out)
    diversity = data.get("diversity") or {}
    if diversity:
        print(
            f"\n多样性：不同窗口 {diversity.get('unique_venues')} 个｜"
            f"最大两两相似度 {diversity.get('max_pairwise_similarity')}｜"
            f"MMR λ={diversity.get('mmr_lambda')}",
            file=out,
        )


# ----------------------------------------------------------------------
# build
# ----------------------------------------------------------------------
def cmd_build(root: Path) -> int:
    store = _app_store(root)
    kb = SemanticaKB(root, namespace="canteen_delivery")
    try:
        built = build_knowledge_base(
            root, kb=kb, ratings_summary=store.all_dish_rating_summary(),
        )
    except Exception as exc:
        print(f"[FAIL] 知识图构建失败：{exc}", file=sys.stderr)
        return 1
    stats = kb.stats()
    validation = built["validation"]
    print("[OK] Semantica 知识图构建完成（合成数据）")
    print(
        f"菜单：{validation['dishes']} 道菜 / {validation['venues']} 个窗口店铺"
        f"（食堂 {validation['canteens']} + 外卖 {validation['delivery']}），"
        f"价格 {validation['price_min']:.0f}-{validation['price_max']:.0f} 元"
    )
    print(f"抽取输入：{built['extraction_stats']['raw_entity_entries']} 个实体条目 / "
          f"{built['extraction_stats']['raw_relationships']} 条关系（合并前）")
    print(
        f"Semantica 图：{stats['entities']} 个节点 / {stats['relationships']} 条边；"
        f"ContextGraph {stats['context_graph_nodes']} 节点 / {stats['context_graph_edges']} 边"
    )
    print(f"节点类型：{stats['node_types']}")
    print(f"关系统计：{stats['relationship_types']}")
    print(f"图指标：{stats['metrics']}")
    print("度中心性 Top5：")
    for row in stats["top_nodes"][:5]:
        print(f"  - {row['name']} ({row['node']}): {row['score']}")
    print("知识文件：")
    required = ("kg.json", "kg.ttl", "kg.graphml", "context_graph.json", "provenance.db", "chunks.jsonl")
    missing = []
    for name, exists in stats["files"].items():
        print(f"  {'[OK]' if exists else '[MISS]'} data/knowledge/{name}")
    for name in required:
        if not stats["files"].get(name):
            missing.append(name)
    if missing:
        print(f"[FAIL] 缺少文件：{missing}", file=sys.stderr)
        return 1
    if stats.get("export_errors"):
        print(f"[WARN] 导出警告：{stats['export_errors']}", file=sys.stderr)
    return 0


# ----------------------------------------------------------------------
# demo
# ----------------------------------------------------------------------
def cmd_demo(root: Path) -> int:
    lines: List[str] = []

    def emit(text: str = "") -> None:
        print(text)
        lines.append(text)

    demo_db = root / "data" / "demo_state.db"
    for suffix in ("", "-wal", "-shm"):
        path = Path(str(demo_db) + suffix)
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass
    trace_path = root / "logs" / "agent_trace.jsonl"
    try:
        if trace_path.exists():
            trace_path.unlink()
    except OSError:
        pass
    decisions_path = root / "logs" / "semantica_decisions.jsonl"
    try:
        if decisions_path.exists():
            decisions_path.unlink()
    except OSError:
        pass

    store = AppStore(demo_db)
    kb = SemanticaKB(root, namespace="canteen_delivery")
    emit("=" * 78)
    emit("课题三 食堂与外卖决策助手 · 端到端 Demo（合成数据）")
    emit("=" * 78)
    emit("[1/7] 构建 Semantica 知识图")
    try:
        built = build_knowledge_base(
            root, kb=kb, ratings_summary=store.all_dish_rating_summary(),
        )
    except Exception as exc:
        emit(f"[FAIL] 构建失败：{exc}")
        (root / "logs" / "demo_output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 1
    stats = kb.stats()
    validation = built["validation"]
    emit(f"  Semantica 图规模：{stats['entities']} 个节点，{stats['relationships']} 条边")
    emit(f"  ContextGraph：{stats['context_graph_nodes']} 个节点，{stats['context_graph_edges']} 条边")
    emit(f"  节点类型：{stats['node_types']}")
    emit(f"  关系类型：{stats['relationship_types']}")
    emit(f"  图指标：{stats['metrics']}")
    emit("  度中心性 Top5：")
    for row in stats["top_nodes"][:5]:
        emit(f"    - {row['name']} ({row['node']}): {row['score']}")
    d04 = next(iter(validation["peanut_dishes"]), "D04")
    lineage = kb.provenance(f"DISH:{d04}")
    chain = lineage.get("lineage_chain") or []
    emit(f"  溯源示例 DISH:{d04}：来源 {lineage.get('source_documents')}，"
         f"链长度 {len(chain)}，完整性校验 {lineage.get('integrity_verified')}")
    if chain:
        entry = chain[0]
        emit(f"    位置：{entry.get('source_location')}｜原文：{entry.get('source_quote')}")
    files = kb.knowledge_files()
    emit("  知识文件：" + "、".join(name for name, ok in files.items() if ok))

    service = DecisionService(
        root, kb=kb, store=store, menu=built["menu"], preferences=built["preferences"],
        auto_build=False,
    )
    agent = DecisionAgent(service, kb=kb, trace_path=trace_path)

    emit("")
    emit("[2/7] 过敏原 / 忌口安全遍历（Semantica ContextGraph.get_neighbors）")
    safety_demo = kb.get_dish_safety(d04)
    emit(f"  {d04} {service.dish_by_id(d04)['name']}：")
    emit(f"    图校验={safety_demo['graph_verified']}，配料={safety_demo['ingredients']}，"
         f"过敏原={safety_demo['allergens']}，状态={safety_demo['allergen_status']}")
    emit(f"    遍历 {len(safety_demo['traversal'])} 个邻居节点（Dish→CONTAINS→Ingredient→HAS_ALLERGEN→Allergen）")
    cilantro_id = next((d for d in validation["cilantro_dishes"] if d != d04), None)
    if cilantro_id:
        cilantro_safety = kb.get_dish_safety(cilantro_id)
        emit(f"  {cilantro_id} {service.dish_by_id(cilantro_id)['name']}：配料含 "
             f"{[i for i in cilantro_safety['ingredients'] if '香菜' in i]}，将按忌口排除")
    emit(f"  未知过敏原菜品：{validation['unknown_allergen_dishes']}（默认排除并提示）")

    emit("")
    emit("[3/7] 推荐 3 个菜品（先硬过滤，再软打分与 MMR）")
    first = service.recommend("想吃点清淡的，15 块以内", count=3)
    print_recommendation(first)
    emit("")
    emit("[4/7] 生成点单清单")
    if first["recommendations"]:
        dish_ids = [r["dish_id"] for r in first["recommendations"][:2]]
        slip = service.make_order_slip(dish_ids=dish_ids, note="少盐；请勿加香菜")
        emit(f"  点单号：{slip['order_id']}")
        for group in slip["venues"]:
            emit(f"  窗口/店铺：{group['venue_name']}（{group['location']}），配送费 ¥{group['delivery_fee']:.1f}")
            for item in group["items"]:
                emit(f"    - {item['dish_id']} {item['name']} ¥{item['price']:.1f}")
        emit(f"  餐费 ¥{slip['food_total']:.1f} + 配送费 ¥{slip['delivery_fee_total']:.1f} = 合计 ¥{slip['total']:.1f}")
        for note in slip["notes"]:
            emit(f"  备注：{note}")
    else:
        emit("  没有可下单的推荐。")

    emit("")
    emit("[5/7] 连续差评与窗口黑名单（最近 5 次窗口中 ≥2 次 ≤2 星）")
    target_venue = first["recommendations"][0]["venue_id"] if first["recommendations"] else "V1"
    venue_name = service.venues.get(target_venue, {}).get("name", target_venue)
    venue_dishes = service.dish_ids_for_venue(target_venue)[:5]
    emit(f"  目标窗口：{venue_name}（{target_venue}），对 {len(venue_dishes)} 道菜连续打分")
    blacklist_feedback = None
    for dish_id, stars in zip(venue_dishes, (1, 1, 2, 2, 2)):
        rated = service.rate_dish(dish_id, stars, "合成演示差评")
        feedback = rated["feedback"]
        emit(f"    {dish_id} → {stars} 星；最近 {feedback['recent_count']} 次中 ≤2 星 "
             f"{feedback['recent_low_count']} 次；黑名单={feedback['blacklisted']}")
        blacklist_feedback = feedback
    emit(f"  黑名单状态：{store.is_blacklisted(target_venue)}；"
         f"原因：{(blacklist_feedback or {}).get('reason') or '无'}")
    emit("  安全策略：评分反馈不会放宽过敏原/忌口，偏好保持："
         f"过敏原={service.get_preferences()['allergens']}，忌口={service.get_preferences()['avoid_ingredients']}")

    emit("")
    emit("[6/7] 拉黑后再次推荐（通过 Agent 工具）")
    rerun = agent.call_tool("recommend", query="想吃点清淡的，15 块以内", count=3)
    if rerun["ok"]:
        rerun_data = rerun["data"]
        print_recommendation(rerun_data)
        venues_after = {r["venue_id"] for r in rerun_data.get("recommendations") or []}
        emit(f"  再推荐窗口：{sorted(venues_after)}；黑名单窗口 {target_venue} 是否仍出现："
             f"{target_venue in venues_after}")
    else:
        emit(f"  Agent 推荐失败：{rerun['error']}")

    emit("")
    emit("[7/7] 审计、轨迹与 Semantica 决策")
    trace_rows = agent.trace_records(limit=20)
    emit(f"  Agent 工具轨迹：logs/agent_trace.jsonl，{len(trace_rows)} 条")
    if trace_rows:
        last = trace_rows[-1]
        emit(f"    最近一条：tool={last['tool']} ok={last['ok']} latency={last['latency_ms']}ms "
             f"decision_id={last.get('decision_id')}")
    try:
        decision_lines = decisions_path.read_text(encoding="utf-8").splitlines() if decisions_path.exists() else []
    except OSError:
        decision_lines = []
    emit(f"  Semantica 决策审计：logs/semantica_decisions.jsonl，{len(decision_lines)} 条")
    emit(f"  最终 Semantica 图规模：{kb.stats()['entities']} 节点 / {kb.stats()['relationships']} 边")
    emit(f"  知识文件：{kb.knowledge_dir.as_posix()}")
    emit("  Demo 完成。所有数据均为合成数据；过敏与忌口必须人工确认。")

    (root / "logs" / "demo_output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


# ----------------------------------------------------------------------
# 查询命令
# ----------------------------------------------------------------------
def cmd_profile(root: Path, args: argparse.Namespace) -> int:
    service = _load_service(root)
    prefs = service.get_preferences()
    blacklist = service.store.blacklist()
    if args.json:
        _print_json({"preferences": prefs, "blacklist": blacklist})
    else:
        print("当前有效偏好（初始来自 data/raw/preferences.json，运行时存 SQLite）：")
        print(json.dumps(prefs, ensure_ascii=False, indent=2))
        print(f"黑名单：{json.dumps(blacklist, ensure_ascii=False)}")
    return 0


def cmd_menu(root: Path, args: argparse.Namespace) -> int:
    service = _load_service(root)
    data = service.search_menu(
        query=args.query or "", venue_id=args.venue, tag=args.tag,
        max_price=args.max_price, limit=args.limit,
    )
    if args.json:
        _print_json(data)
        return 0
    print(f"菜单检索：{data['total_matches']} 条匹配，显示 {data['count']} 条")
    for item in data["items"]:
        print(
            f"- {item['dish_id']} {item['name']}｜¥{item['price']:.1f}｜"
            f"{item['venue_name']}｜辣度 {item['spicy']}｜标签 {'、'.join(item['tags'])}｜"
            f"过敏原={item['allergens'] or '无'}（{item['allergen_status']}）"
        )
    return 0


def cmd_recommend(root: Path, args: argparse.Namespace) -> int:
    service = _load_service(root)
    agent = DecisionAgent(service, kb=service.kb)
    overrides: Dict[str, Any] = {}
    if args.budget is not None:
        overrides["budget"] = args.budget
    if args.spicy is not None:
        overrides["spicy_tolerance"] = args.spicy
    if args.allergen:
        overrides["allergens"] = args.allergen
    if args.avoid:
        overrides["avoid_ingredients"] = args.avoid
    result = agent.call_tool(
        "recommend", query=args.query or "", count=args.count,
        **overrides,
    )
    if not result["ok"]:
        print(f"[FAIL] {result['error']}", file=sys.stderr)
        return 1
    if args.json:
        _print_json(result["data"])
    else:
        print_recommendation(result["data"])
        print(f"\n来源：{result['source']}")
    return 0


def cmd_rate(root: Path, args: argparse.Namespace) -> int:
    service = _load_service(root)
    agent = DecisionAgent(service, kb=service.kb)
    if args.dish:
        result = agent.call_tool("rate_dish", dish_id=args.dish, stars=args.stars, comment=args.comment or "")
    else:
        result = agent.call_tool("rate_venue", venue_id=args.venue, stars=args.stars, comment=args.comment or "")
    if not result["ok"]:
        print(f"[FAIL] {result['error']}", file=sys.stderr)
        return 1
    data = result["data"]
    print(f"已评分：{data['rating']['target_type']} {data['rating']['target_id']} → {args.stars} 星")
    feedback = data["feedback"]
    print(f"最近 {feedback['recent_count']} 次中 ≤2 星 {feedback['recent_low_count']} 次；"
          f"窗口黑名单={feedback['blacklisted']}")
    if feedback.get("newly_blacklisted"):
        print(f"[BLACKLIST] {feedback['reason']}")
    print(f"安全：{data['safety_policy']}")
    print(f"图写回：{data.get('graph_sync')}")
    return 0


def cmd_history(root: Path, args: argparse.Namespace) -> int:
    service = _load_service(root)
    data = service.history(limit=args.limit)
    if args.json:
        _print_json(data)
        return 0
    print(f"推荐历史（最近 {len(data['recommendation_history'])} 条）：")
    for item in data["recommendation_history"]:
        print(f"- #{item['id']} {item['created_at']}｜{item['query'] or '(默认)'}｜"
              f"{item['dish_ids'] or '无结果'}｜{item['names'] or ''}")
    print(f"\n评分记录（{len(data['ratings'])} 条）：")
    for rating in data["ratings"]:
        print(f"- {rating['created_at']}｜{rating['target_type']}:{rating['target_id']}｜"
              f"{rating['stars']} 星｜{rating['comment']}")
    print(f"\n黑名单：{json.dumps(data['blacklist'], ensure_ascii=False)}")
    print(f"审计记录：{len(data['audit'])} 条（SQLite audit_log）")
    return 0


def cmd_order(root: Path, args: argparse.Namespace) -> int:
    service = _load_service(root)
    agent = DecisionAgent(service, kb=service.kb)
    dish_ids = None
    if args.dishes:
        dish_ids = [x.strip() for x in args.dishes.split(",") if x.strip()]
    result = agent.call_tool("make_order_slip", dish_ids=dish_ids, note=args.note or "")
    if not result["ok"]:
        print(f"[FAIL] {result['error']}", file=sys.stderr)
        return 1
    slip = result["data"]
    if args.json:
        _print_json(slip)
        return 0
    print(f"点单号：{slip['order_id']}")
    for group in slip["venues"]:
        print(f"窗口/店铺：{group['venue_name']}（{group['location']}）｜配送费 ¥{group['delivery_fee']:.1f}")
        for item in group["items"]:
            print(f"  - {item['dish_id']} {item['name']} ¥{item['price']:.1f}")
    print(f"餐费 ¥{slip['food_total']:.1f} + 配送费 ¥{slip['delivery_fee_total']:.1f} = 合计 ¥{slip['total']:.1f}")
    for note in slip["notes"]:
        print(f"备注：{note}")
    return 0


def cmd_stats(root: Path, args: argparse.Namespace) -> int:
    service = _load_service(root)
    stats = service.kb.stats()
    if args.json:
        _print_json(stats)
        return 0
    print(f"Semantica 图：{stats['entities']} 节点 / {stats['relationships']} 边")
    print(f"ContextGraph：{stats['context_graph_nodes']} 节点 / {stats['context_graph_edges']} 边")
    print(f"节点类型：{stats['node_types']}")
    print(f"关系类型：{stats['relationship_types']}")
    print(f"图指标：{stats['metrics']}")
    print("度中心性 Top10：")
    for row in stats["top_nodes"]:
        print(f"- {row['name']} ({row['node']}): {row['score']}")
    print("知识文件：")
    for name, exists in stats["files"].items():
        print(f"  {'[OK]' if exists else '[MISS]'} data/knowledge/{name}")
    if stats.get("export_errors"):
        print(f"导出警告：{stats['export_errors']}")
    return 0


def cmd_provenance(root: Path, args: argparse.Namespace) -> int:
    service = _load_service(root)
    kb = service.kb
    raw = args.entity
    entity_id = raw
    if raw in service.dish_map:
        entity_id = f"DISH:{raw}"
    elif raw in service.venues:
        entity_id = f"VENUE:{raw}"
    elif raw.startswith(("DISH:", "VENUE:", "ING:", "ALLERGEN:", "TAG:")):
        entity_id = raw
    else:
        node = kb.find_node(raw)
        if node:
            entity_id = str(node["id"])
    lineage = kb.provenance(entity_id)
    if not lineage:
        print(f"[FAIL] 未找到实体或血链：{raw}（解析为 {entity_id}）", file=sys.stderr)
        return 2
    print(f"实体：{lineage.get('entity_id')}")
    print(f"来源文档：{lineage.get('source_documents')}")
    print(f"血链长度：{len(lineage.get('lineage_chain') or [])}｜完整性校验：{lineage.get('integrity_verified')}")
    print(f"首次记录：{lineage.get('first_seen')}｜最近更新：{lineage.get('last_updated')}")
    for idx, entry in enumerate((lineage.get("lineage_chain") or [])[:5], 1):
        print(
            f"{idx}. source={entry.get('source_document')}｜location={entry.get('source_location')}｜"
            f"quote={entry.get('source_quote')}｜confidence={entry.get('confidence')}"
        )
    return 0


# ----------------------------------------------------------------------
# batch
# ----------------------------------------------------------------------
def _iter_batch_items(input_path: Path) -> Iterable[Dict[str, Any]]:
    files: List[Path] = []
    if input_path.is_dir():
        files = sorted(input_path.glob("*.jsonl"))
    else:
        files = [input_path]
    for path in files:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                yield {"_input": str(path), "_line": line_no, "_parse_error": str(exc)}
                continue
            if isinstance(item, dict):
                item["_input"] = str(path)
                item["_line"] = line_no
                yield item
            else:
                yield {"_input": str(path), "_line": line_no, "_parse_error": "JSONL 行必须是对象"}


def cmd_batch(root: Path, args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[FAIL] 输入不存在：{input_path}", file=sys.stderr)
        return 2
    service = _load_service(root)
    agent = DecisionAgent(service, kb=service.kb)
    records = []
    success = failed = 0
    for item in _iter_batch_items(input_path):
        if "_parse_error" in item:
            failed += 1
            records.append({
                "input": item.get("_input"), "line": item.get("_line"),
                "ok": False, "error": item["_parse_error"],
            })
            continue
        tool = item.get("tool") or item.get("action")
        params = item.get("params") if isinstance(item.get("params"), dict) else {
            key: value for key, value in item.items()
            if not key.startswith("_") and key not in ("tool", "action", "params")
        }
        if not tool:
            failed += 1
            records.append({
                "input": item.get("_input"), "line": item.get("_line"),
                "ok": False, "error": "缺少 tool/action 字段",
            })
            continue
        result = agent.call_tool(str(tool), **params)
        if result["ok"]:
            success += 1
        else:
            failed += 1
        records.append({
            "input": item.get("_input"), "line": item.get("_line"),
            "tool": tool, "ok": result["ok"], "error": result["error"],
            "summary": agent._summarize(result.get("data")),
        })
    summary = {
        "input": str(input_path),
        "total": len(records),
        "success": success,
        "failed": failed,
        "records": records,
    }
    output = root / "logs" / "batch_summary.json"
    write_json(output, summary)
    print(f"批量处理完成：{summary['total']} 条，成功 {success}，失败 {failed}")
    print(f"汇总：{output}")
    for record in records:
        if not record["ok"]:
            print(f"[FAIL] {record.get('input')}:{record.get('line')} {record.get('error')}")
    return 0 if failed == 0 else 1


# ----------------------------------------------------------------------
# 参数解析
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="课题三 食堂与外卖决策助手（Semantica 0.7.0 / 合成数据）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="重建 Semantica 知识图与导出文件")
    p.set_defaults(func=lambda root, args: cmd_build(root))

    p = sub.add_parser("demo", help="端到端演示并写入 logs/demo_output.txt")
    p.set_defaults(func=lambda root, args: cmd_demo(root))

    p = sub.add_parser("profile", help="显示有效偏好与黑名单")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("menu", help="检索菜单")
    p.add_argument("query", nargs="?", default="")
    p.add_argument("--venue")
    p.add_argument("--tag")
    p.add_argument("--max-price", type=float)
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_menu)

    p = sub.add_parser("recommend", help="推荐 2-3 个菜品")
    p.add_argument("--query", "-q", default="")
    p.add_argument("--count", "-n", type=int, choices=(2, 3), default=3)
    p.add_argument("--budget", type=float)
    p.add_argument("--spicy", type=int, choices=(0, 1, 2, 3))
    p.add_argument("--allergen", action="append")
    p.add_argument("--avoid", action="append")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_recommend)

    p = sub.add_parser("rate", help="给菜品或窗口打 1-5 星")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--dish")
    target.add_argument("--venue")
    p.add_argument("--stars", type=int, choices=(1, 2, 3, 4, 5), required=True)
    p.add_argument("--comment", default="")
    p.set_defaults(func=cmd_rate)

    p = sub.add_parser("history", help="显示推荐/评分/黑名单/审计历史")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_history)

    p = sub.add_parser("order", help="生成点单清单")
    p.add_argument("--dishes", help="逗号分隔的菜品编号；省略用最近推荐")
    p.add_argument("--note", default="")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_order)

    p = sub.add_parser("stats", help="Semantica 图规模、中心性与文件")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("provenance", help="查询实体溯源血链")
    p.add_argument("entity", help="实体 ID 或名称，例如 D04 / DISH:D04 / 花生")
    p.set_defaults(func=cmd_provenance)

    p = sub.add_parser("batch", help="逐行处理 JSONL 或目录内 JSONL 工具调用")
    p.add_argument("--input", required=True)
    p.set_defaults(func=cmd_batch)
    return parser


def main(argv: Optional[Sequence[str]] = None, root: Optional[Path] = None) -> int:
    root = Path(root) if root else PROJECT_ROOT
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(root, args))
    except KeyboardInterrupt:
        print("已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"[FAIL] {exc.__class__.__name__}: {exc}", file=sys.stderr)
        return 1
