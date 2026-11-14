# -*- coding: utf-8 -*-
"""命令行入口：build/demo/ask/formula/list/calc/stats/provenance/batch。"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .agent import Agent
from .calc import CalcError, evaluate_expression, format_number
from .config import KNOWLEDGE_FILES, ROOT, SYNTHETIC_NOTICE
from .pipeline import build_project
from .services import AssistantService
from .store import BusinessStore


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _json_dump(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


def _print_json(data: Any) -> None:
    print(_json_dump(data))


def _load_service(require_graph: bool = True) -> Optional[AssistantService]:
    service = AssistantService(ROOT)
    if require_graph and not service.kb.kg.get("entities"):
        print("知识库尚未构建。请先运行：python main.py build", file=sys.stderr)
        return None
    return service


def _require_graph(service: AssistantService) -> bool:
    if service.kb.kg.get("entities"):
        return True
    print("知识库尚未构建。请先运行：python main.py build", file=sys.stderr)
    return False


# ----------------------------------------------------------------------
# build
# ----------------------------------------------------------------------
def cmd_build(args: argparse.Namespace) -> int:
    try:
        kb, report = build_project(ROOT)
    except Exception as exc:
        print("构建失败：", type(exc).__name__ + ": " + str(exc), file=sys.stderr)
        return 1
    stats = kb.stats()
    print("Semantica 知识图谱构建成功。")
    print(f"- 实体：{stats['entities']}")
    print(f"- 关系：{stats['relationships']}")
    print(f"- 分块：{stats['chunks']}")
    print(f"- 实体类型：{json.dumps(stats['entity_types'], ensure_ascii=False)}")
    print(f"- 关系类型：{json.dumps(stats['relationship_types'], ensure_ascii=False)}")
    metrics = stats.get("metrics") or {}
    if metrics:
        print("- GraphAnalyzer：节点 {num_nodes}，边 {num_edges}，密度 {density:.6f}，平均度 {avg_degree:.3f}".format(
            num_nodes=metrics.get("num_nodes", 0), num_edges=metrics.get("num_edges", 0),
            density=float(metrics.get("density", 0.0)), avg_degree=float(metrics.get("avg_degree", 0.0)),
        ))
    print("- 知识文件：")
    for name in KNOWLEDGE_FILES:
        path = kb.knowledge_dir / name
        print(f"  {'OK' if path.exists() else 'MISSING'} {name}")
    print("- 说明：全部公式、页码与示例均为课程自编合成资料。")
    return 0


# ----------------------------------------------------------------------
# demo
# ----------------------------------------------------------------------
class _TeeLines:
    def __init__(self) -> None:
        self.lines: List[str] = []

    def line(self, text: Any = "") -> None:
        text = str(text)
        print(text)
        self.lines.append(text)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def cmd_demo(args: argparse.Namespace) -> int:
    out = _TeeLines()
    service = AssistantService(ROOT)
    if not service.kb.kg.get("entities"):
        out.line("知识库为空，先执行一次 Semantica 构建……")
        try:
            _, report = build_project(ROOT)
            service = AssistantService(ROOT)
        except Exception as exc:
            out.line(f"构建失败：{type(exc).__name__}: {exc}")
            out.save(ROOT / "logs" / "demo_output.txt")
            return 1
    agent = Agent(service=service, root=ROOT)
    store = BusinessStore(ROOT)
    session_id = "demo-" + uuid.uuid4().hex[:8]
    out.line("=" * 78)
    out.line("课题五 专业领域问答与计算助手 · 端到端演示")
    out.line("=" * 78)
    out.line("资料说明：" + SYNTHETIC_NOTICE)
    out.line("")

    questions = [
        ("EV100 计算", "使用 N=8、t=1/125 s，求 EV100。"),
        ("景深总深计算", "f=50 mm、N=8、c=0.03 mm、对焦距离 s=3000 mm，求景深总深。"),
        ("缺少参数追问", "f=50 mm、光圈 f/8，求超焦距 H。"),
        ("知识库外拒答", "如何用 Photoshop 给人像磨皮？"),
    ]
    for title, question in questions:
        out.line("-" * 78)
        out.line(f"【{title}】问题：{question}")
        response = agent.run(question)
        store.record_answer(question, response, channel="demo", session_id=session_id)
        out.line(response.get("text", ""))
        out.line(
            "结构化字段：response_type={} formula_id={} value={} unit={} pages={}".format(
                response.get("response_type"), response.get("formula_id"),
                response.get("result_value"), response.get("result_unit"),
                response.get("source_pages"),
            )
        )
        out.line("Agent 工具调用：" + " -> ".join(
            f"{t['tool']}({'ok' if t['ok'] else 'error'})" for t in response.get("agent", {}).get("tool_calls", [])
        ))
        out.line("")

    out.line("-" * 78)
    out.line("【Semantica 图规模与中心性】")
    stats = service.kb.stats()
    out.line(f"实体 {stats['entities']}；关系 {stats['relationships']}；分块 {stats['chunks']}")
    out.line(f"实体类型：{json.dumps(stats['entity_types'], ensure_ascii=False)}")
    out.line(f"关系类型：{json.dumps(stats['relationship_types'], ensure_ascii=False)}")
    metrics = stats.get("metrics") or {}
    out.line(
        "GraphAnalyzer 指标：节点 {num_nodes}，边 {num_edges}，密度 {density:.6f}，平均度 {avg_degree:.3f}".format(
            num_nodes=metrics.get("num_nodes", 0), num_edges=metrics.get("num_edges", 0),
            density=float(metrics.get("density", 0.0)), avg_degree=float(metrics.get("avg_degree", 0.0)),
        )
    )
    out.line("度中心性前 10：")
    for item in stats.get("top_nodes", [])[:10]:
        out.line(f"  - {item['node']}（{item['type']}）：{item['score']:.6f}")

    out.line("")
    out.line("【ContextGraph 公式一跳邻居：EV100】")
    context = service.kb.formula_context("ev100")
    for group, items in sorted(context["grouped"].items()):
        labels = "、".join(str(x.get("content")) for x in items[:8])
        out.line(f"  - {group}（{len(items)}）：{labels}")
    out.line("")
    out.line("【ContextGraph 公式一跳邻居：超焦距】")
    context = service.kb.formula_context("hyperfocal")
    for group, items in sorted(context["grouped"].items()):
        labels = "、".join(str(x.get("content")) for x in items[:8])
        out.line(f"  - {group}（{len(items)}）：{labels}")

    out.line("")
    out.line("【ProvenanceManager 血链：EV100 → 章节/页码/引文】")
    prov = service.provenance_summary("ev100")
    out.line(prov.get("text", ""))
    out.line("")
    out.line("【ProvenanceManager 血链：超焦距】")
    out.line(service.provenance_summary("hyperfocal").get("text", ""))
    out.line("")
    out.line("【知识文件】")
    for name in KNOWLEDGE_FILES:
        path = service.kb.knowledge_dir / name
        out.line(f"  {'OK' if path.exists() else 'MISSING'} {path.name}")
    out.line("")
    out.line("【Agent 轨迹】logs/agent_trace.jsonl；【本次演示输出】logs/demo_output.txt")
    try:
        answer_count = len(store.read_jsonl(store.answers_path))
        out.line(f"业务日志累计作答记录：{answer_count} 条（仅业务状态，不是知识图谱）。")
    except Exception:
        pass
    out.save(ROOT / "logs" / "demo_output.txt")
    return 0


# ----------------------------------------------------------------------
# ask
# ----------------------------------------------------------------------
def cmd_ask(args: argparse.Namespace) -> int:
    service = _load_service(require_graph=True)
    if service is None:
        return 2
    agent = Agent(service=service, root=ROOT)
    if args.direct:
        response = service.answer(args.question)
        response["agent"] = {"run_id": "", "tool_calls": [], "planner": "direct service (--direct)"}
    else:
        response = agent.run(args.question)
    store = BusinessStore(ROOT)
    store.record_answer(args.question, response, channel="ask", session_id="cli-" + uuid.uuid4().hex[:8])
    if args.json:
        _print_json(response)
    else:
        print(response.get("text", ""))
        if args.trace:
            print("\n【Agent 轨迹】")
            for item in response.get("agent_trace", []) or response.get("agent", {}).get("tool_calls", []):
                print(_json_dump(item))
    return 0 if response.get("response_type") != "error" else 1


# ----------------------------------------------------------------------
# formula / list
# ----------------------------------------------------------------------
def _format_detail(detail: Dict[str, Any]) -> str:
    lines = [
        f"【公式】{detail['name']}（{detail['id']}）",
        f"{detail['display']}",
        "【变量】",
    ]
    for var in detail["variables"]:
        lines.append(f"- {var['symbol']}（{var.get('name', '')}，{var.get('role', '')}）："
                     f"单位 {var['unit']}，范围 {var['min']}–{var['max']}")
    lines.append("【适用条件】")
    lines.extend(f"- {c['text']}" for c in detail["conditions"])
    lines.append(f"【示例】{detail.get('example', {}).get('text', '')}")
    lines.append(f"【出处】《摄影曝光与景深计算手册》第 {detail['page']} 页 · "
                 f"{detail['source'].get('section', '')}（合成示例资料，示例页码）")
    lines.append(f"【Semantica 图】{detail['graph']['formula_graph_id']}，一跳邻居 "
                 f"{detail['graph']['neighbor_count']}：{json.dumps(detail['graph']['types'], ensure_ascii=False)}")
    chain = detail.get("provenance", {}).get("chain", [])
    if chain:
        for item in chain:
            lines.append(f"【血链】{item.get('entity_id')} ← {item.get('source_document')} "
                         f"{item.get('source_location')}：{item.get('source_quote')}")
    lines.append("【警告】" + SYNTHETIC_NOTICE)
    return "\n".join(lines)


def cmd_formula(args: argparse.Namespace) -> int:
    service = _load_service(require_graph=True)
    if service is None:
        return 2
    try:
        detail = service.get_formula_detail(args.formula_id)
    except KeyError:
        print(f"未知公式：{args.formula_id}", file=sys.stderr)
        return 2
    if args.json:
        _print_json(detail)
    else:
        print(_format_detail(detail))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    service = AssistantService(ROOT)
    rows = service.list_formulas()
    if args.json:
        _print_json(rows)
        return 0
    print(f"{'id':22} {'名称':24} {'输出':10} {'单位':12} 页码")
    print("-" * 90)
    for row in rows:
        print(f"{row['id']:22} {row['name']:24} {row['output_symbol']:10} {row['unit']:12} {row['page']}")
    return 0


# ----------------------------------------------------------------------
# calc
# ----------------------------------------------------------------------
def _parse_num(text: str) -> float:
    return float(evaluate_expression(text.replace(" ", ""), {}))


def cmd_calc(args: argparse.Namespace) -> int:
    service = _load_service(require_graph=True)
    if service is None:
        return 2
    assignments: Dict[str, float] = {}
    units: Dict[str, str] = {}
    try:
        for item in args.set or []:
            if "=" not in item:
                raise ValueError(f"--set 需要 symbol=value：{item}")
            symbol, value = item.split("=", 1)
            assignments[symbol.strip()] = _parse_num(value.strip())
        for item in args.unit or []:
            if "=" not in item:
                raise ValueError(f"--unit 需要 symbol=unit：{item}")
            symbol, unit = item.split("=", 1)
            units[symbol.strip()] = unit.strip()
    except (ValueError, CalcError) as exc:
        print(f"参数解析失败：{exc}", file=sys.stderr)
        return 2
    result = service.calculate(args.formula_id, assignments, units, args.output_unit, question="CLI calc")
    if args.json:
        _print_json(result)
        return 0 if result.get("ok") else 2
    if result.get("ok"):
        out = result["output"]
        print(f"【结果】{out['symbol']} = {format_number(out['value'])} {out['unit']}")
        print(f"【公式】{result['display']}")
        print(f"【代入】{result.get('substitution', '')}")
        print("【过程】")
        for step in result.get("steps", []):
            print(f"- {step}")
        print(f"【出处】《摄影曝光与景深计算手册》第 {result['source']['page']} 页 · "
              f"{result['source'].get('section', '')}（合成示例资料，示例页码）")
        if result.get("warnings"):
            print("【提示】" + "；".join(str(w) for w in result["warnings"]))
        return 0
    print(f"【未计算】{result.get('error')}")
    if result.get("missing"):
        print("【缺少参数】" + "、".join(str(m.get("symbol")) for m in result["missing"]))
    if result.get("source"):
        print(f"【出处】第 {result['source'].get('page')} 页 · {result['source'].get('section', '')}")
    return 2


# ----------------------------------------------------------------------
# stats / provenance
# ----------------------------------------------------------------------
def cmd_stats(args: argparse.Namespace) -> int:
    service = AssistantService(ROOT)
    if not _require_graph(service):
        return 2
    stats = service.kb.stats()
    if args.json:
        _print_json(stats)
        return 0
    print("【Semantica 图统计】")
    print(f"实体：{stats['entities']}；关系：{stats['relationships']}；分块：{stats['chunks']}")
    print(f"实体类型：{json.dumps(stats['entity_types'], ensure_ascii=False)}")
    print(f"关系类型：{json.dumps(stats['relationship_types'], ensure_ascii=False)}")
    metrics = stats.get("metrics") or {}
    print("GraphAnalyzer：" + json.dumps(metrics, ensure_ascii=False))
    print("度中心性 top：")
    for item in stats.get("top_nodes", [])[:15]:
        print(f"- {item['node']}（{item['type']}）：{float(item['score']):.6f}")
    return 0


def cmd_provenance(args: argparse.Namespace) -> int:
    service = _load_service(require_graph=True)
    if service is None:
        return 2
    summary = service.provenance_summary(args.entity)
    if args.json:
        _print_json(summary)
    else:
        print(summary.get("text", ""))
    return 0 if summary.get("ok") else 1


# ----------------------------------------------------------------------
# batch
# ----------------------------------------------------------------------
def _iter_batch_questions(path: Path) -> Iterable[Tuple[str, str]]:
    files: List[Path] = []
    if path.is_dir():
        files = sorted([p for p in path.iterdir() if p.suffix.lower() in {".jsonl", ".txt", ".md"}])
    else:
        files = [path]
    for file in files:
        if not file.exists():
            raise FileNotFoundError(file)
        for line_no, line in enumerate(file.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            question = line
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                    question = obj.get("question") or obj.get("q") or ""
                except json.JSONDecodeError:
                    pass
            if question:
                yield f"{file.name}:{line_no}", question


def cmd_batch(args: argparse.Namespace) -> int:
    service = _load_service(require_graph=True)
    if service is None:
        return 2
    source = Path(args.path)
    try:
        items = list(_iter_batch_questions(source))
    except Exception as exc:
        print(f"读取批次失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    store = BusinessStore(ROOT)
    session_id = "batch-" + uuid.uuid4().hex[:8]
    output = Path(args.output) if args.output else ROOT / "logs" / "batch_results.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    success = failed = 0
    with output.open("w", encoding="utf-8") as fh:
        for item_id, question in items:
            try:
                response = service.answer(question)
                ok = response.get("response_type") != "error"
                record = {
                    "item_id": item_id, "question": question,
                    "response_type": response.get("response_type"),
                    "formula_id": response.get("formula_id"),
                    "result_value": response.get("result_value"),
                    "result_unit": response.get("result_unit"),
                    "source_pages": response.get("source_pages", []),
                    "ok": ok, "error": response.get("error"),
                }
            except Exception as exc:
                record = {
                    "item_id": item_id, "question": question,
                    "ok": False, "error": f"{type(exc).__name__}: {exc}", "response_type": "error",
                }
                ok = False
            records.append(record)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            store.record_answer(question, record, channel="batch", session_id=session_id)
            success += 1 if ok else 0
            failed += 0 if ok else 1
    summary = {"total": len(records), "success": success, "failed": failed,
               "output": str(output), "source": str(source)}
    store.record_batch(records, summary, source=str(source))
    if args.json:
        _print_json(summary)
    else:
        print(f"批处理完成：共 {len(records)} 条，成功 {success}，失败 {failed}。")
        print(f"逐条结果：{output}")
    return 0 if failed == 0 else 1


# ----------------------------------------------------------------------
# parser
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photography-assistant",
        description="摄影曝光与景深计算助手（Semantica 知识图谱 + 安全计算）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="重建 Semantica 知识图谱")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("demo", help="端到端演示并写 logs/demo_output.txt")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("ask", help="自然语言问答（默认经 Agent）")
    p.add_argument("question")
    p.add_argument("--json", action="store_true")
    p.add_argument("--trace", action="store_true", help="在文本输出后附 Agent 轨迹")
    p.add_argument("--direct", action="store_true", help="绕过 Agent 直接调用业务服务")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("formula", help="显示公式卡详情")
    p.add_argument("formula_id")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_formula)

    p = sub.add_parser("list", help="列出全部公式")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("calc", help="按公式 id 与参数计算")
    p.add_argument("formula_id")
    p.add_argument("--set", action="append", metavar="SYMBOL=VALUE")
    p.add_argument("--unit", action="append", metavar="SYMBOL=UNIT")
    p.add_argument("--output-unit", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_calc)

    p = sub.add_parser("stats", help="Semantica 图规模与中心性")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("provenance", help="查看实体血链")
    p.add_argument("entity")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_provenance)

    p = sub.add_parser("batch", help="批量处理 JSONL/目录")
    p.add_argument("path")
    p.add_argument("--output", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_batch)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _configure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception:
        traceback.print_exc()
        return 1
