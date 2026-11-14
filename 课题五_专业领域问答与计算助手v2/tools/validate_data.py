# -*- coding: utf-8 -*-
"""数据一致性校验：公式卡、页码、引文、示例、依赖、来源元数据。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calc import evaluate_card, expression_symbols  # noqa: E402
from src.config import FORMULAS_PATH, MANUAL_PATH, SOURCES_PATH  # noqa: E402
from src.extract import load_formulas, split_manual_pages, validate_against_manual  # noqa: E402
from src.jsonutil import write_json  # noqa: E402


def main() -> int:
    errors: List[str] = []
    checks: List[str] = []
    cards = load_formulas()
    by_id = {c["id"]: c for c in cards}
    manual = MANUAL_PATH.read_text(encoding="utf-8")
    pages = split_manual_pages(manual)
    sources = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))

    checks.append(f"公式卡 {len(cards)} 张")
    if len(cards) != 32:
        errors.append(f"公式卡数量应为 32，实际 {len(cards)}")
    if len(pages) != 30:
        errors.append(f"汇编页数应为 30，实际 {len(pages)}")
    if sorted(pages) != list(range(1, 31)):
        errors.append("页标记不连续")
    if "合成示例" in manual:
        errors.append("汇编仍含“合成示例”字样")

    # 引文逐页命中
    try:
        validate_against_manual(cards, MANUAL_PATH)
        checks.append("32 张公式卡的中文引文均逐字命中对应页")
    except Exception as exc:
        errors.append(str(exc))

    # 来源元数据
    source_ids = {s["id"] for s in sources.get("sources", [])}
    for card in cards:
        src = card["source"]
        if not src.get("url", "").startswith("https://"):
            errors.append(f"{card['id']} 缺少 HTTPS 来源 URL")
        if not src.get("revision"):
            errors.append(f"{card['id']} 缺少修订号")
        if "CC BY-SA" not in src.get("license", ""):
            errors.append(f"{card['id']} 缺少 CC BY-SA 许可")
        if int(src["page"]) not in pages:
            errors.append(f"{card['id']} 页码 {src['page']} 不存在")
    checks.append(f"来源元数据 {len(sources.get('sources', []))} 条")

    # 示例与表达式
    for card in cards:
        try:
            result = evaluate_card(card, card["example"]["inputs"], by_id)
        except Exception as exc:
            errors.append(f"{card['id']} 示例计算失败：{type(exc).__name__}: {exc}")
            continue
        expected = card["example"]["output"]["value"]
        if abs(result["output"]["value"] - expected) > max(1e-9, abs(expected) * 1e-9):
            errors.append(f"{card['id']} 示例不一致：{result['output']['value']} vs {expected}")
        symbols = set(v["symbol"] for v in card["variables"]) | {"pi", "e", "tau"}
        unknown = [s for s in expression_symbols(card["expression"]) if s not in symbols]
        if unknown:
            errors.append(f"{card['id']} 表达式引用未声明符号：{unknown}")
    checks.append("32 张公式卡示例全部可由独立示例期望值复现")

    # 依赖 DAG
    graph: Dict[str, List[str]] = {c["id"]: [] for c in cards}
    for card in cards:
        for dep in (card.get("depends_on") or {}).values():
            graph[card["id"]].append(dep["formula_id"])
    visiting, visited = set(), set()

    def dfs(node: str) -> bool:
        if node in visiting:
            return False
        if node in visited:
            return True
        visiting.add(node)
        for nxt in graph.get(node, []):
            if not dfs(nxt):
                return False
        visiting.remove(node)
        visited.add(node)
        return True

    for node in graph:
        if not dfs(node):
            errors.append(f"依赖图存在环：{node}")
    checks.append("依赖图无环")

    # 类别
    expected_categories = {"曝光", "滤镜", "闪光", "拍摄", "景深", "微距", "画幅", "衍射"}
    actual_categories = {c.get("category") for c in cards}
    if actual_categories != expected_categories:
        errors.append(f"类别不匹配：{sorted(actual_categories)}")

    report = {
        "ok": not errors,
        "errors": errors,
        "checks": checks,
        "counts": {
            "formulas": len(cards),
            "pages": len(pages),
            "sources": len(sources.get("sources", [])),
        },
    }
    write_json(ROOT / "data" / "knowledge" / "validation_report.json", report)
    print("数据校验" + ("通过" if not errors else "失败"))
    for c in checks:
        print(f"- OK {c}")
    for e in errors:
        print(f"- ERROR {e}")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
