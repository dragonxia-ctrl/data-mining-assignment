# -*- coding: utf-8 -*-
"""数据一致性校验：公式卡、页码、引文、示例、依赖、来源元数据。

这是“构建/评测前”的独立检查脚本：
- 不依赖服务层，直接用 `src.calc` / `src.extract` 复算；
- 任何一项不通过都返回非 0，便于 CI 或人工发现资料与公式卡不同步。

运行：`python tools/validate_data.py`
"""
from __future__ import annotations

import json
import sys
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Dict, List

# 保证从项目根目录直接运行时能找到 src/。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calc import evaluate_card, expression_symbols  # noqa: E402
from src.config import MANUAL_PATH, SOURCES_PATH  # noqa: E402
from src.extract import load_formulas, split_manual_pages, validate_against_manual  # noqa: E402


def main() -> int:
    errors: List[str] = []
    checks: List[str] = []

    # 1) 读取三份原始资料
    cards = load_formulas()
    by_id = {c["id"]: c for c in cards}
    manual = MANUAL_PATH.read_text(encoding="utf-8")
    pages = split_manual_pages(manual)
    sources = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))

    # 2) 规模与页标记
    checks.append(f"公式卡 {len(cards)} 张")
    if len(cards) != 32:
        errors.append(f"公式卡数量应为 32，实际 {len(cards)}")
    if len(pages) != 30:
        errors.append(f"汇编页数应为 30，实际 {len(pages)}")
    if sorted(pages) != list(range(1, 31)):
        errors.append("页标记不连续")
    if "合成示例" in manual:
        errors.append("汇编仍含“合成示例”字样")

    # 3) 引文逐页命中
    try:
        validate_against_manual(cards, MANUAL_PATH)
        checks.append("32 张公式卡的中文引文均逐字命中对应页")
    except Exception as exc:
        errors.append(str(exc))

    # 4) 来源元数据
    for card in cards:
        src = card["source"]
        if not src.get("url", "").startswith("https://"):
            errors.append(f"{card['id']} 缺少 HTTPS 来源 URL")
        if not src.get("revision"):
            errors.append(f"{card['id']} 缺少修订号")
        if int(src["page"]) not in pages:
            errors.append(f"{card['id']} 页码 {src['page']} 不存在")
    checks.append(f"来源元数据 {len(sources.get('sources', []))} 条")

    # 5) 示例与表达式：每张卡的示例都必须能由安全求值器复现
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

    # 6) 依赖 DAG：使用标准库 graphlib 做拓扑排序检测环
    #    graph[node] = 该公式依赖的公式集合（即前驱）。
    graph: Dict[str, set] = {c["id"]: set() for c in cards}
    for card in cards:
        for dep in (card.get("depends_on") or {}).values():
            graph[card["id"]].add(dep["formula_id"])
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as exc:
        # exc.args[1] 是组成环的节点列表，便于定位问题公式。
        cycle = exc.args[1] if len(exc.args) > 1 else "unknown"
        errors.append(f"依赖图存在环：{cycle}")
    checks.append("依赖图无环")

    # 7) 类别集合
    expected_categories = {"曝光", "滤镜", "闪光", "拍摄", "景深", "微距", "画幅", "衍射"}
    actual_categories = {c.get("category") for c in cards}
    if actual_categories != expected_categories:
        errors.append(f"类别不匹配：{sorted(actual_categories)}")

    # 输出结果：失败返回 1，成功返回 0。
    print("数据校验" + ("通过" if not errors else "失败"))
    for c in checks:
        print(f"- OK {c}")
    for e in errors:
        print(f"- ERROR {e}")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
