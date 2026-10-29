# -*- coding: utf-8 -*-
"""把 20 条种子问题确定性扩展为 60 条评测问题。

扩展规则固定：每种子的 3 个 variants 按 JSON 中的顺序依次展开，编号 E001...
每一步只做深拷贝与字段合并，不使用随机数，因此重复运行得到完全相同的文件。
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_SEEDS = EVAL_DIR / "seed_questions.jsonl"
DEFAULT_OUTPUT = EVAL_DIR / "questions.jsonl"
EXPECTED_VARIANTS_PER_SEED = 3
EXPECTED_TOTAL = 60
REQUIRED_CATEGORIES = {
    "allergy_safety", "budget", "spice", "avoid", "multi_constraint",
    "blacklist", "diversity", "no_result", "bad_input", "unknown_allergen",
}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no} JSON 解析失败：{exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no} 必须是 JSON 对象")
        rows.append(row)
    return rows


def _merge_dict(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **copy.deepcopy(value)}
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def expand_seeds(seeds: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seeds = list(seeds)
    if not 15 <= len(seeds) <= 20:
        raise ValueError(f"种子问题应为 15-20 条，当前 {len(seeds)} 条")
    questions: List[Dict[str, Any]] = []
    for seed in seeds:
        seed_id = str(seed.get("seed_id") or "").strip()
        category = str(seed.get("category") or "").strip()
        if not seed_id or not category:
            raise ValueError("每个种子必须有 seed_id 和 category")
        base = seed.get("base")
        variants = seed.get("variants")
        if not isinstance(base, dict) or not isinstance(variants, list):
            raise ValueError(f"{seed_id} 缺少 base 或 variants")
        if len(variants) != EXPECTED_VARIANTS_PER_SEED:
            raise ValueError(
                f"{seed_id} 必须有 {EXPECTED_VARIANTS_PER_SEED} 个 variants，当前 {len(variants)}"
            )
        for variant_index, variant in enumerate(variants, 1):
            if not isinstance(variant, dict):
                raise ValueError(f"{seed_id} variant {variant_index} 必须是对象")
            merged = _merge_dict(base, variant)
            question = {
                "id": f"E{len(questions) + 1:03d}",
                "seed_id": seed_id,
                "category": category,
                "title": seed.get("title", ""),
                "variant": variant.get("label", f"v{variant_index}"),
                "query": str(merged.get("query") or ""),
                "count": int(merged.get("count", 3)),
                "overrides": merged.get("overrides") or {},
                "setup": merged.get("setup") or {},
                "min_results": int(merged.get("min_results", 2)),
                "expect_no_result": bool(merged.get("expect_no_result", False)),
                "expect_error": bool(merged.get("expect_error", False)),
            }
            if not isinstance(question["overrides"], dict):
                raise ValueError(f"{question['id']} overrides 必须是字典")
            if not isinstance(question["setup"], dict):
                raise ValueError(f"{question['id']} setup 必须是字典")
            questions.append(question)
    if len(questions) != EXPECTED_TOTAL:
        raise ValueError(f"扩展后应为 {EXPECTED_TOTAL} 题，当前 {len(questions)} 题")
    categories = {q["category"] for q in questions}
    missing = REQUIRED_CATEGORIES - categories
    if missing:
        raise ValueError(f"缺少评测类别：{sorted(missing)}")
    return questions


def write_questions(questions: List[Dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(q, ensure_ascii=False) for q in questions) + "\n"
    output.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="确定性扩展评测问题")
    parser.add_argument("--seeds", default=str(DEFAULT_SEEDS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    seeds = read_jsonl(Path(args.seeds))
    questions = expand_seeds(seeds)
    output = Path(args.output)
    write_questions(questions, output)
    counts = Counter(q["category"] for q in questions)
    print(f"种子问题：{len(seeds)} 条；扩展后：{len(questions)} 条")
    print(f"类别分布：{dict(sorted(counts.items()))}")
    print(f"输出：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
