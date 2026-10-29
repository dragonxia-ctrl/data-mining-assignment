# -*- coding: utf-8 -*-
"""把 20 条种子问题确定性扩展为 60 条评测问题（每 seed 3 种问法）。

全程无随机数：同样输入永远生成同样的 eval_set.jsonl。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

EVAL_DIR = Path(__file__).resolve().parent
SEEDS_PATH = EVAL_DIR / "seed_questions.jsonl"
OUT_PATH = EVAL_DIR / "eval_set.jsonl"

# (variant_id, 问法模板)
VARIANTS = [
    ("v1", "{q}"),
    ("v2", "请帮我查一下：{q}"),
    ("v3", "我想了解：{q}"),
]


def load_seeds(path: Path = SEEDS_PATH) -> List[Dict[str, Any]]:
    seeds: List[Dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"种子问题第 {line_no} 行不是合法 JSON：{exc}") from exc
        if not row.get("id") or not row.get("question"):
            raise ValueError(f"种子问题第 {line_no} 行缺少 id/question")
        row.setdefault("expected_notice_ids", [])
        row.setdefault("task", "detail")
        seeds.append(row)
    if not 15 <= len(seeds) <= 20:
        raise ValueError(f"种子问题应为 15-20 条，实际 {len(seeds)} 条")
    return seeds


def expand(seeds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for seed in seeds:
        for variant_id, template in VARIANTS:
            row = dict(seed)
            row["seed_id"] = seed["id"]
            row["id"] = f"{seed['id']}-{variant_id}"
            row["variant"] = variant_id
            row["question"] = template.format(q=seed["question"])
            row["expected_empty"] = not bool(row.get("expected_notice_ids"))
            rows.append(row)
    return rows


def build(seeds_path: Path = SEEDS_PATH, out_path: Path = OUT_PATH) -> List[Dict[str, Any]]:
    seeds = load_seeds(seeds_path)
    rows = expand(seeds)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"种子问题 {len(seeds)} 条，扩展为 {len(rows)} 条评测问题。")
    print(f"输出：{out_path}")
    return rows


if __name__ == "__main__":
    build()
