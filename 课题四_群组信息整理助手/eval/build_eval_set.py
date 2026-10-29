# -*- coding: utf-8 -*-
"""把 18 个种子问题按同义问法扩展为 60 条评测问题。"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
SEED_PATH = EVAL_DIR / "seed_questions.jsonl"
OUT_PATH = EVAL_DIR / "questions.jsonl"


def load_seeds() -> list[dict]:
    seeds = []
    for line in SEED_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            seeds.append(json.loads(line))
    return seeds


def build() -> list[dict]:
    seeds = load_seeds()
    if not 15 <= len(seeds) <= 20:
        raise SystemExit(f"种子问题数量应为 15-20，实际 {len(seeds)}")
    questions: list[dict] = []
    for seed in seeds:
        for idx, query in enumerate(seed["variants"], start=1):
            questions.append({
                "id": f"Q{len(questions) + 1:03d}",
                "seed_id": seed["id"],
                "variant": idx,
                "query": query,
                "intent": seed["intent"],
                "params": seed.get("params", {}),
                "expected": seed["expected"],
            })
    if len(questions) != 60:
        raise SystemExit(f"扩展后应为 60 条，实际 {len(questions)}")
    OUT_PATH.write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in questions) + "\n",
        encoding="utf-8",
    )
    return questions


if __name__ == "__main__":
    qs = build()
    print(f"种子问题：{len(load_seeds())} 个")
    print(f"扩展问题：{len(qs)} 条 -> {OUT_PATH}")
    print("按意图：", dict(Counter(q["intent"] for q in qs)))
