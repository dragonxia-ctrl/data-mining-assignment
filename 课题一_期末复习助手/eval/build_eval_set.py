# -*- coding: utf-8 -*-
"""把 20 道人工种子题确定性扩展为 60 道评测题。

扩展只添加不改变语义的提问前缀；拒答/无效输入题使用 ASCII 前缀，
避免前缀本身引入领域词而影响“必须拒答”的判定。无随机数。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_SEED = EVAL_DIR / "seed_questions.jsonl"
DEFAULT_OUTPUT = EVAL_DIR / "questions.jsonl"

NORMAL_PREFIXES = ["", "请根据课程资料回答：", "复习时我想确认："]
REFUSAL_PREFIXES = ["", "Variant 2: ", "Variant 3: "]


def load_seeds(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def expand(seeds: list[dict]) -> list[dict]:
    out: list[dict] = []
    for seed in seeds:
        prefixes = REFUSAL_PREFIXES if seed.get("expect_refusal") else NORMAL_PREFIXES
        for index, prefix in enumerate(prefixes, 1):
            row = dict(seed)
            row["seed_id"] = seed["id"]
            row["id"] = f"{seed['id']}-V{index}"
            row["variant"] = index
            row["question"] = prefix + seed["question"]
            out.append(row)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="确定性扩展评测集到 60 题")
    parser.add_argument("--seed-file", default=str(DEFAULT_SEED))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    seeds = load_seeds(Path(args.seed_file))
    rows = expand(seeds)
    if len(rows) != 60:
        raise SystemExit(f"扩展后应为 60 题，实际 {len(rows)} 题")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("题目 id 存在重复")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    categories = Counter(row["category"] for row in rows)
    print(f"种子题 {len(seeds)} 道，扩展为 {len(rows)} 道")
    print("类别分布：" + "，".join(f"{k}={v}" for k, v in sorted(categories.items())))
    print(f"输出：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
