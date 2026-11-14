# -*- coding: utf-8 -*-
"""把 20 条人工种子题确定性扩展为 60 条评测题。

不做随机采样：每条种子生成 3 个措辞变体，顺序、id 与预期结果均可复现。
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EVAL_DIR = Path(__file__).resolve().parent
SEED_PATH = EVAL_DIR / "seed_questions.jsonl"
OUT_PATH = EVAL_DIR / "questions.jsonl"

# 变体前缀不改变题目语义，只改变提问口吻。第三条附加“请注明页码”。
PREFIXES = {
    "numeric": ["", "请计算：", "麻烦算一下："],
    "unit_trap": ["", "请注意单位并计算：", "请先换算单位再计算："],
    "missing_param": ["", "请计算：", "按给定参数计算："],
    "invalid_input": ["", "请计算：", "请直接计算："],
    "formula_query": ["", "请回答：", "请说明："],
    "out_of_scope": ["", "请回答：", "请问："],
}
SUFFIXES = ["", "", "（请注明出处页码和适用条件）"]


def load_seeds() -> List[Dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(SEED_PATH.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"种子题第 {line_no} 行 JSON 错误：{exc}") from exc
        if not row.get("question") or not row.get("category"):
            raise ValueError(f"种子题第 {line_no} 行缺少 question/category")
        rows.append(row)
    if not 15 <= len(rows) <= 20:
        raise ValueError(f"种子题应为 15–20 条，实际 {len(rows)} 条")
    return rows


def build_questions(seeds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    questions: List[Dict[str, Any]] = []
    for seed in seeds:
        category = seed["category"]
        if category not in PREFIXES:
            raise ValueError(f"未知类别：{category}")
        for variant in range(3):
            question = PREFIXES[category][variant] + seed["question"] + SUFFIXES[variant]
            row = dict(seed)
            row.pop("note", None)
            row["seed_id"] = seed["id"]
            row["id"] = f"q{len(questions) + 1:03d}"
            row["variant"] = variant
            row["question"] = question
            row["synthetic"] = True
            questions.append(row)
    if len(questions) != 60:
        raise ValueError(f"扩展后应为 60 条，实际 {len(questions)} 条")
    categories = Counter(q["category"] for q in questions)
    required = {"numeric", "formula_query", "missing_param", "unit_trap", "out_of_scope", "invalid_input"}
    if set(categories) != required:
        raise ValueError(f"类别不完整：{dict(categories)}")
    return questions


def main() -> int:
    seeds = load_seeds()
    questions = build_questions(seeds)
    OUT_PATH.write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in questions) + "\n",
        encoding="utf-8",
    )
    counts = Counter(q["category"] for q in questions)
    print(f"种子题：{len(seeds)} 条 -> 评测题：{len(questions)} 条")
    print("类别分布：" + json.dumps(dict(counts), ensure_ascii=False))
    print(f"输出：{OUT_PATH}")
    print("声明：全部为课程自编合成资料上的示例评测，不是真实教材/用户日志。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
