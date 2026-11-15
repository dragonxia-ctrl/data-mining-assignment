# -*- coding: utf-8 -*-
"""跨模块共享的小工具函数。

这些函数原先在 src/ 与 eval/ 中重复定义；v5 统一收口到 tools 下，供
业务层、批处理与评测脚本共同使用。只放与领域无关的通用逻辑。
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Sequence


def dedupe(items: Iterable[Any]) -> List[Any]:
    """按首次出现顺序去重，并丢弃空值。"""
    out: List[Any] = []
    for item in items:
        if item and item not in out:
            out.append(item)
    return out


def var_meta(var: Dict[str, Any], reason: str = "") -> Dict[str, Any]:
    """把公式卡变量定义转换为追问/错误详情使用的摘要。"""
    return {
        "symbol": var["symbol"],
        "name": var.get("name", var["symbol"]),
        "unit": var.get("unit", ""),
        "min": var.get("min"),
        "max": var.get("max"),
        "role": var.get("role", ""),
        "reason": reason,
    }


def compact_text(text: str) -> str:
    """去掉所有空白字符，供中文短查询匹配使用。"""
    return re.sub(r"\s+", "", text or "")


def percentile(values: Sequence[float], p: float) -> float:
    """线性插值百分位（p=50/95/99），返回 3 位小数。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p / 100.0
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return round(ordered[lo], 3)
    return round(ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo), 3)
