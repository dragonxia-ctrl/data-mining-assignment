# -*- coding: utf-8 -*-
"""跨模块共享的小工具函数。

这些函数原先在 src/ 与 eval/ 中重复定义；v5 起统一收口到 tools 下，供
业务层、批处理与评测脚本共同使用。只放与领域无关的通用逻辑。

实现优先使用标准库/成熟库：
- 去重使用 `dict.fromkeys`（保持首次出现顺序）；
- 百分位使用 `numpy.percentile`（线性插值），不再手写插值循环。
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np


def dedupe(items: Iterable[Any]) -> List[Any]:
    """按首次出现顺序去重，并丢弃空值（None、空串、0、False）。

    `dict.fromkeys` 在 Python 3.7+ 保持插入顺序，比手写“检查是否在列表里”
    更简洁，也避免 O(n²)。
    """
    return [item for item in dict.fromkeys(items) if item]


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
    """线性插值百分位（p=50/95/99），返回 3 位小数。

    使用 `numpy.percentile(..., method="linear")`，与原先手写插值结果一致；
    空列表返回 0.0。显式转 `float` 是为了让结果可被标准 `json` 序列化。
    """
    if not values:
        return 0.0
    return round(float(np.percentile(values, p, method="linear")), 3)
