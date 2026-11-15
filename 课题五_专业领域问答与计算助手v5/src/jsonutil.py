# -*- coding: utf-8 -*-
"""把 Semantica/NumPy 返回的对象递归转换为 JSON 可序列化结构。"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def jsonable(value: Any, _depth: int = 0) -> Any:
    if _depth > 20:
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(v, _depth + 1) for v in value]
    # NumPy 标量/数组
    if hasattr(value, "tolist"):
        try:
            return jsonable(value.tolist(), _depth + 1)
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return jsonable(value.item(), _depth + 1)
        except Exception:
            pass
    return str(value)


def dumps(value: Any, indent: int = 2) -> str:
    return json.dumps(jsonable(value), ensure_ascii=False, indent=indent)


def write_json(path: Path, value: Any, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(value, indent=indent), encoding="utf-8")
