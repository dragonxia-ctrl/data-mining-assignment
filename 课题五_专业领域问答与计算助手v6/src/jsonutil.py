# -*- coding: utf-8 -*-
"""把 Semantica/NumPy 返回的对象递归转换为 JSON 可序列化结构。

Semantica 的部分对象（NumPy 标量、自定义 dataclass、set 等）不能直接
`json.dumps`；评测/日志写出前统一经过这里，避免序列化异常中断主流程。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def jsonable(value: Any, _depth: int = 0) -> Any:
    """递归转换：基础类型原样返回，容器递归处理，其他对象转字符串。"""
    if _depth > 20:
        # 防止循环引用导致无限递归；超过深度直接转字符串。
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        # NaN/Infinity 不是合法 JSON，转成字符串保留信息。
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(v, _depth + 1) for v in value]
    # NumPy 标量/数组：优先 tolist()，其次 item()。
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
    """安全的 JSON 序列化（中文不转义，保留缩进）。"""
    return json.dumps(jsonable(value), ensure_ascii=False, indent=indent)


def write_json(path: Path, value: Any, indent: int = 2) -> None:
    """把对象写成 UTF-8 JSON 文件，自动创建父目录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(value, indent=indent), encoding="utf-8")
