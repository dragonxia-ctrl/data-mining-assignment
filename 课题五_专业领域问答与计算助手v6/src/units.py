# -*- coding: utf-8 -*-
"""单位、量纲与符号规范单位。

为什么需要“规范单位”？
----------------------
同一符号在不同公式卡里可能使用不同单位，例如：
- 闪光距离 `d` 在闪光公式里用米（m）；
- 对焦距离 `s` 在景深公式里用毫米（mm）；
- 时间 `t` 在 EV 公式里用秒（s）。
求解器跨公式推导时，如果直接拿原值交换，就会把“3 米”当成“3 毫米”。

本模块的做法：先把所有用户输入换算到“符号规范单位”（长度 mm、时间 s、
角度 deg 等），求解器内部统一用规范单位计算；进入某张公式卡前，再换算成
该卡声明的单位。这样单位不会“串味”。
"""
from __future__ import annotations

import math
from typing import Dict, Optional


class UnitError(ValueError):
    """单位不兼容或无法识别时抛出的异常。"""


# ----------------------------------------------------------------------
# 各量纲到规范单位的换算系数
# ----------------------------------------------------------------------
# 长度规范单位：毫米（mm）
LENGTH_TO_MM = {
    "nm": 1e-6, "纳米": 1e-6,
    "um": 0.001, "µm": 0.001, "μm": 0.001, "微米": 0.001,
    "mm": 1.0, "毫米": 1.0,
    "cm": 10.0, "厘米": 10.0,
    "dm": 100.0, "分米": 100.0,
    "m": 1000.0, "米": 1000.0,
    "km": 1e6, "千米": 1e6, "公里": 1e6,
    "in": 25.4, "inch": 25.4, "inches": 25.4, "英寸": 25.4,
    "ft": 304.8, "foot": 304.8, "feet": 304.8, "英尺": 304.8,
}

# 时间规范单位：秒（s）
TIME_TO_S = {
    "ns": 1e-9, "纳秒": 1e-9,
    "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "微秒": 1e-6,
    "ms": 0.001, "毫秒": 0.001,
    "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0, "秒": 1.0,
    "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0, "分钟": 60.0,
    "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0, "小时": 3600.0,
}

# 角度规范单位：度（deg）；弧度按 180/π 换算。
ANGLE_TO_DEG = {
    "deg": 1.0, "degree": 1.0, "degrees": 1.0, "°": 1.0, "度": 1.0,
    "rad": 180.0 / math.pi, "弧度": 180.0 / math.pi,
}

# 亮度规范单位：cd/m²（尼特）。
LUMINANCE_TO_CD_M2 = {
    "cd/m2": 1.0, "cd/m²": 1.0, "cd/m^2": 1.0, "nit": 1.0, "nits": 1.0, "尼特": 1.0,
    "cd/cm2": 10000.0, "cd/cm²": 10000.0,
}

# 照度规范单位：勒克斯（lux）。
ILLUMINANCE_TO_LUX = {
    "lux": 1.0, "lx": 1.0, "勒克斯": 1.0,
    "klux": 1000.0, "klx": 1000.0,
}

# 非物理量纲的别名归一：EV/档、ISO、f-number、无量纲、百分比。
_UNIT_ALIASES = {
    "f-number": "f-number", "fnumber": "f-number", "f/": "f-number", "光圈": "f-number", "f值": "f-number", "f数": "f-number",
    "ev": "EV", "档": "EV", "stop": "EV", "stops": "EV", "曝光值": "EV",
    "iso": "ISO", "感光度": "ISO",
    "dimensionless": "dimensionless", "无量纲": "dimensionless", "无": "dimensionless",
    "x": "dimensionless", "倍": "dimensionless", "倍率": "dimensionless",
    "ratio": "dimensionless", "比例": "dimensionless", "1": "dimensionless",
    "%": "%", "percent": "%", "百分比": "%",
    "od": "dimensionless", "光学密度": "dimensionless",
    "rad": "rad", "弧度": "rad",
    "deg": "deg", "degree": "deg", "degrees": "deg", "°": "deg", "度": "deg",
    "lux": "lux", "lx": "lux", "勒克斯": "lux", "klux": "klux", "klx": "klux",
    "cd/m2": "cd/m2", "cd/m²": "cd/m2", "cd/m^2": "cd/m2", "nit": "cd/m2", "nits": "cd/m2", "尼特": "cd/m2",
    "cd/cm2": "cd/cm2", "cd/cm²": "cd/cm2",
}


def normalize_unit(unit: Optional[str]) -> str:
    """把各种单位写法归一化成内部标准写法；空单位返回空串。

    例：`μm`/`µm`/`um` 都保持 `um`；`秒`/`sec` 都变成 `s`；
    `档`/`stop` 都变成 `EV`。
    """
    if unit is None:
        return ""
    u = str(unit).strip()
    if not u:
        return ""
    low = u.lower()
    # 先查别名表（处理 EV/ISO/f-number/百分比等特殊量纲）。
    if low in _UNIT_ALIASES:
        return _UNIT_ALIASES[low]
    # 再查各量纲换算表；同时保留中文原写法，避免 lower() 改变中文。
    if low in LENGTH_TO_MM:
        return low
    if u in LENGTH_TO_MM:
        return u
    if low in TIME_TO_S:
        return low
    if u in TIME_TO_S:
        return u
    if low in ANGLE_TO_DEG:
        return low
    if u in ANGLE_TO_DEG:
        return u
    if low in LUMINANCE_TO_CD_M2:
        return low
    if low in ILLUMINANCE_TO_LUX:
        return low
    # 未知单位原样返回（小写），由调用方决定是否报错。
    return low


def unit_dimension(unit: Optional[str]) -> str:
    """返回单位所属量纲：length/time/angle/luminance/illuminance/EV/ISO/f-number/dimensionless。

    未知单位返回 `unknown`，空单位返回 `empty`。量纲相同才允许互相换算。
    """
    u = normalize_unit(unit)
    if not u:
        return "empty"
    if u in LENGTH_TO_MM:
        return "length"
    if u in TIME_TO_S:
        return "time"
    if u in ANGLE_TO_DEG:
        return "angle"
    if u in LUMINANCE_TO_CD_M2:
        return "luminance"
    if u in ILLUMINANCE_TO_LUX:
        return "illuminance"
    if u == "f-number":
        return "f-number"
    if u == "EV":
        return "EV"
    if u == "ISO":
        return "ISO"
    if u == "dimensionless" or u == "%":
        return "dimensionless"
    return "unknown"


# 每个量纲的规范单位：没有在符号表里单独指定的符号，按这个换算。
CANONICAL_BY_DIMENSION = {
    "length": "mm",
    "time": "s",
    "angle": "deg",
    "luminance": "cd/m2",
    "illuminance": "lux",
    "f-number": "f-number",
    "EV": "EV",
    "ISO": "ISO",
    "dimensionless": "dimensionless",
}

# 求解器跨公式共享的符号规范单位。
# 未列出的符号按所属公式卡的单位推断（见 canonical_unit_for_symbol）。
SYMBOL_CANONICAL_UNITS: Dict[str, str] = {
    # 长度：镜头/景深相关统一用 mm
    "f": "mm", "f_eq": "mm", "s": "mm", "H": "mm", "Dn": "mm", "Df": "mm",
    "DOF": "mm", "DOF_macro": "mm", "c": "mm", "W": "mm", "d_sensor": "mm",
    # 闪光距离/闪光指数习惯用 m
    "d": "m", "GN": "m", "GN1": "m", "GN2": "m",
    # 时间统一用 s
    "t": "s", "t1": "s", "t2": "s", "t_base": "s", "t_new": "s",
    "t_min": "s", "t_max": "s",
    # 曝光/ISO：EV 与 ISO 各自独立量纲
    "EV": "EV", "EV100": "EV", "EV_ISO": "EV", "EV1": "EV", "EV2": "EV",
    "EC": "EV", "stops": "EV", "stops1": "EV", "stops2": "EV",
    "stops_total": "EV", "delta_EV": "EV",
    "ISO": "ISO", "ISO1": "ISO", "ISO2": "ISO",
    # 光学
    "N": "f-number", "N_eff": "f-number", "N_eq": "f-number", "N_limit": "f-number",
    "FOV": "deg", "lambda_um": "um", "d_Airy": "um",
    # 光度
    "L": "cd/m2", "K": "cd/m2", "E1": "lux", "E2": "lux",
    # 无量纲
    "m": "dimensionless", "crop": "dimensionless", "factor": "dimensionless",
    "factor1": "dimensionless", "factor2": "dimensionless", "OD": "dimensionless",
    "P1": "dimensionless", "P2": "dimensionless",
}


def convert_unit(value: float, from_unit: Optional[str], to_unit: Optional[str]) -> float:
    """把数值从 `from_unit` 换算为 `to_unit`。

    规则：
    - 空源单位视为“已经是目标单位”（兼容用户不写单位的情况）；
    - 同一量纲按换算表比例缩放；
    - `%` 与 `dimensionless` 单独处理（50% = 0.5）；
    - EV/ISO/f-number/无量纲之间按 1:1 处理；
    - 跨量纲（例如 s -> f-number）直接抛 `UnitError`。
    """
    value = float(value)
    src = normalize_unit(from_unit)
    dst = normalize_unit(to_unit)
    if not dst:
        raise UnitError("目标单位为空")
    if not src or src == dst:
        return value

    # 百分比 <-> 小数
    if src == "%" and dst == "dimensionless":
        return value / 100.0
    if src == "dimensionless" and dst == "%":
        return value * 100.0

    # 同量纲按比例换算
    if src in LENGTH_TO_MM and dst in LENGTH_TO_MM:
        return value * LENGTH_TO_MM[src] / LENGTH_TO_MM[dst]
    if src in TIME_TO_S and dst in TIME_TO_S:
        return value * TIME_TO_S[src] / TIME_TO_S[dst]
    if src in ANGLE_TO_DEG and dst in ANGLE_TO_DEG:
        return value * ANGLE_TO_DEG[src] / ANGLE_TO_DEG[dst]
    if src in LUMINANCE_TO_CD_M2 and dst in LUMINANCE_TO_CD_M2:
        return value * LUMINANCE_TO_CD_M2[src] / LUMINANCE_TO_CD_M2[dst]
    if src in ILLUMINANCE_TO_LUX and dst in ILLUMINANCE_TO_LUX:
        return value * ILLUMINANCE_TO_LUX[src] / ILLUMINANCE_TO_LUX[dst]

    # EV / ISO / f-number / 无量纲：量纲相同即视为同一数值。
    if unit_dimension(src) == unit_dimension(dst):
        if unit_dimension(src) in {"EV", "ISO", "f-number", "dimensionless"}:
            return value

    raise UnitError(f"单位不兼容：无法把 {from_unit!r} 换算为 {to_unit!r}")


def canonical_unit_for_symbol(symbol: str, fallback: str = "") -> str:
    """返回某符号的规范单位。

    优先查 `SYMBOL_CANONICAL_UNITS`；否则按公式卡单位推断量纲；
    仍推断不出时返回归一化后的原单位，最后兜底为 `dimensionless`。
    """
    if symbol in SYMBOL_CANONICAL_UNITS:
        return SYMBOL_CANONICAL_UNITS[symbol]
    dim = unit_dimension(fallback)
    if dim in CANONICAL_BY_DIMENSION:
        return CANONICAL_BY_DIMENSION[dim]
    return normalize_unit(fallback) or "dimensionless"


def format_number(value: float, significant: int = 6) -> str:
    """把浮点数格式化为适合展示的字符串。

    - 0 直接输出 `0`；
    - 极大/极小值用科学计数法；
    - 其余用 6 位有效数字，去掉无意义的尾零。
    """
    value = float(value)
    if not math.isfinite(value):
        return str(value)
    if value == 0:
        return "0"
    if abs(value) >= 1e9 or abs(value) < 1e-5:
        return f"{value:.{significant - 1}e}"
    text = f"{value:.{significant}g}"
    if "e" in text:
        return text
    return text
