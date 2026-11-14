# -*- coding: utf-8 -*-
"""单位、量纲与符号规范单位。

计算器内部统一把用户输入换算到“符号规范单位”（长度 mm、时间 s、角度 deg
等），再换算到每张公式卡声明的单位。这样同一符号在多个公式中单位不一致时
（例如闪光距离 d 用 m、景深 s 用 mm）也不会串味。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple


class UnitError(ValueError):
    """单位不兼容或无法识别。"""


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
TIME_TO_S = {
    "ns": 1e-9, "纳秒": 1e-9,
    "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "微秒": 1e-6,
    "ms": 0.001, "毫秒": 0.001,
    "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0, "秒": 1.0,
    "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0, "分钟": 60.0,
    "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0, "小时": 3600.0,
}
ANGLE_TO_DEG = {
    "deg": 1.0, "degree": 1.0, "degrees": 1.0, "°": 1.0, "度": 1.0,
    "rad": 180.0 / math.pi, "弧度": 180.0 / math.pi,
}
LUMINANCE_TO_CD_M2 = {
    "cd/m2": 1.0, "cd/m²": 1.0, "cd/m^2": 1.0, "nit": 1.0, "nits": 1.0, "尼特": 1.0,
    "cd/cm2": 10000.0, "cd/cm²": 10000.0,
}
ILLUMINANCE_TO_LUX = {
    "lux": 1.0, "lx": 1.0, "勒克斯": 1.0,
    "klux": 1000.0, "klx": 1000.0,
}

FNUMBER_UNITS = {"f-number", "fnumber", "f-number", "f/", "光圈", "f值", "f数"}
EV_UNITS = {"ev", "档", "stop", "stops", "曝光值"}
ISO_UNITS = {"iso", "感光度"}
DIMENSIONLESS_UNITS = {
    "dimensionless", "无量纲", "无", "x", "倍", "倍率", "ratio", "比例",
    "1", "%", "percent", "百分比", "od", "光学密度",
}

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
    """把单位写法归一化；空单位返回空串。"""
    if unit is None:
        return ""
    u = str(unit).strip()
    if not u:
        return ""
    low = u.lower()
    if low in _UNIT_ALIASES:
        return _UNIT_ALIASES[low]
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
    return low


def unit_dimension(unit: Optional[str]) -> str:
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

# 求解器跨公式共享的符号规范单位。未列出的符号按所属公式卡单位推断。
SYMBOL_CANONICAL_UNITS: Dict[str, str] = {
    # 长度
    "f": "mm", "f_eq": "mm", "s": "mm", "H": "mm", "Dn": "mm", "Df": "mm",
    "DOF": "mm", "DOF_macro": "mm", "c": "mm", "W": "mm", "d_sensor": "mm",
    "d": "m", "GN": "m", "GN1": "m", "GN2": "m",
    # 时间
    "t": "s", "t1": "s", "t2": "s", "t_base": "s", "t_new": "s",
    "t_min": "s", "t_max": "s",
    # 曝光/ISO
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

# 便于回答展示的符号中文名补充（公式卡里也有 name）
SYMBOL_LABELS: Dict[str, str] = {
    "t": "快门时间", "t1": "原快门时间", "t2": "等效快门时间",
    "t_base": "基准快门时间", "t_new": "新快门时间", "t_min": "安全快门下限",
    "t_max": "最长星空曝光时间", "EV": "曝光值", "EV100": "ISO100 曝光值",
    "EV_ISO": "工作 ISO 曝光值", "EC": "曝光补偿", "ISO": "感光度",
    "N": "光圈值", "N_eff": "有效光圈", "N_eq": "等效光圈", "N_limit": "衍射极限光圈",
    "f": "焦距", "f_eq": "等效焦距", "s": "对焦距离", "H": "超焦距",
    "Dn": "景深近界", "Df": "景深远界", "DOF": "景深总深", "DOF_macro": "微距景深",
    "c": "容许弥散圆直径", "W": "传感器宽度", "d_sensor": "传感器对角线",
    "d": "闪光距离", "GN": "闪光指数", "GN1": "原闪光指数", "GN2": "换算后闪光指数",
    "L": "场景亮度", "K": "测光标定常数", "E1": "原照度", "E2": "新照度",
    "m": "放大倍率", "crop": "裁切系数", "factor": "ND 衰减倍率",
    "factor1": "第一片 ND 倍率", "factor2": "第二片 ND 倍率",
    "OD": "光学密度", "P1": "原闪光功率", "P2": "新闪光功率",
    "FOV": "视场角", "lambda_um": "波长", "d_Airy": "艾里斑直径",
    "stops": "ND 档位", "stops1": "第一段档位", "stops2": "第二段档位",
    "stops_total": "总档位", "delta_EV": "曝光值差",
}


def convert_unit(value: float, from_unit: Optional[str], to_unit: Optional[str]) -> float:
    """把数值从 from_unit 换算为 to_unit；空 from 按目标单位理解。"""
    value = float(value)
    src = normalize_unit(from_unit)
    dst = normalize_unit(to_unit)
    if not dst:
        raise UnitError("目标单位为空")
    if not src or src == dst:
        return value
    if src == "%" and dst == "dimensionless":
        return value / 100.0
    if src == "dimensionless" and dst == "%":
        return value * 100.0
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
    if unit_dimension(src) == unit_dimension(dst):
        # EV / ISO / f-number / dimensionless 之间按 1:1 处理。
        if unit_dimension(src) in {"EV", "ISO", "f-number", "dimensionless"}:
            return value
    raise UnitError(f"单位不兼容：无法把 {from_unit!r} 换算为 {to_unit!r}")


def canonical_unit_for_symbol(symbol: str, fallback: str = "") -> str:
    if symbol in SYMBOL_CANONICAL_UNITS:
        return SYMBOL_CANONICAL_UNITS[symbol]
    dim = unit_dimension(fallback)
    if dim in CANONICAL_BY_DIMENSION:
        return CANONICAL_BY_DIMENSION[dim]
    return normalize_unit(fallback) or "dimensionless"


def format_number(value: float, significant: int = 6) -> str:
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


def format_quantity(value: float, unit: str, significant: int = 6) -> str:
    return f"{format_number(value, significant)} {unit}".strip()


def as_float(value: Any, context: str = "值") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UnitError(f"{context}不是数字：{value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise UnitError(f"{context}不是有限数")
    return out
