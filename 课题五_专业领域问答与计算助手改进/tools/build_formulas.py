# -*- coding: utf-8 -*-
"""生成 data/raw/formulas.json。

公式卡是项目的结构化知识源；本脚本用独立的 Python 数学函数计算示例期望值，
避免“用系统自身生成期望值”的循环验证。生成后仍由 tools/validate_data.py 和
eval/expected.py 做双重校验。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "formulas.json"
MANUAL = "摄影光学与曝光计算资料汇编"
LIC = "CC BY-SA 4.0"


def v(symbol, name, unit, lo, hi, role, aliases=None, description="", default=None):
    item = {
        "symbol": symbol, "name": name, "aliases": aliases or [],
        "unit": unit, "min": lo, "max": hi, "role": role,
        "description": description,
    }
    if default is not None:
        item["default"] = default
    return item


def cond(cid, text):
    return {"id": cid, "text": text}


def src(page, section, chapter, quote, url, revision, upstream_quote="", upstream_zh=""):
    return {
        "document": MANUAL, "page": page, "section": section, "chapter": chapter,
        "quote": quote, "url": url, "revision": revision, "license": LIC,
        "upstream_quote": upstream_quote, "upstream_zh": upstream_zh,
        "accessed": "2026-10-29",
    }


def ex(text, inputs, output, unit):
    return {"text": text, "inputs": inputs, "output": {"value": output, "unit": unit}}


# ---------------------------------------------------------------------------
# 独立参考实现（用于示例期望值；不导入 src.calc）
# ---------------------------------------------------------------------------
def r_ev100(N, t): return math.log2(N ** 2 / t)
def r_ev_iso(EV100, ISO): return EV100 + math.log2(ISO / 100)
def r_ev_lum(EV100, K=12.5): return 2 ** EV100 * K / 100
def r_equiv(t1, N1, ISO1, N2, ISO2): return t1 * (N2 / N1) ** 2 * (ISO1 / ISO2)
def r_sunny(ISO): return 1 / ISO
def r_ec(t_base, EC): return t_base * 2 ** EC
def r_nd_stops(factor): return math.log2(factor)
def r_nd_od(OD): return OD / math.log10(2)
def r_nd_time(t_base, factor): return t_base * factor
def r_nd_stack(s1, s2): return s1 + s2
def r_nd_stack_f(f1, f2): return math.log2(f1 * f2)
def r_guide(GN, d): return GN / d
def r_gn_iso(GN1, ISO1, ISO2): return GN1 * math.sqrt(ISO2 / ISO1)
def r_gn_power(GN1, P1, P2): return GN1 * math.sqrt(P2 / P1)
def r_inv_sq(E1, d1, d2): return E1 * (d1 / d2) ** 2
def r_shake(f, crop): return 1 / (f * crop)
def r_astro(f, crop): return 500 / (f * crop)
def r_hyp(f, N, c): return f ** 2 / (N * c) + f
def r_dn(s, H, f): return s * (H - f) / (H + s - 2 * f)
def r_df(s, H, f): return s * (H - f) / (H - s)
def r_dof(s, H, f): return r_df(s, H, f) - r_dn(s, H, f)
def r_coc(diag): return diag / 1500
def r_mag(f, s): return f / (s - f)
def r_macro_dof(N, c, m): return 2 * N * c * (1 + m) / m ** 2
def r_macro_n(N, m): return N * (1 + m)
def r_bellows(m): return (1 + m) ** 2
def r_fov(W, f): return 2 * math.atan(W / (2 * f)) * 180 / math.pi
def r_crop_f(f, crop): return f * crop
def r_crop_n(N, crop): return N * crop
def r_airy(lam, N): return 2.44 * lam * N
def r_diff_limit(c, lam): return c / (2.44 * lam * 0.001)
def r_ev_diff(EV1, EV2): return EV2 - EV1


H_EX = r_hyp(50, 8, 0.03)

cards = []

cards.append({
    "id": "ev100", "name": "EV100 曝光值", "category": "曝光",
    "aliases": ["EV100", "EV 100", "曝光值", "EV值", "曝光指数", "EV"],
    "keywords": ["曝光", "光圈", "快门", "EV", "曝光值"],
    "display": "EV100 = log2(N² / t)", "expression": "log2(N**2 / t)",
    "output_symbol": "EV100",
    "variables": [
        v("N", "光圈值", "f-number", 0.7, 64, "input", ["光圈", "光圈值", "F数", "f-number", "f/"], "镜头光圈值 N=f/D，无量纲。"),
        v("t", "快门时间", "s", 1e-6, 3600, "input", ["快门", "快门时间", "曝光时间"], "曝光时间，单位为秒；1/125 s 应写成 0.008 s。"),
        v("EV100", "ISO100 曝光值", "EV", -20, 40, "output", ["EV"], "ISO100 下的曝光值，以 2 为底的对数标度。"),
    ],
    "conditions": [
        cond("ev100_iso100", "EV100 定义为 ISO100 下的曝光值；其他 ISO 需用 EV_ISO 公式修正。"),
        cond("ev100_t_positive", "快门时间 t 必须大于 0 秒。"),
        cond("ev100_n_positive", "光圈值 N 必须大于 0。"),
    ],
    "source": src(3, "2.1 曝光值 EV 的定义", "第2章 曝光基础", "EV = log₂(N² / t)",
                  "https://en.wikipedia.org/wiki/Exposure_value", "1352562239",
                  "Exposure value is a base-2 logarithmic scale",
                  "曝光值是以 2 为底的对数标度。"),
    "example": ex("N=8、t=1/125 s 时，EV100=log2(64/0.008)≈12.97 EV。", {"N": 8, "t": 0.008},
                  r_ev100(8, 0.008), "EV"),
    "related": ["ev_iso", "equiv_exposure", "sunny16", "ev_difference"],
    "depends_on": {}, "tags": ["基础", "曝光"], "inverse_solvable": True,
})

cards.append({
    "id": "ev_iso", "name": "EV_ISO 与 ISO 扩展", "category": "曝光",
    "aliases": ["EV_ISO", "EVISO", "ISO曝光值", "ISO 曝光值", "工作 ISO 曝光值"],
    "keywords": ["ISO", "感光度", "EV_ISO", "曝光值", "扩展"],
    "display": "EV_ISO = EV100 + log2(ISO / 100)", "expression": "EV100 + log2(ISO / 100)",
    "output_symbol": "EV_ISO",
    "variables": [
        v("EV100", "ISO100 曝光值", "EV", -20, 40, "input", ["EV100", "EV 100", "参考曝光值"]),
        v("ISO", "感光度", "ISO", 25, 102400, "input", ["感光度", "ISO值"]),
        v("EV_ISO", "工作 ISO 曝光值", "EV", -20, 50, "output", ["EV_ISO", "EVISO"]),
    ],
    "conditions": [
        cond("ev_iso_positive", "ISO 必须大于 0。"),
        cond("ev_iso_arith", "假设 ISO 按算术值缩放，不涉及双增益/扩展 ISO 的厂商差异。"),
    ],
    "source": src(4, "2.2 EV_ISO 与感光度扩展", "第2章 曝光基础", "EV_ISO = EV100 + log₂(ISO / 100)",
                  "https://en.wikipedia.org/wiki/Exposure_value", "1352562239",
                  "For a different ISO speed S, increase the exposure values (decrease the exposures) by the number of exposure steps by which that speed is greater than ISO 100",
                  "对不同的 ISO 速度 S，按 S 比 ISO100 高出的档数增加曝光值。"),
    "example": ex("EV100=12、ISO=400 时，EV_ISO=14 EV。", {"EV100": 12, "ISO": 400},
                  r_ev_iso(12, 400), "EV"),
    "related": ["ev100", "equiv_exposure"],
    "depends_on": {}, "tags": ["ISO", "曝光"], "inverse_solvable": True,
})

cards.append({
    "id": "ev_luminance", "name": "EV 与场景亮度", "category": "曝光",
    "aliases": ["场景亮度", "亮度 L", "EV 亮度", "测光关系", "L"],
    "keywords": ["亮度", "L", "EV100", "测光", "cd/m2"],
    "display": "L = 2^EV100 × K / 100", "expression": "2**EV100 * K / 100",
    "output_symbol": "L",
    "variables": [
        v("EV100", "ISO100 曝光值", "EV", -20, 40, "input", ["EV100", "EV 100", "曝光值"]),
        v("K", "测光标定常数", "cd/m2", 1, 100, "constant", ["标定常数"], "常用 12.5，因厂商而异。", default=12.5),
        v("L", "场景亮度", "cd/m2", 1e-6, 1e12, "output", ["亮度", "luminance"]),
    ],
    "conditions": [
        cond("ev_lum_diffuse", "假设场景为漫反射、测光表按标准校准。"),
        cond("ev_lum_k", "K 默认 12.5 cd/m²；不同厂商的 K 可能略有不同。"),
    ],
    "source": src(5, "2.3 EV 与场景亮度", "第2章 曝光基础", "L = 2^EV100 × K / 100",
                  "https://en.wikipedia.org/wiki/Exposure_value", "1352562239",
                  "The SI unit for luminance is candela per square metre (cd/m2).",
                  "亮度的 SI 单位是坎德拉每平方米（cd/m²）。"),
    "example": ex("EV100=15、K=12.5 时，L=4096 cd/m²。", {"EV100": 15}, r_ev_lum(15), "cd/m2"),
    "related": ["ev100", "ev_iso"],
    "depends_on": {}, "tags": ["测光", "亮度"], "inverse_solvable": True,
})

cards.append({
    "id": "equiv_exposure", "name": "等效曝光时间", "category": "曝光",
    "aliases": ["等效曝光", "等效曝光时间", "曝光等效", "互易曝光"],
    "keywords": ["等效", "曝光", "光圈", "快门", "ISO"],
    "display": "t2 = t1 × (N2 / N1)² × (ISO1 / ISO2)",
    "expression": "t1 * (N2 / N1)**2 * (ISO1 / ISO2)",
    "output_symbol": "t2",
    "variables": [
        v("t1", "原快门时间", "s", 1e-6, 3600, "input", ["原快门", "原曝光时间"]),
        v("N1", "原光圈值", "f-number", 0.7, 64, "input", ["原光圈"]),
        v("ISO1", "原感光度", "ISO", 25, 102400, "input", ["原ISO"]),
        v("N2", "新光圈值", "f-number", 0.7, 64, "input", ["新光圈"]),
        v("ISO2", "新感光度", "ISO", 25, 102400, "input", ["新ISO"]),
        v("t2", "等效快门时间", "s", 1e-9, 1e9, "output", ["新快门", "等效快门"]),
    ],
    "conditions": [
        cond("equiv_positive", "t1、N1、N2、ISO1、ISO2 都必须大于 0。"),
        cond("equiv_exposure_only", "只保证曝光量相同，不保证景深、运动模糊、噪点或动态范围相同。"),
    ],
    "source": src(6, "2.4 等效曝光", "第2章 曝光基础", "t₂ = t₁ × (N₂ / N₁)² × (ISO₁ / ISO₂)",
                  "https://en.wikipedia.org/wiki/Shutter_speed", "1382495283",
                  "A shutter speed of 1⁄50 s with an f/4 aperture gives the same exposure value as a 1⁄100 s shutter speed with an f/2.8 aperture, and also the same exposure value as a 1⁄200 s shutter speed with an f/2 aperture, or 1⁄25 s at f/5.6.",
                  "f/4、1/50 s 与 f/2.8、1/100 s 的曝光值相同。"),
    "example": ex("N1=8、t1=1/125、ISO1=100，改为 N2=4、ISO2=200，t2=0.001 s。",
                  {"t1": 0.008, "N1": 8, "ISO1": 100, "N2": 4, "ISO2": 200},
                  r_equiv(0.008, 8, 100, 4, 200), "s"),
    "related": ["ev100", "ev_iso", "exposure_compensation"],
    "depends_on": {}, "tags": ["等效", "曝光"], "inverse_solvable": True,
})

cards.append({
    "id": "sunny16", "name": "阳光十六法则", "category": "曝光",
    "aliases": ["阳光十六", "Sunny16", "Sunny 16", "晴天十六", "阳光16"],
    "keywords": ["阳光", "晴天", "f/16", "ISO", "经验法则"],
    "display": "t = 1 / ISO", "expression": "1 / ISO", "output_symbol": "t",
    "variables": [
        v("ISO", "感光度", "ISO", 25, 102400, "input", ["感光度", "ISO值"]),
        v("t", "快门时间", "s", 1e-6, 1, "output", ["快门", "曝光时间"]),
    ],
    "conditions": [
        cond("sunny_direct", "晴天、顺光、太阳不在画面内、场景接近中灰，光圈固定 f/16。"),
        cond("sunny_empirical", "这是经验法则，不是精确测光；雪地、沙滩、逆光、阴影需要曝光补偿。"),
        cond("sunny_iso", "ISO 必须大于 0；实际相机档位需就近取档。"),
    ],
    "source": src(7, "2.5 阳光十六法则", "第2章 曝光基础", "t = 1 / ISO",
                  "https://en.wikipedia.org/wiki/Sunny_16_rule", "1382475636",
                  "The basic rule is, \"On a sunny day set aperture to f/16 and shutter speed to the [reciprocal of the] ISO film speed [or ISO setting] for a subject in direct sunlight.\"",
                  "晴天把光圈设为 f/16，快门设为 ISO 的倒数。"),
    "example": ex("ISO=200 时，t=1/200=0.005 s。", {"ISO": 200}, r_sunny(200), "s"),
    "related": ["ev100", "exposure_compensation"],
    "depends_on": {}, "tags": ["经验法则", "曝光"], "inverse_solvable": True,
})

cards.append({
    "id": "exposure_compensation", "name": "曝光补偿后的快门", "category": "曝光",
    "aliases": ["曝光补偿", "EC", "补偿后快门", "曝光补偿计算"],
    "keywords": ["曝光补偿", "EC", "快门", "档"],
    "display": "t_new = t_base × 2^EC", "expression": "t_base * 2**EC", "output_symbol": "t_new",
    "variables": [
        v("t_base", "基准快门时间", "s", 1e-6, 3600, "input", ["原快门", "基准快门"]),
        v("EC", "曝光补偿", "EV", -5, 5, "input", ["曝光补偿", "EV补偿", "档"]),
        v("t_new", "新快门时间", "s", 1e-9, 1e12, "output", ["新快门", "补偿后快门"]),
    ],
    "conditions": [
        cond("ec_positive", "EC 正数表示增加曝光（画面更亮），负数表示减少曝光。"),
        cond("ec_aperture_iso", "假设光圈与 ISO 不变。"),
        cond("ec_base_positive", "t_base 必须大于 0。"),
    ],
    "source": src(8, "2.6 曝光补偿", "第2章 曝光基础", "t_new = t_base × 2^EC",
                  "https://en.wikipedia.org/wiki/Exposure_compensation", "1353451349",
                  "Exposure compensation is a technique for adjusting the exposure indicated by a photographic exposure meter",
                  "曝光补偿是调整测光表所示曝光量的一种技术。"),
    "example": ex("t_base=1/125、EC=+1 时，t_new=0.016 s。", {"t_base": 0.008, "EC": 1},
                  r_ec(0.008, 1), "s"),
    "related": ["equiv_exposure", "nd_time"],
    "depends_on": {}, "tags": ["曝光补偿"], "inverse_solvable": True,
})

cards.append({
    "id": "nd_filter", "name": "ND 倍率换算档位", "category": "滤镜",
    "aliases": ["ND档位", "ND 档位", "ND几档", "减光镜档位", "ND滤镜", "ND"],
    "keywords": ["ND", "减光镜", "档位", "倍率", "滤镜"],
    "display": "stops = log2(factor)", "expression": "log2(factor)", "output_symbol": "stops",
    "variables": [
        v("factor", "ND 衰减倍率", "dimensionless", 1, 1e6, "input", ["倍率", "ND倍率", "减光倍率"]),
        v("stops", "ND 档位", "EV", 0, 30, "output", ["档位", "档数"]),
    ],
    "conditions": [
        cond("nd_factor_ge1", "factor 必须不小于 1；1 表示无减光。"),
        cond("nd_label", "ND8 在不同厂商处可能指 8 倍、0.9 光学密度或 3 档；本公式按倍率解释。"),
    ],
    "source": src(9, "3.1 ND 滤镜：倍率与档位", "第3章 ND 滤镜", "stops = log₂(factor)",
                  "https://en.wikipedia.org/wiki/Neutral-density_filter", "1375258421",
                  "The term \"neutral-density filter\" refers to any filter that blocks a range of wavelengths evenly, so mechanisms and constructions vary.",
                  "中性密度滤镜指均匀阻挡一段波长范围的滤镜。"),
    "example": ex("ND8 的 factor=8，stops=3 EV。", {"factor": 8}, r_nd_stops(8), "EV"),
    "related": ["nd_density", "nd_time", "nd_stacked"],
    "depends_on": {}, "tags": ["ND", "滤镜"], "inverse_solvable": True,
})

cards.append({
    "id": "nd_density", "name": "ND 光学密度换算档位", "category": "滤镜",
    "aliases": ["ND光学密度", "光学密度", "OD档位", "ND0.9", "密度换算档位"],
    "keywords": ["ND", "光学密度", "OD", "档位", "密度"],
    "display": "stops = OD / log10(2)", "expression": "OD / log10(2)", "output_symbol": "stops",
    "variables": [
        v("OD", "光学密度", "dimensionless", 0, 10, "input", ["光学密度", "密度", "OD"]),
        v("stops", "ND 档位", "EV", 0, 30, "output", ["档位", "档数"]),
    ],
    "conditions": [
        cond("nd_od_nonneg", "OD 必须不小于 0。"),
        cond("nd_od_relation", "factor=10^OD，stops=OD/log10(2)；不要与 ND8 的倍率写法混用。"),
    ],
    "source": src(10, "3.2 ND 滤镜：光学密度与档位", "第3章 ND 滤镜", "stops = OD / log₁₀(2)",
                  "https://en.wikipedia.org/wiki/Neutral-density_filter", "1375258421",
                  "For an ND filter with optical density d, the fraction of the optical power transmitted through the filter can be calculated as",
                  "对光学密度为 d 的 ND 滤镜，透过率可按 10^(-d) 计算。"),
    "example": ex("OD=0.9 时，stops≈2.99，约 3 档。", {"OD": 0.9}, r_nd_od(0.9), "EV"),
    "related": ["nd_filter", "nd_time"],
    "depends_on": {}, "tags": ["ND", "光学密度"], "inverse_solvable": True,
})

cards.append({
    "id": "nd_time", "name": "ND 后的快门时间", "category": "滤镜",
    "aliases": ["ND后快门", "ND 后快门", "减光后快门", "ND曝光时间", "ND时间"],
    "keywords": ["ND", "快门", "曝光时间", "减光"],
    "display": "t_new = t_base × factor", "expression": "t_base * factor", "output_symbol": "t_new",
    "variables": [
        v("t_base", "基准快门时间", "s", 1e-6, 3600, "input", ["原快门", "基准快门"]),
        v("factor", "ND 衰减倍率", "dimensionless", 1, 1e6, "input", ["倍率", "ND倍率"]),
        v("t_new", "新快门时间", "s", 1e-9, 1e12, "output", ["新快门", "ND后快门"]),
    ],
    "conditions": [
        cond("nd_time_factor", "factor 必须不小于 1；t_base 必须大于 0。"),
        cond("nd_time_neutral", "假设滤镜光谱中性、无额外偏色和反射损失。"),
    ],
    "source": src(11, "3.3 ND 后的快门与多片叠加", "第3章 ND 滤镜", "t_new = t_base × factor",
                  "https://en.wikipedia.org/wiki/Neutral-density_filter", "1375258421",
                  "The use of an ND filter allows the photographer to use a larger aperture that is at or below the diffraction limit",
                  "使用 ND 滤镜允许摄影师使用更大（更接近衍射极限）的光圈。"),
    "example": ex("t_base=1/125、ND8（factor=8）时，t_new=0.064 s。", {"t_base": 0.008, "factor": 8},
                  r_nd_time(0.008, 8), "s"),
    "related": ["nd_filter", "nd_stacked", "exposure_compensation"],
    "depends_on": {}, "tags": ["ND", "快门"], "inverse_solvable": True,
})

cards.append({
    "id": "nd_stacked", "name": "ND 档位叠加", "category": "滤镜",
    "aliases": ["ND叠加", "ND 叠加", "多片ND", "档位相加", "ND总和"],
    "keywords": ["ND", "叠加", "档位", "多片"],
    "display": "stops_total = stops1 + stops2", "expression": "stops1 + stops2", "output_symbol": "stops_total",
    "variables": [
        v("stops1", "第一段档位", "EV", 0, 30, "input", ["第一片档位", "档位1"]),
        v("stops2", "第二段档位", "EV", 0, 30, "input", ["第二片档位", "档位2"]),
        v("stops_total", "总档位", "EV", 0, 60, "output", ["总档位", "合计档位"]),
    ],
    "conditions": [
        cond("nd_stack_add", "多片 ND 叠加时档位相加；倍率相乘见 nd_stacked_factor。"),
        cond("nd_stack_neutral", "假设各片光谱中性、无显著反射损失；实际可能有轻微色偏和暗角。"),
    ],
    "source": src(11, "3.3 ND 后的快门与多片叠加", "第3章 ND 滤镜",
                  "stops_total = log₂(factor₁ × factor₂) = stops₁ + stops₂",
                  "https://en.wikipedia.org/wiki/Neutral-density_filter", "1375258421",
                  "A graduated ND filter is similar, except that the intensity varies across the surface of the filter.",
                  "渐变 ND 滤镜类似，只是强度在滤镜表面变化。"),
    "example": ex("3 档 + 2 档 = 5 档。", {"stops1": 3, "stops2": 2}, r_nd_stack(3, 2), "EV"),
    "related": ["nd_stacked_factor", "nd_filter"],
    "depends_on": {}, "tags": ["ND", "叠加"], "inverse_solvable": True,
})

cards.append({
    "id": "nd_stacked_factor", "name": "ND 倍率叠加", "category": "滤镜",
    "aliases": ["ND倍率叠加", "ND8加ND4", "多片ND倍率", "ND组合", "ND总和倍率"],
    "keywords": ["ND", "叠加", "倍率", "组合"],
    "display": "stops_total = log2(factor1 × factor2)", "expression": "log2(factor1 * factor2)",
    "output_symbol": "stops_total",
    "variables": [
        v("factor1", "第一片 ND 倍率", "dimensionless", 1, 1e6, "input", ["第一片倍率", "ND1"]),
        v("factor2", "第二片 ND 倍率", "dimensionless", 1, 1e6, "input", ["第二片倍率", "ND2"]),
        v("stops_total", "总档位", "EV", 0, 60, "output", ["总档位", "合计档位"]),
    ],
    "conditions": [
        cond("nd_stack_factor", "factor1、factor2 都必须不小于 1。"),
        cond("nd_stack_factor_neutral", "假设各片光谱中性；实际叠加可能有轻微色偏和暗角。"),
    ],
    "source": src(11, "3.3 ND 后的快门与多片叠加", "第3章 ND 滤镜", "factor_total = factor₁ × factor₂",
                  "https://en.wikipedia.org/wiki/Neutral-density_filter", "1375258421",
                  "A graduated ND filter is similar, except that the intensity varies across the surface of the filter.",
                  "渐变 ND 滤镜类似，只是强度在滤镜表面变化。"),
    "example": ex("ND8 + ND4：factor_total=32，stops_total=5 档。", {"factor1": 8, "factor2": 4},
                  r_nd_stack_f(8, 4), "EV"),
    "related": ["nd_stacked", "nd_filter"],
    "depends_on": {}, "tags": ["ND", "叠加"], "inverse_solvable": True,
})

cards.append({
    "id": "flash_guide", "name": "闪光指数与光圈", "category": "闪光",
    "aliases": ["闪光指数", "GN", "闪光灯指数", "GN光圈", "闪光距离光圈"],
    "keywords": ["闪光", "GN", "光圈", "距离"],
    "display": "N = GN / d", "expression": "GN / d", "output_symbol": "N",
    "variables": [
        v("GN", "闪光指数", "m", 0.1, 1000, "input", ["闪光指数", "GN值"]),
        v("d", "闪光距离", "m", 0.01, 1000, "input", ["闪光距离", "拍摄距离"]),
        v("N", "光圈值", "f-number", 0.7, 64, "output", ["光圈", "光圈值"]),
    ],
    "conditions": [
        cond("gn_iso100", "GN 默认 ISO100、米制、全功率、直闪、无柔光附件。"),
        cond("gn_env", "假设环境光可忽略、主体在光轴上；HSS 会显著降低有效 GN。"),
        cond("gn_positive", "GN 与 d 必须大于 0。"),
    ],
    "source": src(12, "4.1 闪光指数与光圈", "第4章 闪光与平方反比", "N = GN / d",
                  "https://en.wikipedia.org/wiki/Guide_number", "1329809850",
                  "For example, with a guide number GN = 48 m at 6 m, one needs an aperture of f/8: GN 48 m / 6 m = f/8.",
                  "例如 GN=48 m、距离 6 m 时，需要 f/8。"),
    "example": ex("GN=40 m、d=5 m 时，N=8。", {"GN": 40, "d": 5}, r_guide(40, 5), "f-number"),
    "related": ["gn_iso", "flash_power", "inverse_square"],
    "depends_on": {}, "tags": ["闪光", "GN"], "inverse_solvable": True,
})

cards.append({
    "id": "gn_iso", "name": "闪光指数的 ISO 换算", "category": "闪光",
    "aliases": ["GN_ISO", "GN ISO", "闪光指数ISO换算", "GN换算ISO"],
    "keywords": ["闪光", "GN", "ISO", "换算"],
    "display": "GN2 = GN1 × sqrt(ISO2 / ISO1)", "expression": "GN1 * sqrt(ISO2 / ISO1)",
    "output_symbol": "GN2",
    "variables": [
        v("GN1", "原闪光指数", "m", 0.1, 1000, "input", ["原GN", "GN1"]),
        v("ISO1", "原感光度", "ISO", 25, 102400, "input", ["原ISO"]),
        v("ISO2", "新感光度", "ISO", 25, 102400, "input", ["新ISO"]),
        v("GN2", "换算后闪光指数", "m", 0.1, 10000, "output", ["新GN", "GN2"]),
    ],
    "conditions": [
        cond("gn_iso_sqrt", "假设闪光输出与功率成正比、灯头变焦和柔光附件不变。"),
        cond("gn_iso_positive", "GN1、ISO1、ISO2 必须大于 0。"),
    ],
    "source": src(13, "4.2 闪光指数的 ISO 与功率换算", "第4章 闪光与平方反比",
                  "GN₂ = GN₁ × √(ISO₂ / ISO₁)",
                  "https://en.wikipedia.org/wiki/Guide_number", "1329809850",
                  "It is easy to use guide numbers to calculate either an aperture or a flash-to-subject distance.",
                  "用闪光指数可以方便地计算光圈或闪光到主体的距离。"),
    "example": ex("GN1=40 m（ISO100），ISO2=400 时，GN2=80 m。",
                  {"GN1": 40, "ISO1": 100, "ISO2": 400}, r_gn_iso(40, 100, 400), "m"),
    "related": ["flash_guide", "flash_power"],
    "depends_on": {}, "tags": ["闪光", "ISO"], "inverse_solvable": True,
})

cards.append({
    "id": "flash_power", "name": "闪光指数的功率换算", "category": "闪光",
    "aliases": ["闪光功率换算", "GN功率", "功率指数", "闪光功率"],
    "keywords": ["闪光", "GN", "功率", "换算"],
    "display": "GN2 = GN1 × sqrt(P2 / P1)", "expression": "GN1 * sqrt(P2 / P1)",
    "output_symbol": "GN2",
    "variables": [
        v("GN1", "原闪光指数", "m", 0.1, 1000, "input", ["原GN", "GN1"]),
        v("P1", "原闪光功率", "dimensionless", 0.001, 100, "input", ["原功率", "P1"]),
        v("P2", "新闪光功率", "dimensionless", 0.001, 100, "input", ["新功率", "P2"]),
        v("GN2", "换算后闪光指数", "m", 0.1, 10000, "output", ["新GN", "GN2"]),
    ],
    "conditions": [
        cond("gn_power_sqrt", "假设闪光输出与相对功率成正比，灯头变焦和柔光附件不变。"),
        cond("gn_power_positive", "GN1、P1、P2 必须大于 0。"),
    ],
    "source": src(13, "4.2 闪光指数的 ISO 与功率换算", "第4章 闪光与平方反比",
                  "GN₂ = GN₁ × √(P₂ / P₁)",
                  "https://en.wikipedia.org/wiki/Guide_number", "1329809850",
                  "It is easy to use guide numbers to calculate either an aperture or a flash-to-subject distance.",
                  "用闪光指数可以方便地计算光圈或闪光到主体的距离。"),
    "example": ex("GN1=40 m、功率 1/1→1/4 时，GN2=20 m。",
                  {"GN1": 40, "P1": 1, "P2": 0.25}, r_gn_power(40, 1, 0.25), "m"),
    "related": ["flash_guide", "gn_iso"],
    "depends_on": {}, "tags": ["闪光", "功率"], "inverse_solvable": True,
})

cards.append({
    "id": "inverse_square", "name": "平方反比与照度", "category": "闪光",
    "aliases": ["平方反比", "距离平方反比", "闪光衰减", "照度衰减"],
    "keywords": ["平方反比", "照度", "距离", "闪光", "衰减"],
    "display": "E2 = E1 × (d1 / d2)²", "expression": "E1 * (d1 / d2)**2", "output_symbol": "E2",
    "variables": [
        v("E1", "原照度", "lux", 1e-6, 1e12, "input", ["原照度", "E1"]),
        v("d1", "原距离", "m", 0.001, 1000, "input", ["原距离", "d1"]),
        v("d2", "新距离", "m", 0.001, 1000, "input", ["新距离", "d2"]),
        v("E2", "新照度", "lux", 1e-12, 1e12, "output", ["新照度", "E2"]),
    ],
    "conditions": [
        cond("inv_sq_point", "只适用于点光源、自由空间、无反射面、无光束整形。"),
        cond("inv_sq_positive", "d1、d2 必须大于 0。"),
    ],
    "source": src(14, "4.3 平方反比与闪光衰减", "第4章 闪光与平方反比",
                  "E₂ = E₁ × (d₁ / d₂)²",
                  "https://en.wikipedia.org/wiki/Inverse-square_law", "1378810909",
                  "The intensity (or illuminance or irradiance) of light or other linear waves radiating from a point source ... is inversely proportional to the square of the distance from the source, so an object (of the same size) twice as far away receives only one-quarter the energy (in the same time period).",
                  "点光源的光强/照度与距离平方成反比；距离翻倍，能量降到四分之一。"),
    "example": ex("E1=1000 lux、d1=2 m、d2=4 m 时，E2=250 lux。",
                  {"E1": 1000, "d1": 2, "d2": 4}, r_inv_sq(1000, 2, 4), "lux"),
    "related": ["flash_guide", "gn_iso"],
    "depends_on": {}, "tags": ["平方反比", "照度"], "inverse_solvable": True,
})

cards.append({
    "id": "camera_shake", "name": "安全快门", "category": "拍摄",
    "aliases": ["安全快门", "手持快门", "防抖快门", "安全曝光时间"],
    "keywords": ["安全快门", "手持", "焦距", "裁切", "抖动"],
    "display": "t_min = 1 / (f × crop)", "expression": "1 / (f * crop)", "output_symbol": "t_min",
    "variables": [
        v("f", "焦距", "mm", 1, 2000, "input", ["焦距", "物理焦距"]),
        v("crop", "裁切系数", "dimensionless", 0.1, 10, "input", ["裁切", "画幅系数"], "全画幅=1，APS-C 常见 1.5/1.6，M4/3=2。"),
        v("t_min", "安全快门下限", "s", 1e-6, 10, "output", ["安全快门", "最短快门"]),
    ],
    "conditions": [
        cond("shake_empirical", "经验值，取决于像素密度、防抖、拍摄姿势、风力和输出尺寸；高像素机身应更保守。"),
        cond("shake_positive", "f 与 crop 必须大于 0。"),
    ],
    "source": src(15, "5.1 安全快门与 500 法则", "第5章 拍摄与星空", "t_min = 1 / (f × crop)",
                  "https://en.wikipedia.org/wiki/Shutter_speed", "1382495283",
                  "The camera's shutter speed, the lens's aperture or f-stop, and the scene's luminance together determine the amount of light that reaches the film or sensor (the exposure).",
                  "快门速度、光圈和场景亮度共同决定到达胶片或传感器的光量。"),
    "example": ex("f=50 mm、crop=1.5 时，t_min≈1/75 s。", {"f": 50, "crop": 1.5},
                  r_shake(50, 1.5), "s"),
    "related": ["astro_500", "fov"],
    "depends_on": {}, "tags": ["手持", "安全快门"], "inverse_solvable": True,
})

cards.append({
    "id": "astro_500", "name": "星空 500 法则", "category": "拍摄",
    "aliases": ["500法则", "500 法则", "星空快门", "星轨快门", "星空曝光"],
    "keywords": ["星空", "500法则", "星点", "曝光", "天文"],
    "display": "t_max = 500 / (f × crop)", "expression": "500 / (f * crop)", "output_symbol": "t_max",
    "variables": [
        v("f", "焦距", "mm", 1, 2000, "input", ["焦距", "物理焦距"]),
        v("crop", "裁切系数", "dimensionless", 0.1, 10, "input", ["裁切", "画幅系数"]),
        v("t_max", "最长星空曝光时间", "s", 0.001, 3600, "output", ["最长曝光", "星空快门"]),
    ],
    "conditions": [
        cond("astro_500_empirical", "经验法则，假设全画幅等效焦距、星点可接受拖线、无赤道仪；高像素相机常用 300 法则或 NPF 法则。"),
        cond("astro_positive", "f 与 crop 必须大于 0。"),
    ],
    "source": src(15, "5.1 安全快门与 500 法则", "第5章 拍摄与星空", "t_max = 500 / (f × crop)",
                  "https://en.wikipedia.org/wiki/Astrophotography", "1382400159",
                  "", "500 法则用于估算星点不拖线的最长曝光。"),
    "example": ex("f=24 mm、全画幅 crop=1 时，t_max≈20.8 s。", {"f": 24, "crop": 1.0},
                  r_astro(24, 1.0), "s"),
    "related": ["camera_shake", "fov"],
    "depends_on": {}, "tags": ["星空", "500法则"], "inverse_solvable": True,
})

cards.append({
    "id": "hyperfocal", "name": "超焦距", "category": "景深",
    "aliases": ["超焦距", "hyperfocal", "H值", "H 值", "超焦点"],
    "keywords": ["超焦距", "H", "景深", "对焦", "弥散圆"],
    "display": "H = f² / (N × c) + f", "expression": "f**2 / (N * c) + f", "output_symbol": "H",
    "variables": [
        v("f", "焦距", "mm", 1, 2000, "input", ["焦距", "物理焦距"]),
        v("N", "光圈值", "f-number", 0.7, 64, "input", ["光圈", "光圈值"]),
        v("c", "容许弥散圆直径", "mm", 0.001, 1, "input", ["弥散圆", "CoC", "容许弥散圆"]),
        v("H", "超焦距", "mm", 1, 1e12, "output", ["超焦距", "H"]),
    ],
    "conditions": [
        cond("hyp_thin_lens", "薄透镜、近轴近似；实际镜头主面位置和像差会带来偏差。"),
        cond("hyp_c", "c 必须按画幅和观看条件选取；本汇编不默认 c，缺 c 时只追问。"),
        cond("hyp_positive", "f、N、c 必须大于 0。"),
    ],
    "source": src(16, "6.1 超焦距", "第6章 超焦距与景深", "H = f² / (N × c) + f",
                  "https://en.wikipedia.org/wiki/Hyperfocal_distance", "1382493010",
                  "For the first definition, H = f^2/(Nc) + f where H is the hyperfocal distance; f is the focal length of the lens; N is f-number (f/D for aperture diameter D); and c is the circle of confusion limit.",
                  "超焦距 H=f²/(Nc)+f，其中 f 为焦距、N 为光圈值、c 为弥散圆限值。"),
    "example": ex("f=50 mm、N=8、c=0.03 mm 时，H≈10466.7 mm。", {"f": 50, "N": 8, "c": 0.03},
                  r_hyp(50, 8, 0.03), "mm"),
    "related": ["dof_near", "dof_far", "dof_total", "coc_diagonal"],
    "depends_on": {}, "tags": ["景深", "超焦距"], "inverse_solvable": True,
})

for fid, name, out_symbol, expr, page, sec, quote, upd, upd_zh, ref, example_text, ex_inputs, ex_value in [
    ("dof_near", "景深近界", "Dn", "s * (H - f) / (H + s - 2*f)", 17, "6.2 景深近界",
     "Dn = s × (H − f) / (H + s − 2f)", "For cameras that can only focus on one object distance at a time, depth of field is the distance between the nearest and the farthest objects that are in acceptably sharp focus in the image.",
     "景深是最近与最远可接受清晰物体之间的距离。", r_dn,
     "f=50 mm、N=8、c=0.03 mm、s=3000 mm 时，Dn≈2337.9 mm。", {"s": 3000, "f": 50, "N": 8, "c": 0.03}, r_dn(3000, H_EX, 50)),
    ("dof_far", "景深远界", "Df", "s * (H - f) / (H - s)", 18, "6.3 景深远界",
     "Df = s × (H − f) / (H − s)", "For cameras that can only focus on one object distance at a time, depth of field is the distance between the nearest and the farthest objects that are in acceptably sharp focus in the image.",
     "景深是最近与最远可接受清晰物体之间的距离。", r_df,
     "沿用上例，Df≈4185.3 mm。", {"s": 3000, "f": 50, "N": 8, "c": 0.03}, r_df(3000, H_EX, 50)),
    ("dof_total", "景深总深", "DOF", "2 * s * (H - f) * (s - f) / ((H - s) * (H + s - 2*f))", 19, "6.4 景深总深",
     "DOF = Df − Dn = 2 × s × (H − f) × (s − f) / ((H − s) × (H + s − 2f))",
     "For cameras that can only focus on one object distance at a time, depth of field is the distance between the nearest and the farthest objects that are in acceptably sharp focus in the image.",
     "景深是最近与最远可接受清晰物体之间的距离。", r_dof,
     "沿用上例，DOF≈1847.4 mm。", {"s": 3000, "f": 50, "N": 8, "c": 0.03}, r_dof(3000, H_EX, 50)),
]:
    cards.append({
        "id": fid, "name": name, "category": "景深",
        "aliases": [name, out_symbol, {"dof_near": "前景深", "dof_far": "后景深", "dof_total": "景深"}[fid],
                    {"dof_near": "近界", "dof_far": "远界", "dof_total": "总景深"}[fid]],
        "keywords": ["景深", "超焦距", out_symbol, "对焦"],
        "display": f"{out_symbol} 由 H、s、f 计算", "expression": expr, "output_symbol": out_symbol,
        "variables": [
            v("s", "对焦距离", "mm", 1, 1e7, "input", ["对焦距离", "物距", "拍摄距离"]),
            v("f", "焦距", "mm", 1, 2000, "input", ["焦距", "物理焦距"]),
            v("H", "超焦距", "mm", 1, 1e12, "derived", ["超焦距", "H"]),
            v("N", "光圈值", "f-number", 0.7, 64, "dependency", ["光圈", "光圈值"]),
            v("c", "容许弥散圆直径", "mm", 0.001, 1, "dependency", ["弥散圆", "CoC"]),
            v(out_symbol, {"Dn": "景深近界", "Df": "景深远界", "DOF": "景深总深"}[out_symbol],
              "mm", 0, 1e12, "output", [out_symbol]),
        ],
        "conditions": [
            cond(f"{fid}_s_lt_H", "必须 s < H；否则远界为无穷远或公式失效，不能给出有限景深。"),
            cond(f"{fid}_s_gt_f", "必须 s > f；对焦距离必须大于焦距。"),
            cond(f"{fid}_thin", "薄透镜近似；微距下应改用微距景深公式。"),
            cond(f"{fid}_c", "c 由画幅与观看条件决定；缺 c 时只追问，不默认。"),
        ],
        "source": src(page, sec, "第6章 超焦距与景深", quote,
                      "https://en.wikipedia.org/wiki/Depth_of_field", "1380387295", upd, upd_zh),
        "example": ex(example_text, ex_inputs, ex_value, "mm"),
        "related": ["hyperfocal", "dof_near", "dof_far", "dof_total", "coc_diagonal"],
        "depends_on": {"H": {"formula_id": "hyperfocal", "input_map": {"f": "f", "N": "N", "c": "c"}}},
        "tags": ["景深", "超焦距"], "inverse_solvable": True,
    })

cards.append({
    "id": "coc_diagonal", "name": "容许弥散圆（画幅对角线）", "category": "景深",
    "aliases": ["容许弥散圆", "弥散圆", "CoC", "coc", "画幅弥散圆"],
    "keywords": ["弥散圆", "CoC", "画幅", "对角线", "清晰度"],
    "display": "c = d_sensor / 1500", "expression": "d_sensor / 1500", "output_symbol": "c",
    "variables": [
        v("d_sensor", "传感器对角线", "mm", 1, 1000, "input", ["画幅对角线", "传感器对角线", "对角线"]),
        v("c", "容许弥散圆直径", "mm", 0.0001, 10, "output", ["弥散圆", "CoC"]),
    ],
    "conditions": [
        cond("coc_1500", "d/1500 是工程约定，不是唯一标准；观看距离、输出尺寸和像素密度都会影响 c。"),
        cond("coc_positive", "d_sensor 必须大于 0。"),
    ],
    "source": src(20, "6.5 容许弥散圆与画幅", "第6章 超焦距与景深", "c = d / 1500",
                  "https://en.wikipedia.org/wiki/Circle_of_confusion", "1335590423",
                  "For full-frame 35 mm format (24 mm × 36 mm, 43 mm diagonal), a widely used CoC limit is d/1500, or 0.029 mm for full-frame 35 mm format, which corresponds to resolving 5 lines per millimeter on a print of 30 cm diagonal.",
                  "全画幅 43 mm 对角线常用 d/1500，即 0.029 mm。"),
    "example": ex("全画幅对角线 43.27 mm 时，c≈0.02885 mm。", {"d_sensor": 43.2666},
                  r_coc(43.2666), "mm"),
    "related": ["hyperfocal", "dof_total", "diffraction_limit"],
    "depends_on": {}, "tags": ["弥散圆", "画幅"], "inverse_solvable": True,
})

cards.append({
    "id": "magnification", "name": "横向放大倍率", "category": "微距",
    "aliases": ["放大倍率", "横向放大倍率", "倍率 m", "微距倍率"],
    "keywords": ["放大倍率", "微距", "m", "对焦距离"],
    "display": "m = f / (s − f)", "expression": "f / (s - f)", "output_symbol": "m",
    "variables": [
        v("f", "焦距", "mm", 1, 2000, "input", ["焦距", "物理焦距"]),
        v("s", "对焦距离", "mm", 1, 1e7, "input", ["对焦距离", "物距"]),
        v("m", "放大倍率", "dimensionless", 0, 50, "output", ["放大倍率", "倍率"]),
    ],
    "conditions": [
        cond("mag_s_gt_f", "必须 s > f；s=f 时 m 无穷大。"),
        cond("mag_thin", "薄透镜、对称镜头；内对焦/浮动对焦会改变有效焦距。"),
    ],
    "source": src(21, "7.1 横向放大倍率", "第7章 微距与皮腔", "m = f / (s − f)",
                  "https://en.wikipedia.org/wiki/Magnification", "1378623210",
                  "", "横向放大倍率是像高与物高之比。"),
    "example": ex("f=50 mm、s=300 mm 时，m=0.2（1:5）。", {"f": 50, "s": 300},
                  r_mag(50, 300), "dimensionless"),
    "related": ["macro_dof", "macro_aperture", "bellows_factor"],
    "depends_on": {}, "tags": ["微距", "放大倍率"], "inverse_solvable": True,
})

cards.append({
    "id": "macro_dof", "name": "微距景深", "category": "微距",
    "aliases": ["微距景深", "近摄景深", "微距DOF", "macro DOF"],
    "keywords": ["微距", "景深", "放大倍率", "近摄"],
    "display": "DOF_macro ≈ 2 × N × c × (1 + m) / m²",
    "expression": "2 * N * c * (1 + m) / m**2", "output_symbol": "DOF_macro",
    "variables": [
        v("N", "光圈值", "f-number", 0.7, 64, "input", ["光圈", "光圈值"]),
        v("c", "容许弥散圆直径", "mm", 0.001, 1, "input", ["弥散圆", "CoC"]),
        v("m", "放大倍率", "dimensionless", 0.001, 50, "input", ["放大倍率", "倍率"]),
        v("DOF_macro", "微距景深", "mm", 0, 1e9, "output", ["微距景深", "近摄景深"]),
    ],
    "conditions": [
        cond("macro_dof_m", "m>0；m→0 时公式退化为普通景深，应改用景深总深公式。"),
        cond("macro_dof_thin", "薄透镜、对称镜头、近轴近似；实际微距镜头有效光圈和像差会改变结果。"),
    ],
    "source": src(22, "7.2 微距景深", "第7章 微距与皮腔", "DOF_macro ≈ 2 × N × c × (1 + m) / m²",
                  "https://en.wikipedia.org/wiki/Depth_of_field", "1380387295",
                  "For cameras that can only focus on one object distance at a time, depth of field is the distance between the nearest and the farthest objects that are in acceptably sharp focus in the image.",
                  "景深是最近与最远可接受清晰物体之间的距离。"),
    "example": ex("N=8、c=0.03 mm、m=1 时，DOF≈0.96 mm。", {"N": 8, "c": 0.03, "m": 1},
                  r_macro_dof(8, 0.03, 1), "mm"),
    "related": ["magnification", "macro_aperture", "dof_total"],
    "depends_on": {}, "tags": ["微距", "景深"], "inverse_solvable": True,
})

cards.append({
    "id": "macro_aperture", "name": "微距有效光圈", "category": "微距",
    "aliases": ["有效光圈", "微距有效光圈", "N_eff", "近摄有效光圈"],
    "keywords": ["微距", "有效光圈", "放大倍率", "曝光"],
    "display": "N_eff = N × (1 + m)", "expression": "N * (1 + m)", "output_symbol": "N_eff",
    "variables": [
        v("N", "标称光圈值", "f-number", 0.7, 64, "input", ["光圈", "标称光圈"]),
        v("m", "放大倍率", "dimensionless", 0, 50, "input", ["放大倍率", "倍率"]),
        v("N_eff", "有效光圈值", "f-number", 0.7, 1000, "output", ["有效光圈", "N_eff"]),
    ],
    "conditions": [
        cond("macro_ap_thin", "薄透镜、对称镜头；内对焦镜头实际 N_eff 可能小于此式。"),
        cond("macro_ap_m", "m≥0；m=0 时 N_eff=N。"),
    ],
    "source": src(23, "7.3 微距有效光圈", "第7章 微距与皮腔", "N_eff = N × (1 + m)",
                  "https://en.wikipedia.org/wiki/F-number", "1373665070",
                  "The f-number N is given by: N = f/D where f is the focal length, and D is the diameter of the entrance pupil (effective aperture).",
                  "光圈值 N=f/D，其中 f 为焦距、D 为入瞳直径。"),
    "example": ex("N=8、m=1 时，N_eff=16（f/16）。", {"N": 8, "m": 1},
                  r_macro_n(8, 1), "f-number"),
    "related": ["magnification", "bellows_factor", "macro_dof"],
    "depends_on": {}, "tags": ["微距", "光圈"], "inverse_solvable": True,
})

cards.append({
    "id": "bellows_factor", "name": "皮腔曝光倍率", "category": "微距",
    "aliases": ["皮腔曝光", "皮腔补偿", "皮腔倍率", "皮腔伸出", "bellows"],
    "keywords": ["皮腔", "大画幅", "曝光补偿", "放大倍率"],
    "display": "factor = (1 + m)²", "expression": "(1 + m)**2", "output_symbol": "factor",
    "variables": [
        v("m", "放大倍率", "dimensionless", 0, 50, "input", ["放大倍率", "倍率"]),
        v("factor", "曝光倍率", "dimensionless", 1, 1e6, "output", ["曝光倍率", "补偿倍率"]),
    ],
    "conditions": [
        cond("bellows_thin", "薄透镜、对称镜头；远摄/反远摄镜头的出瞳位置会改变实际照度。"),
        cond("bellows_m", "m≥0；m=1 时 factor=4，需要 +2 档。"),
        cond("bellows_reciprocity", "大画幅长曝光可能遇到倒易律失效，本汇编不覆盖其曲线。"),
    ],
    "source": src(24, "7.4 皮腔伸出与曝光补偿", "第7章 微距与皮腔", "factor = (1 + m)²",
                  "https://en.wikipedia.org/wiki/Bellows_(photography)", "1352849199",
                  "Bellows allow movements that can be used to correct distortion in a photograph and to avoid converging or diverging verticals.",
                  "皮腔允许进行校正畸变、避免垂直线汇聚的移轴动作。"),
    "example": ex("m=1 时，factor=4，需要 +2 档。", {"m": 1}, r_bellows(1), "dimensionless"),
    "related": ["magnification", "macro_aperture", "exposure_compensation"],
    "depends_on": {}, "tags": ["皮腔", "大画幅"], "inverse_solvable": True,
})

cards.append({
    "id": "fov", "name": "水平视场角", "category": "画幅",
    "aliases": ["视场角", "水平视场角", "FOV", "视角", "镜头视角"],
    "keywords": ["视场角", "FOV", "焦距", "画幅", "视角"],
    "display": "FOV = 2 × atan(W / (2f))", "expression": "2 * atan(W / (2*f)) * 180 / pi",
    "output_symbol": "FOV",
    "variables": [
        v("W", "传感器宽度", "mm", 1, 1000, "input", ["传感器宽度", "画幅宽度", "宽度"]),
        v("f", "焦距", "mm", 1, 2000, "input", ["焦距", "物理焦距"]),
        v("FOV", "视场角", "deg", 0.1, 179.9, "output", ["视场角", "视角"]),
    ],
    "conditions": [
        cond("fov_rectilinear", "只适用于无畸变的直线投影镜头；鱼眼、全景、移轴拼接不适用。"),
        cond("fov_infinity", "默认对焦无穷远；有限对焦距离时有效焦距会变化。"),
        cond("fov_positive", "W 与 f 必须大于 0。"),
    ],
    "source": src(25, "8.1 水平视场角", "第8章 画幅与视场", "FOV = 2 × atan(W / (2f))",
                  "https://en.wikipedia.org/wiki/Angle_of_view", "1378348648",
                  "For lenses projecting rectilinear (non-spatially distorted) images of distant objects, the effective focal length and the image format dimensions completely define the angle of view.",
                  "对直线投影镜头，有效焦距和画幅尺寸完全决定视场角。"),
    "example": ex("W=36 mm、f=50 mm 时，FOV≈39.6°。", {"W": 36, "f": 50}, r_fov(36, 50), "deg"),
    "related": ["crop_focal", "camera_shake"],
    "depends_on": {}, "tags": ["视场角", "画幅"], "inverse_solvable": True,
})

cards.append({
    "id": "crop_focal", "name": "裁切等效焦距", "category": "画幅",
    "aliases": ["等效焦距", "裁切焦距", "焦距换算", "crop焦距"],
    "keywords": ["裁切", "等效焦距", "画幅", "crop"],
    "display": "f_eq = f × crop", "expression": "f * crop", "output_symbol": "f_eq",
    "variables": [
        v("f", "物理焦距", "mm", 1, 2000, "input", ["焦距", "物理焦距"]),
        v("crop", "裁切系数", "dimensionless", 0.1, 10, "input", ["裁切", "画幅系数"]),
        v("f_eq", "等效焦距", "mm", 1, 20000, "output", ["等效焦距", "f_eq"]),
    ],
    "conditions": [
        cond("crop_eq_diag", "等效焦距按对角线视角定义；不同画幅比例会有细微差异。"),
        cond("crop_not_mag", "裁切系数不是放大倍率；它不增加分辨率或细节。"),
    ],
    "source": src(26, "8.2 裁切画幅下的等效焦距与等效光圈", "第8章 画幅与视场", "f_eq = f × crop",
                  "https://en.wikipedia.org/wiki/Crop_factor", "1353669730",
                  "The most commonly used definition of crop factor is the ratio of a 35 mm frame's diagonal (43.3 mm) to the diagonal of the image sensor in question",
                  "裁切系数最常用的定义是全画幅对角线（43.3 mm）与传感器对角线之比。"),
    "example": ex("f=50 mm、crop=1.5 时，f_eq=75 mm。", {"f": 50, "crop": 1.5},
                  r_crop_f(50, 1.5), "mm"),
    "related": ["crop_aperture", "fov"],
    "depends_on": {}, "tags": ["裁切", "焦距"], "inverse_solvable": True,
})

cards.append({
    "id": "crop_aperture", "name": "裁切等效光圈", "category": "画幅",
    "aliases": ["等效光圈", "裁切光圈", "光圈换算", "crop光圈"],
    "keywords": ["裁切", "等效光圈", "景深", "crop"],
    "display": "N_eq = N × crop", "expression": "N * crop", "output_symbol": "N_eq",
    "variables": [
        v("N", "物理光圈值", "f-number", 0.7, 64, "input", ["光圈", "物理光圈"]),
        v("crop", "裁切系数", "dimensionless", 0.1, 10, "input", ["裁切", "画幅系数"]),
        v("N_eq", "等效光圈", "f-number", 0.1, 1000, "output", ["等效光圈", "N_eq"]),
    ],
    "conditions": [
        cond("crop_ap_dof", "等效光圈只用于比较景深和衍射，不改变实际曝光；不要把它当成进光量变小。"),
        cond("crop_ap_positive", "N 与 crop 必须大于 0。"),
    ],
    "source": src(26, "8.2 裁切画幅下的等效焦距与等效光圈", "第8章 画幅与视场", "N_eq = N × crop",
                  "https://en.wikipedia.org/wiki/Crop_factor", "1353669730",
                  "Given the same 3:2 aspect ratio as 35mm's 36 mm × 24 mm area, this is equivalent to the ratio of heights or ratio of widths; the ratio of sensor areas is the square of the crop factor.",
                  "在相同 3:2 比例下，裁切系数等于高度比或宽度比；面积比是其平方。"),
    "example": ex("N=1.8、crop=1.5 时，N_eq=2.7。", {"N": 1.8, "crop": 1.5},
                  r_crop_n(1.8, 1.5), "f-number"),
    "related": ["crop_focal", "dof_total"],
    "depends_on": {}, "tags": ["裁切", "光圈"], "inverse_solvable": True,
})

cards.append({
    "id": "airy_disk", "name": "艾里斑直径", "category": "衍射",
    "aliases": ["艾里斑", "Airy斑", "衍射斑", "艾里斑直径"],
    "keywords": ["衍射", "艾里斑", "波长", "光圈"],
    "display": "d_Airy = 2.44 × λ × N", "expression": "2.44 * lambda_um * N", "output_symbol": "d_Airy",
    "variables": [
        v("lambda_um", "波长", "um", 0.2, 2.0, "input", ["波长", "lambda", "λ"]),
        v("N", "光圈值", "f-number", 0.7, 64, "input", ["光圈", "光圈值"]),
        v("d_Airy", "艾里斑直径", "um", 0.01, 1000, "output", ["艾里斑", "d_Airy"]),
    ],
    "conditions": [
        cond("airy_circular", "圆孔、均匀照明、焦平面近似；实际镜头有像差、渐晕和像素采样。"),
        cond("airy_2_44", "2.44 来自第一暗环半径 1.22λN；FWHM/RMS 定义会给出不同系数。"),
        cond("airy_positive", "λ 与 N 必须大于 0。"),
    ],
    "source": src(27, "9.1 艾里斑直径", "第9章 衍射", "d_Airy = 2.44 × λ × N",
                  "https://en.wikipedia.org/wiki/Airy_disk", "1369075623",
                  "If two objects imaged by a camera are separated by an angle small enough that their Airy disks on the camera detector start overlapping, the objects cannot be clearly separated any more in the image, and they start blurring together.",
                  "当两个物体的艾里斑开始重叠时，它们无法再被清晰分辨。"),
    "example": ex("λ=0.55 µm、N=8 时，d_Airy≈10.74 µm。", {"lambda_um": 0.55, "N": 8},
                  r_airy(0.55, 8), "um"),
    "related": ["diffraction_limit", "coc_diagonal"],
    "depends_on": {}, "tags": ["衍射", "艾里斑"], "inverse_solvable": True,
})

cards.append({
    "id": "diffraction_limit", "name": "衍射极限光圈", "category": "衍射",
    "aliases": ["衍射极限光圈", "衍射极限", "极限光圈", "N_limit"],
    "keywords": ["衍射", "极限光圈", "弥散圆", "波长"],
    "display": "N_limit = c / (2.44 × λ)", "expression": "c / (2.44 * lambda_um * 0.001)",
    "output_symbol": "N_limit",
    "variables": [
        v("c", "容许弥散圆直径", "mm", 0.001, 1, "input", ["弥散圆", "CoC"]),
        v("lambda_um", "波长", "um", 0.2, 2.0, "input", ["波长", "lambda", "λ"]),
        v("N_limit", "衍射极限光圈", "f-number", 0.7, 1000, "output", ["极限光圈", "N_limit"]),
    ],
    "conditions": [
        cond("diff_limit_criterion", "用“艾里斑直径=CoC”作为工程判据，不是绝对清晰度阈值。"),
        cond("diff_limit_output", "结果表示开始明显受衍射限制的光圈，不是超过就完全不能拍。"),
        cond("diff_limit_positive", "c 与 λ 必须大于 0。"),
    ],
    "source": src(28, "9.2 衍射极限光圈", "第9章 衍射", "N_limit = c / (2.44 × λ)",
                  "https://en.wikipedia.org/wiki/Diffraction-limited_system", "1381257458",
                  "At small apertures, such as f/22, most modern lenses are limited only by diffraction and not by aberrations or other imperfections in the construction.",
                  "在小光圈（如 f/22）下，现代镜头主要受衍射限制，而不是像差。"),
    "example": ex("c=0.03 mm、λ=0.55 µm 时，N_limit≈22.4。", {"c": 0.03, "lambda_um": 0.55},
                  r_diff_limit(0.03, 0.55), "f-number"),
    "related": ["airy_disk", "coc_diagonal"],
    "depends_on": {}, "tags": ["衍射", "光圈"], "inverse_solvable": True,
})

cards.append({
    "id": "ev_difference", "name": "曝光值差", "category": "曝光",
    "aliases": ["曝光值差", "EV差", "档位差", "曝光差"],
    "keywords": ["EV", "差", "档位", "曝光"],
    "display": "ΔEV = EV2 − EV1", "expression": "EV2 - EV1", "output_symbol": "delta_EV",
    "variables": [
        v("EV1", "原曝光值", "EV", -20, 40, "input", ["原EV", "EV1"]),
        v("EV2", "新曝光值", "EV", -20, 40, "input", ["新EV", "EV2"]),
        v("delta_EV", "曝光值差", "EV", -60, 60, "output", ["EV差", "曝光差"]),
    ],
    "conditions": [
        cond("ev_diff_sign", "ΔEV 为正表示 EV2 更大（画面更暗）；为负表示 EV2 更小（画面更亮）。"),
    ],
    "source": src(3, "2.1.1 曝光值差", "第2章 曝光基础", "ΔEV = EV₂ − EV₁",
                  "https://en.wikipedia.org/wiki/Exposure_value", "1352562239",
                  "Exposure value is a base-2 logarithmic scale",
                  "曝光值是以 2 为底的对数标度。"),
    "example": ex("EV1=15、EV2=12 时，ΔEV=−3，表示减 3 档。", {"EV1": 15, "EV2": 12},
                  r_ev_diff(15, 12), "EV"),
    "related": ["ev100", "nd_filter"],
    "depends_on": {}, "tags": ["EV", "档位"], "inverse_solvable": True,
})

data = {
    "version": "2.0",
    "domain": "摄影光学与曝光计算",
    "manual": MANUAL,
    "license": LIC,
    "generated_by": "tools/build_formulas.py",
    "count": len(cards),
    "formulas": cards,
}
OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", OUT, "cards", len(cards))
for c in cards:
    print(c["id"], c["source"]["page"], c["example"]["output"]["value"])
