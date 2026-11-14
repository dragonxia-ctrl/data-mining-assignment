# -*- coding: utf-8 -*-
"""生成 24 题“挑战集”（未参与主 60 题调参的改写/反解题）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
import expected as E  # noqa: E402

Q = []


def add(question, formula, value, unit, pages, category="challenge", note="", **kw):
    Q.append({
        "id": f"c{len(Q)+1:03d}", "category": category, "question": question,
        "expected_response": "answer", "expected_formula": formula,
        "expected_value": value, "expected_unit": unit, "expected_pages": pages,
        "expected_quote_keywords": kw.pop("quote", []), "note": note,
        "rel_tolerance": 1e-6, "abs_tolerance": 1e-6, **kw,
    })


add("光圈开到 f/4，快门 1/60 秒，EV100 是多少？", "ev100", E.ev100(4, 1 / 60), "EV", [3],
    quote=["EV"], note="换一种说法")
add("ISO 800 在晴天 f/16 下用多快快门？", "sunny16", E.sunny16(800), "s", [7],
    quote=["ISO"], note="阳光十六换 ISO")
add("ND1000 相当于几档减光？", "nd_filter", E.nd_stops(1000), "EV", [9],
    quote=["factor"], note="ND1000")
add("闪光灯 GN=36，离主体 3 米，该用多大光圈？", "flash_guide", E.flash_guide(36, 3), "f-number", [12],
    quote=["GN"], note="GN 换数值")
add("GN=36 从 ISO100 提到 ISO200 后是多少？", "gn_iso", E.gn_iso(36, 100, 200), "m", [13],
    quote=["GN₂"], note="GN ISO 换算")
add("50 mm 镜头在 APS-C 上手持，安全快门大概多少？", "camera_shake", E.camera_shake(50, 1.5), "s", [15],
    quote=["安全快门"], note="APS-C 安全快门")
add("24 mm 全画幅拍星空，500 法则最长曝光？", "astro_500", E.astro_500(24, 1), "s", [15],
    quote=["500"], note="500 法则")
add("35 mm、f/11、c=0.03 mm 的超焦距？", "hyperfocal", E.hyperfocal(35, 11, 0.03), "mm", [16],
    quote=["H"], note="超焦距")
add("全画幅 43.27 mm 对角线，c 取多少？", "coc_diagonal", E.coc_diagonal(43.27), "mm", [20],
    quote=["c"], note="CoC")
add("100 mm 镜头对焦 1 m，放大倍率？", "magnification", E.magnification(100, 1000), "dimensionless", [21],
    quote=["m"], note="放大倍率")
add("1:2 微距、f/11，有效光圈？", "macro_aperture", E.macro_aperture(11, 0.5), "f-number", [23],
    quote=["N_eff"], note="微距有效光圈")
add("m=0.5 时皮腔曝光倍率？", "bellows_factor", E.bellows_factor(0.5), "dimensionless", [24],
    quote=["factor"], note="皮腔")
add("36 mm 宽、24 mm 焦距的视场角？", "fov", E.fov(36, 24), "deg", [25],
    quote=["FOV"], note="视场角")
add("50 mm 镜头在 M4/3 上等效焦距？", "crop_focal", E.crop_focal(50, 2), "mm", [26],
    quote=["crop"], note="裁切")
add("c=0.029 mm、550 nm 的衍射极限光圈？", "diffraction_limit", E.diffraction_limit(0.029, 0.55), "f-number", [28],
    quote=["N_limit"], note="衍射极限")
add("EV15 到 EV11 相差几档？", "ev_difference", E.ev_difference(15, 11), "EV", [3],
    quote=["EV"], note="EV 差")
add("ND8 后从 1/250 s 变成多少？", "nd_time", E.nd_time(1 / 250, 8), "s", [11],
    quote=["t_new"], note="ND 后快门")
add("EV_ISO=15、ISO=800、N=5.6，快门多少？", "ev100", E.inverse_ev100_t(12, 5.6), "s", [4, 3],
    quote=["EV"], note="链式反解")
add("已知景深总深 2 m、f=35、N=11、c=0.03，求对焦距离", "dof_total",
    E.inverse_dof_total_s(2000, 35, 11, 0.03), "mm", [19], quote=["DOF"], note="DOF 反解")
add("已知 GN2=60、GN1=30、ISO1=100，求 ISO2", "gn_iso",
    E.inverse_gn_iso2(60, 30, 100), "ISO", [13], quote=["ISO"], note="GN ISO 反解")
add("已知新快门 1/60、原快门 1/250，求曝光补偿", "exposure_compensation",
    E.inverse_ec(1 / 60, 1 / 250), "EV", [8], quote=["EC"], note="EC 反解")
add("已知视场角 60 度、W=36 mm，求焦距", "fov",
    E.inverse_fov_f(60, 36), "mm", [25], quote=["FOV"], note="FOV 反解")
add("已知微距景深 2 mm、N=11、c=0.03，求放大倍率", "macro_dof",
    E.inverse_macro_dof_m(2, 11, 0.03), "dimensionless", [22], quote=["DOF"], note="微距反解")
add("ND8 加 ND0.9 一共几档？", "nd_stacked_factor",
    E.nd_stops(8) + E.nd_density_stops(0.9), "EV", [11], quote=["ND"], note="混合表示，挑战")

OUT = EVAL_DIR / "challenge_questions.jsonl"
OUT.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in Q) + "\n", encoding="utf-8")
print(f"wrote {OUT} ({len(Q)} questions)")
