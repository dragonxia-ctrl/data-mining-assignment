# -*- coding: utf-8 -*-
"""独立参考实现：只依赖 math，不导入项目公式卡/求值器。

评测集的期望值全部由本文件计算，避免“用被测系统生成期望值”的循环验证。
"""
from __future__ import annotations

import math


def ev100(N, t):
    return math.log2(N ** 2 / t)


def ev_iso(EV100, ISO):
    return EV100 + math.log2(ISO / 100)


def ev_luminance(EV100, K=12.5):
    return 2 ** EV100 * K / 100


def equiv_exposure(t1, N1, ISO1, N2, ISO2):
    return t1 * (N2 / N1) ** 2 * (ISO1 / ISO2)


def sunny16(ISO):
    return 1 / ISO


def exposure_compensation(t_base, EC):
    return t_base * 2 ** EC


def nd_stops(factor):
    return math.log2(factor)


def nd_density_stops(OD):
    return OD / math.log10(2)


def nd_time(t_base, factor):
    return t_base * factor


def flash_guide(GN, d):
    return GN / d


def gn_iso(GN1, ISO1, ISO2):
    return GN1 * math.sqrt(ISO2 / ISO1)


def inverse_square(E1, d1, d2):
    return E1 * (d1 / d2) ** 2


def hyperfocal(f, N, c):
    return f ** 2 / (N * c) + f


def dof_near(s, H, f):
    return s * (H - f) / (H + s - 2 * f)


def dof_far(s, H, f):
    return s * (H - f) / (H - s)


def dof_total(s, H, f):
    return dof_far(s, H, f) - dof_near(s, H, f)


def macro_aperture(N, m):
    return N * (1 + m)


def airy_disk(lambda_um, N):
    return 2.44 * lambda_um * N


# 反解参考
def inverse_hyperfocal_f(H, N, c):
    # f²/(Nc)+f-H=0 -> f = (-1 + sqrt(1+4H/(Nc))) * Nc / 2
    a = 1 / (N * c)
    return (-1 + math.sqrt(1 + 4 * H * a)) / (2 * a)


def inverse_dof_total_s(DOF, f, N, c):
    H = hyperfocal(f, N, c)
    # 解 2s(H-f)(s-f) = DOF (H-s)(H+s-2f)
    # 化简为二次：A s² + B s + C = 0
    A = 2 * (H - f) + DOF
    B = -2 * f * (H - f + DOF)
    C = -DOF * H * (H - 2 * f)
    disc = B ** 2 - 4 * A * C
    if disc < 0:
        return float("nan")
    roots = [(-B + math.sqrt(disc)) / (2 * A), (-B - math.sqrt(disc)) / (2 * A)]
    # 选择 s < H 且 s > f 的正根
    valid = [r for r in roots if f < r < H]
    return min(valid) if valid else roots[0]


def inverse_nd_factor(stops):
    return 2 ** stops


def inverse_ec(t_new, t_base):
    return math.log2(t_new / t_base)


def inverse_gn_iso2(GN2, GN1, ISO1):
    return ISO1 * (GN2 / GN1) ** 2


def inverse_fov_f(FOV_deg, W):
    return W / (2 * math.tan(math.radians(FOV_deg) / 2))


def inverse_ev100_t(EV100, N):
    return N ** 2 / 2 ** EV100
