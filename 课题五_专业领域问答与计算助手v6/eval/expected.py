# -*- coding: utf-8 -*-
"""独立参考实现：只依赖 math，不导入项目公式卡/求值器。

评测集的期望值全部由本文件计算，避免“用被测系统生成期望值”的循环验证。
每个函数对应一张公式卡或一个反解/链式推导；变量含义与公式卡一致。
"""
from __future__ import annotations

import math


# ----------------------------------------------------------------------
# 曝光
# ----------------------------------------------------------------------
def ev100(N, t):
    """EV100 = log2(N² / t)。"""
    return math.log2(N ** 2 / t)


def ev_iso(EV100, ISO):
    """EV_ISO = EV100 + log2(ISO/100)。"""
    return EV100 + math.log2(ISO / 100)


def ev_luminance(EV100, K=12.5):
    """场景亮度 L = 2^EV100 × K / 100。"""
    return 2 ** EV100 * K / 100


def equiv_exposure(t1, N1, ISO1, N2, ISO2):
    """等效曝光时间 t2 = t1 × (N2/N1)² × (ISO1/ISO2)。"""
    return t1 * (N2 / N1) ** 2 * (ISO1 / ISO2)


def sunny16(ISO):
    """阳光十六：t = 1/ISO。"""
    return 1 / ISO


def exposure_compensation(t_base, EC):
    """曝光补偿：t_new = t_base × 2^EC。"""
    return t_base * 2 ** EC


# ----------------------------------------------------------------------
# ND 滤镜
# ----------------------------------------------------------------------
def nd_stops(factor):
    """ND 倍率 -> 档位：stops = log2(factor)。"""
    return math.log2(factor)


def nd_density_stops(OD):
    """光学密度 -> 档位：stops = OD / log10(2)。"""
    return OD / math.log10(2)


def nd_time(t_base, factor):
    """ND 后快门：t_new = t_base × factor。"""
    return t_base * factor


# ----------------------------------------------------------------------
# 闪光
# ----------------------------------------------------------------------
def flash_guide(GN, d):
    """闪光指数：N = GN / d。"""
    return GN / d


def gn_iso(GN1, ISO1, ISO2):
    """闪光指数 ISO 换算：GN2 = GN1 × sqrt(ISO2/ISO1)。"""
    return GN1 * math.sqrt(ISO2 / ISO1)


def inverse_square(E1, d1, d2):
    """平方反比：E2 = E1 × (d1/d2)²。"""
    return E1 * (d1 / d2) ** 2


# ----------------------------------------------------------------------
# 景深
# ----------------------------------------------------------------------
def hyperfocal(f, N, c):
    """超焦距：H = f²/(N×c) + f。"""
    return f ** 2 / (N * c) + f


def dof_near(s, H, f):
    """景深近界：Dn = s(H−f)/(H+s−2f)。"""
    return s * (H - f) / (H + s - 2 * f)


def dof_far(s, H, f):
    """景深远界：Df = s(H−f)/(H−s)。"""
    return s * (H - f) / (H - s)


def dof_total(s, H, f):
    """景深总深：DOF = Df − Dn。"""
    return dof_far(s, H, f) - dof_near(s, H, f)


# ----------------------------------------------------------------------
# 微距/衍射
# ----------------------------------------------------------------------
def macro_aperture(N, m):
    """微距有效光圈：N_eff = N(1+m)。"""
    return N * (1 + m)


def airy_disk(lambda_um, N):
    """艾里斑直径：d_Airy = 2.44 λ N。"""
    return 2.44 * lambda_um * N


# ----------------------------------------------------------------------
# 反解参考
# ----------------------------------------------------------------------
def inverse_hyperfocal_f(H, N, c):
    """由 H、N、c 反解焦距 f。

    解 f²/(Nc) + f − H = 0，取正根：
    f = (−1 + sqrt(1 + 4H/(Nc))) × Nc / 2
    """
    a = 1 / (N * c)
    return (-1 + math.sqrt(1 + 4 * H * a)) / (2 * a)


def inverse_dof_total_s(DOF, f, N, c):
    """由 DOF、f、N、c 反解对焦距离 s（二次方程取有效根）。"""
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
    """档位 -> 倍率：factor = 2^stops。"""
    return 2 ** stops


def inverse_ec(t_new, t_base):
    """由新旧快门反解曝光补偿：EC = log2(t_new/t_base)。"""
    return math.log2(t_new / t_base)


def inverse_gn_iso2(GN2, GN1, ISO1):
    """由新旧 GN 反解 ISO2：ISO2 = ISO1 × (GN2/GN1)²。"""
    return ISO1 * (GN2 / GN1) ** 2


def inverse_fov_f(FOV_deg, W):
    """由水平视场角反解焦距：f = W / (2 tan(FOV/2))。"""
    return W / (2 * math.tan(math.radians(FOV_deg) / 2))


def inverse_ev100_t(EV100, N):
    """由 EV100 与光圈反解快门：t = N² / 2^EV100。"""
    return N ** 2 / 2 ** EV100
