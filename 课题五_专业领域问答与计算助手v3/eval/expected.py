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


def nd_stacked(stops1, stops2):
    return stops1 + stops2


def nd_stacked_factor(factor1, factor2):
    return math.log2(factor1 * factor2)


def flash_guide(GN, d):
    return GN / d


def gn_iso(GN1, ISO1, ISO2):
    return GN1 * math.sqrt(ISO2 / ISO1)


def flash_power(GN1, P1, P2):
    return GN1 * math.sqrt(P2 / P1)


def inverse_square(E1, d1, d2):
    return E1 * (d1 / d2) ** 2


def camera_shake(f, crop):
    return 1 / (f * crop)


def astro_500(f, crop):
    return 500 / (f * crop)


def hyperfocal(f, N, c):
    return f ** 2 / (N * c) + f


def dof_near(s, H, f):
    return s * (H - f) / (H + s - 2 * f)


def dof_far(s, H, f):
    return s * (H - f) / (H - s)


def dof_total(s, H, f):
    return dof_far(s, H, f) - dof_near(s, H, f)


def coc_diagonal(d_sensor):
    return d_sensor / 1500


def magnification(f, s):
    return f / (s - f)


def macro_dof(N, c, m):
    return 2 * N * c * (1 + m) / m ** 2


def macro_aperture(N, m):
    return N * (1 + m)


def bellows_factor(m):
    return (1 + m) ** 2


def fov(W, f):
    return 2 * math.atan(W / (2 * f)) * 180 / math.pi


def crop_focal(f, crop):
    return f * crop


def crop_aperture(N, crop):
    return N * crop


def airy_disk(lambda_um, N):
    return 2.44 * lambda_um * N


def diffraction_limit(c, lambda_um):
    return c / (2.44 * lambda_um * 0.001)


def ev_difference(EV1, EV2):
    return EV2 - EV1


# 反解参考
def inverse_hyperfocal_N(H, f, c):
    return f ** 2 / (c * (H - f))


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


def inverse_dof_near_s(Dn, f, N, c):
    H = hyperfocal(f, N, c)
    # Dn(H+s-2f)=s(H-f) -> s(Dn-(H-f)) = Dn(2f-H)
    denom = Dn - (H - f)
    return Dn * (2 * f - H) / denom


def inverse_nd_factor(stops):
    return 2 ** stops


def inverse_nd_od(stops):
    return stops * math.log10(2)


def inverse_ec(t_new, t_base):
    return math.log2(t_new / t_base)


def inverse_equiv_iso2(t2, t1, N1, ISO1, N2):
    return ISO1 * (t2 / t1) * (N1 / N2) ** 2


def inverse_gn_iso2(GN2, GN1, ISO1):
    return ISO1 * (GN2 / GN1) ** 2


def inverse_flash_power2(GN2, GN1, P1):
    return P1 * (GN2 / GN1) ** 2


def inverse_inverse_square_d2(E2, E1, d1):
    return d1 * math.sqrt(E1 / E2)


def inverse_camera_shake_crop(t_min, f):
    return 1 / (t_min * f)


def inverse_crop_focal(f_eq, f):
    return f_eq / f


def inverse_crop_aperture(N_eq, N):
    return N_eq / N


def inverse_fov_f(FOV_deg, W):
    return W / (2 * math.tan(math.radians(FOV_deg) / 2))


def inverse_airy_lambda(d_Airy, N):
    return d_Airy / (2.44 * N)


def inverse_diffraction_lambda(N_limit, c):
    return c / (2.44 * N_limit * 0.001)


def inverse_ev2(delta_EV, EV1):
    return EV1 + delta_EV


def inverse_macro_aperture_N(N_eff, m):
    return N_eff / (1 + m)


def inverse_bellows_m(factor):
    return math.sqrt(factor) - 1


def inverse_macro_dof_m(DOF, N, c):
    # DOF*m² = 2Nc(1+m) -> DOF*m² - 2Nc*m - 2Nc = 0
    k = 2 * N * c
    return (k + math.sqrt(k ** 2 + 4 * k * DOF)) / (2 * DOF)


def inverse_ev100_t(EV100, N):
    return N ** 2 / 2 ** EV100


def inverse_ev_iso_ISO(EV_ISO, EV100):
    return 100 * 2 ** (EV_ISO - EV100)
