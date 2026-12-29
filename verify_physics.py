"""
verify_physics.py
Standalone Mathematical Physics Verification Suite:
Semiclassical Confinement-Tilted Multiplicity Scaling, Harmonic Restoration,
and Agmon Tunneling Localization in Variable-Coefficient Multi-Well Sturm-Liouville Operators.

Author: Jason Matthew Bolin (ORCID: 0009-0003-6792-0370)
Date: December 9, 2026
Scope: Completely independent of Riemann Hypothesis claims.

Benchmarks executed via symmetric finite-volume divergence-form discretization
(scipy.linalg.eigh_tridiagonal):
  1. Confinement-tilted zero-point scaling exponent alpha(m) = (4m - 3) / (4m - 2)
     and exact leading prefactor omega_0(m, gamma_0, c_m) for m = 1, 2, 3, 4
     under non-constant metric w(t) = 1 + 0.25 * cos(t) up to lambda = 10^8.
  2. Harmonic ladder restoration ratios (E_1 - V(x_*))/(E_0 - V(x_*)) -> 3 and
     (E_2 - V(x_*))/(E_0 - V(x_*)) -> 5 for m = 2, 3, 4, contrasted against both
     pure anharmonic oscillators (no trap) and centered-trap (gamma_0 = 0) critical
     marginality at m_c = 2.
  3. Universal dimensionless crossover sweep for m = 2 as a function of
     eta = |gamma_0| * c_2^(-1/3) * lambda_eff^(1/2), including cubic-softening
     undershoot around eta ~ 2..5 before harmonic restoration as eta -> infinity.
  4. Symmetric double-well Agmon tunneling localization for
     H(lambda) = -d/dt[(lambda w(t))^-2 d/dt] + lambda w(t) (t^2 - 0.25)^2 + t^2
     with w(t) = 1 + 0.2 * cos(t) across lambda in [8, 20], confirming
     differential WKB slope -d ln(E_1 - E_0) / d(lambda^(3/2)) -> d_Agmon.
"""

import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq


def solve_sl_1d(t_grid: np.ndarray, lam: float, w_func, z_func, n_eigs: int = 4, include_trap: bool = True):
    """
    Symmetric finite-volume discretization of the divergence-form Sturm-Liouville operator:
      H(lam) u = -d/dt [ (lam * w(t))^(-2) du/dt ] + lam * w(t) * Z(t)^2 * u (+ t^2 * u)
    with Dirichlet boundary conditions at grid endpoints.
    """
    h = t_grid[1] - t_grid[0]
    t_int = t_grid[1:-1]
    t_mid = 0.5 * (t_grid[:-1] + t_grid[1:])
    a_mid = 1.0 / ((lam * w_func(t_mid)) ** 2)
    inv_h2 = 1.0 / (h * h)
    V_int = lam * w_func(t_int) * (z_func(t_int) ** 2) + ((t_int ** 2) if include_trap else 0.0)
    diag = (a_mid[:-1] + a_mid[1:]) * inv_h2 + V_int
    off = -a_mid[1:-1] * inv_h2
    return eigh_tridiagonal(diag, off, select="i", select_range=(0, n_eigs - 1), eigvals_only=True)


def exact_shifted_minimum(lam: float, m: int, gamma0: float, c_m: float, w_func, dw_func):
    """Find exact classical minimum x_* of V(x) = lam * w(gamma0+x) * (c_m * x^m)^2 + (gamma0 + x)^2."""
    w0 = w_func(gamma0)
    lam_eff = lam * w0
    if abs(gamma0) < 1e-15:
        return 0.0, 0.0

    def dV(x):
        t = gamma0 + x
        wt = w_func(t)
        dwt = dw_func(t)
        return (
            lam * dwt * (c_m ** 2) * (x ** (2 * m))
            + 2.0 * m * lam * wt * (c_m ** 2) * (x ** (2 * m - 1))
            + 2.0 * t
        )

    x_asymp = -((gamma0 / (m * (c_m ** 2) * lam_eff)) ** (1.0 / (2 * m - 1)))
    lo = 2.5 * x_asymp if x_asymp < 0 else -1e-6
    hi = 0.0 if x_asymp < 0 else 2.5 * x_asymp
    x_star = brentq(dV, lo, hi, xtol=1e-15, rtol=1e-15)
    t_star = gamma0 + x_star
    V_star = lam * w_func(t_star) * ((c_m * (x_star ** m)) ** 2) + (t_star ** 2)
    return x_star, V_star


def harmonic_scale_and_prefactor(lam: float, m: int, gamma0: float, c_m: float, w0: float):
    lam_eff = lam * w0
    alpha = (4 * m - 3) / (4 * m - 2)
    omega0 = math.sqrt(2 * m - 1) * ((m * (c_m ** 2) * (abs(gamma0) ** (2 * m - 2))) ** (1.0 / (4 * m - 2)))
    E_zpe_asymp = omega0 * (lam_eff ** (-alpha))
    vpp = 2.0 * (2 * m - 1) * ((m * (c_m ** 2) * (abs(gamma0) ** (2 * m - 2)) * lam_eff) ** (1.0 / (2 * m - 1)))
    ell_star = 1.0 / math.sqrt(lam_eff * math.sqrt(0.5 * vpp))
    return alpha, omega0, E_zpe_asymp, ell_star


def run_benchmark_1_and_2():
    print("=== BENCHMARKS 1 & 2: MULTIPLICITY SCALING alpha(m) = (4m-3)/(4m-2) & HARMONIC RESTORATION ===")
    gamma0 = 3.0
    c_m = 1.0
    w_func = lambda t: 1.0 + 0.25 * np.cos(t)
    dw_func = lambda t: -0.25 * np.sin(t)
    w0 = float(w_func(gamma0))

    lambdas = [1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8]
    b1_results = {}
    b2_results = {}

    for m in [1, 2, 3, 4]:
        alpha_exact = (4 * m - 3) / (4 * m - 2)
        z_func = lambda t, mm=m: c_m * ((t - gamma0) ** mm)
        zpe_list = []
        ratio_pref_list = []
        ladder_10 = []
        ladder_20 = []

        for lam in lambdas:
            x_star, V_star = exact_shifted_minimum(lam, m, gamma0, c_m, w_func, dw_func)
            _, omega0, E_asymp, ell_star = harmonic_scale_and_prefactor(lam, m, gamma0, c_m, w0)
            half_win = 14.0 * ell_star
            t_grid = np.linspace(gamma0 + x_star - half_win, gamma0 + x_star + half_win, 4001)
            evals = solve_sl_1d(t_grid, lam, w_func, z_func, n_eigs=3, include_trap=True)
            e0 = float(evals[0] - V_star)
            e1 = float(evals[1] - V_star)
            e2 = float(evals[2] - V_star)
            zpe_list.append(e0)
            ratio_pref_list.append(e0 / E_asymp)
            ladder_10.append(e1 / e0)
            ladder_20.append(e2 / e0)

        alpha_num = -math.log(zpe_list[-1] / zpe_list[-2]) / math.log(lambdas[-1] / lambdas[-2])
        alpha_err = abs(alpha_num - alpha_exact)

        # Pure anharmonic reference (no background +t^2 trap): -d^2/dy^2 + y^(2m)
        lam_ref = 1.0e4
        z_pure = lambda t, mm=m: c_m * (t ** mm)
        ell_pure = lam_ref ** (-3.0 / (2 * m + 2))
        t_p = np.linspace(-10.0 * ell_pure, 10.0 * ell_pure, 4001)
        ev_p = solve_sl_1d(t_p, lam_ref, lambda t: np.ones_like(t), z_pure, n_eigs=3, include_trap=False)
        pure_r10 = float(ev_p[1] / ev_p[0])
        pure_r20 = float(ev_p[2] / ev_p[0])

        # Centered-trap reference (gamma_0 = 0, with +t^2 trap) to exhibit critical marginality at m_c = 2
        ell_ctr = lam_ref ** (-0.5) if m >= 2 else ell_pure
        t_c = np.linspace(-10.0 * ell_ctr, 10.0 * ell_ctr, 4001)
        ev_c = solve_sl_1d(t_c, lam_ref, lambda t: np.ones_like(t), z_pure, n_eigs=3, include_trap=True)
        ctr_r10 = float(ev_c[1] / ev_c[0])

        # Exact leading O(x_*) drift correction from Theorem 3.1 (metric gradient + trap curvature, sigma = 0):
        kap = float(dw_func(gamma0)) / w0
        c_drift = -((4 * m * m - 4 * m - 1) / (2.0 * m * (2 * m - 1))) * kap + (2 * m - 3) / (2.0 * (2 * m - 1) * gamma0)
        x_star_last, _ = exact_shifted_minimum(lambdas[-1], m, gamma0, c_m, w_func, dw_func)
        pred_drift_ratio = 1.0 + c_drift * x_star_last
        drift_residual = abs(ratio_pref_list[-1] - pred_drift_ratio)

        b1_results[f"m={m}"] = {
            "alpha_exact": round(alpha_exact, 8),
            "alpha_numerical_1e7_to_1e8": round(alpha_num, 8),
            "alpha_abs_error": float(f"{alpha_err:.3e}"),
            "prefactor_ratio_at_1e8": round(ratio_pref_list[-1], 6),
            "predicted_drift_ratio_at_1e8": round(pred_drift_ratio, 6),
            "drift_residual_at_1e8": float(f"{drift_residual:.3e}"),
            "zpe_at_1e8": float(f"{zpe_list[-1]:.6e}"),
        }
        b2_results[f"m={m}"] = {
            "pure_anharmonic_E1_over_E0": round(pure_r10, 5),
            "pure_anharmonic_E2_over_E0": round(pure_r20, 5),
            "centered_trap_gamma0_E1_over_E0": round(ctr_r10, 5),
            "tilted_E1_over_E0_at_1e8": round(ladder_10[-1], 6),
            "harmonic_target_E1_over_E0": 3.0,
            "tilted_E2_over_E0_at_1e8": round(ladder_20[-1], 6),
            "harmonic_target_E2_over_E0": 5.0,
        }
        print(
            f"  m={m} | alpha exact={alpha_exact:.6f} num={alpha_num:.6f} (err={alpha_err:.2e}) | "
            f"E0/E_asymp={ratio_pref_list[-1]:.6f} | pure E1/E0={pure_r10:.3f} (ctr={ctr_r10:.3f}) -> "
            f"tilted {ladder_10[-1]:.5f} (3.0) | E2/E0: {pure_r20:.3f} -> {ladder_20[-1]:.5f} (5.0)"
        )

    return b1_results, b2_results


def run_benchmark_3_crossover():
    print("\n=== BENCHMARK 3: UNIVERSAL CROSSOVER SWEEP (m = 2, UNTILITED alpha=1.0 -> TILTED alpha=5/6) ===")
    m = 2
    c_m = 1.0
    lam = 1.0e5
    w_const = lambda t: np.ones_like(t)
    dw_zero = lambda t: np.zeros_like(t)
    etas = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 15.0, 50.0, 200.0]
    crossover = []
    for eta in etas:
        g0 = eta / math.sqrt(lam)
        z_func = lambda t, g=g0: c_m * ((t - g) ** 2)
        lam_lo = lam * 0.9
        lam_hi = lam * 1.1

        zpes = []
        r10_mid = None
        for idx, ll in enumerate([lam_lo, lam, lam_hi]):
            x_star, V_star = exact_shifted_minimum(ll, m, g0, c_m, w_const, dw_zero)
            ell_0 = ll ** (-0.5)
            if eta > 2.0:
                _, _, _, ell_s = harmonic_scale_and_prefactor(ll, m, g0, c_m, 1.0)
                half_win = 14.0 * max(ell_s, 0.25 * ell_0)
            else:
                half_win = 12.0 * ell_0
            t_grid = np.linspace(g0 + x_star - half_win, g0 + x_star + half_win, 3001)
            ev = solve_sl_1d(t_grid, ll, w_const, z_func, n_eigs=2, include_trap=True)
            zpes.append(float(ev[0] - V_star))
            if idx == 1:
                r10_mid = float((ev[1] - V_star) / (ev[0] - V_star))

        alpha_eff = -math.log(zpes[2] / zpes[0]) / math.log(lam_hi / lam_lo)
        crossover.append(
            {
                "eta": eta,
                "gamma0": float(f"{g0:.6e}"),
                "alpha_effective": round(alpha_eff, 6),
                "E1_over_E0": round(r10_mid, 5),
            }
        )
        print(f"  eta = {eta:6.2f} | gamma0 = {g0:.4e} | alpha_eff = {alpha_eff:.6f} | E1/E0 = {r10_mid:.5f}")
    return crossover


def solve_double_well_herring(lam: float, w_func, z_func, N_half: int = 4000, L: float = 1.6):
    """
    Exact discrete Green / Herring half-line finite-volume identity on [0, L]:
      H_odd - H_even = diag(2 * a(0) / h^2, 0, ..., 0),
    so (mu_1 - mu_0) * (u_even . u_odd) = (2 * a(0) / h^2) * u_even[0] * u_odd[0] EXACTLY.
    Eliminates IEEE-754 float64 eigenvalue-subtraction cancellation down to ~10^(-45).
    """
    h = L / N_half
    t_c = (np.arange(N_half) + 0.5) * h
    t_face = np.arange(N_half + 1) * h
    a_face = 1.0 / ((lam * w_func(t_face)) ** 2)
    V_c = lam * w_func(t_c) * (z_func(t_c) ** 2) + (t_c ** 2)
    inv_h2 = 1.0 / (h * h)
    off = -a_face[1:-1] * inv_h2
    diag_base = (a_face[:-1] + a_face[1:]) * inv_h2 + V_c
    diag_base[-1] += a_face[-1] * inv_h2
    diag_even = diag_base.copy()
    diag_even[0] -= a_face[0] * inv_h2
    diag_odd = diag_base.copy()
    diag_odd[0] += a_face[0] * inv_h2
    ev_e, vec_e = eigh_tridiagonal(diag_even, off, select="i", select_range=(0, 0))
    ev_o, vec_o = eigh_tridiagonal(diag_odd, off, select="i", select_range=(0, 0))
    ue = vec_e[:, 0]
    uo = vec_o[:, 0]
    if np.dot(ue, uo) < 0.0:
        uo = -uo
    split_herring = float((2.0 * a_face[0] * inv_h2 * ue[0] * uo[0]) / np.dot(ue, uo))
    return float(ev_e[0]), float(ev_o[0]), split_herring


def run_benchmark_4_agmon():
    print("\n=== BENCHMARK 4: SYMMETRIC DOUBLE-WELL AGMON TUNNELING (EXACT DISCRETE HERRING IDENTITY, lambda = 8..60) ===")
    a_well = 0.5
    w_func = lambda t: 1.0 + 0.2 * np.cos(t)
    z_func = lambda t: (t ** 2) - (a_well ** 2)

    # Exact Agmon distance d_Agmon = int_{-a}^{a} w(t)^(3/2) * |t^2 - a^2| dt
    t_quad = np.linspace(-a_well, a_well, 40001)
    integrand = (w_func(t_quad) ** 1.5) * np.abs(z_func(t_quad))
    d_agmon_exact = float(np.trapezoid(integrand, t_quad))

    lambdas = [8.0, 12.0, 16.0, 20.0, 24.0, 32.0, 40.0, 50.0, 60.0]
    agmon_rows = []
    for lam in lambdas:
        e0, e1, split = solve_double_well_herring(lam, w_func, z_func, N_half=4000, L=1.6)
        lam_32 = lam ** 1.5
        # Exact finite-lambda WKB barrier action S_WKB(lam) = int_{V > E0} lam*w(t)*sqrt(V(t) - E0) dt
        v_quad = lam * w_func(t_quad) * (z_func(t_quad) ** 2) + (t_quad ** 2)
        mask = v_quad > e0
        s_wkb = float(np.trapezoid(lam * w_func(t_quad[mask]) * np.sqrt(v_quad[mask] - e0), t_quad[mask]))
        agmon_rows.append(
            {
                "lambda": lam,
                "lambda_pow_3_2": round(lam_32, 4),
                "E0": round(e0, 8),
                "E1": round(e1, 8),
                "tunnel_splitting": float(f"{split:.6e}"),
                "neg_log_split_over_lam_3_2": round(-math.log(split) / lam_32, 6),
                "exact_wkb_action_S": round(s_wkb, 6),
                "neg_log_split_over_S_wkb": round(-math.log(split) / s_wkb, 6),
            }
        )
        print(
            f"  lam={lam:4.1f} (lam^3/2={lam_32:6.2f}) | split={split:.4e} | "
            f"-ln(split)/lam^(3/2)={-math.log(split)/lam_32:.5f} | S_wkb={s_wkb:.4f}"
        )

    # Differential slopes across highest two lambdas (50 -> 60, zero float64 cancellation!)
    s1, s2 = agmon_rows[-2]["tunnel_splitting"], agmon_rows[-1]["tunnel_splitting"]
    x1, x2 = agmon_rows[-2]["lambda_pow_3_2"], agmon_rows[-1]["lambda_pow_3_2"]
    w1, w2 = agmon_rows[-2]["exact_wkb_action_S"], agmon_rows[-1]["exact_wkb_action_S"]
    slope_agmon = -(math.log(s2) - math.log(s1)) / (x2 - x1)
    slope_wkb = -(math.log(s2) - math.log(s1)) / (w2 - w1)
    rel_err_agmon = abs(slope_agmon - d_agmon_exact) / d_agmon_exact
    rel_err_wkb = abs(slope_wkb - 1.0)
    print(f"  Exact Agmon integral d_Agmon   = {d_agmon_exact:.6f}")
    print(f"  Differential d_Agmon slope     = {slope_agmon:.6f} (rel err = {rel_err_agmon:.2%})")
    print(f"  Differential S_WKB ratio slope = {slope_wkb:.6f} (target 1.000, rel err = {rel_err_wkb:.2%})")

    return {
        "well_location_a": a_well,
        "method": "Exact discrete Green/Herring half-line boundary-flux identity (N_half=4000, zero subtraction cancellation)",
        "d_agmon_exact": round(d_agmon_exact, 8),
        "differential_agmon_slope": round(slope_agmon, 6),
        "agmon_relative_error": round(rel_err_agmon, 5),
        "differential_wkb_ratio": round(slope_wkb, 6),
        "wkb_relative_error": round(rel_err_wkb, 5),
        "rows": agmon_rows,
    }


def main():
    t0 = time.time()
    b1, b2 = run_benchmark_1_and_2()
    b3 = run_benchmark_3_crossover()
    b4 = run_benchmark_4_agmon()

    # Verify exact Rayleigh-Schrodinger cubic-softening asymptote at eta = 200 (kappa = 1 normalized AND non-unit w0=1.95, c2=2.3!):
    # E_1/E_0 = 3 - (29/36)*sqrt(2/3)/eta + O_kappa(eta^-5/3)
    rs_coeff = (29.0 / 36.0) * math.sqrt(2.0 / 3.0)
    rs_pred_200 = 3.0 - rs_coeff / 200.0
    rs_obs_200 = b3[-1]["E1_over_E0"]
    rs_err_200 = abs(rs_obs_200 - rs_pred_200)
    print(f"\n  Rayleigh-Schrodinger check (kappa=1, eta=200): theory={rs_pred_200:.5f} vs num={rs_obs_200:.5f} (err={rs_err_200:.2e})")

    # Non-unit general-parameter check: w(t) = 1.7 + 0.25*cos(t) (w0 = 1.95), c2 = 2.3 (kappa = 2.3^(-4/3) = 0.3294)
    w_gen = lambda t: 1.7 + 0.25 * np.cos(t)
    dw_gen = lambda t: -0.25 * np.sin(t)
    w0_gen = float(w_gen(0.0))
    c2_gen = 2.3
    lam_gen = 1.0e6
    eta_gen = 200.0
    g0_gen = eta_gen * c2_gen / math.sqrt(lam_gen * w0_gen)
    x_s_g, V_s_g = exact_shifted_minimum(lam_gen, 2, g0_gen, c2_gen, w_gen, dw_gen)
    _, _, _, ell_g = harmonic_scale_and_prefactor(lam_gen, 2, g0_gen, c2_gen, w0_gen)
    t_g = np.linspace(g0_gen + x_s_g - 14.0 * ell_g, g0_gen + x_s_g + 14.0 * ell_g, 4001)
    ev_g = solve_sl_1d(t_g, lam_gen, w_gen, lambda t: c2_gen * ((t - g0_gen) ** 2), n_eigs=3, include_trap=True)
    r10_gen = float((ev_g[1] - V_s_g) / (ev_g[0] - V_s_g))
    r20_gen = float((ev_g[2] - V_s_g) / (ev_g[0] - V_s_g))
    rs_err_gen = abs(r10_gen - rs_pred_200)
    rs2_coeff = (25.0 / 9.0) * math.sqrt(2.0 / 3.0)
    rs2_pred_200 = 5.0 - rs2_coeff / 200.0
    rs2_err_gen = abs(r20_gen - rs2_pred_200)
    print(f"  General-parameter check (w0={w0_gen:.2f}, c2={c2_gen}, kappa={c2_gen**(-4/3):.4f}, eta=200): E1/E0={r10_gen:.5f} vs {rs_pred_200:.5f} (err={rs_err_gen:.2e}) | E2/E0={r20_gen:.5f} vs {rs2_pred_200:.5f} (err={rs2_err_gen:.2e})")

    # Nonzero subleading Z^(m+1) (sigma = 0.4) drift verification across m = 1..4
    print("\n=== BENCHMARK 1B: NONZERO SUBLEADING Z^(m+1) DRIFT VERIFICATION (sigma = 0.4, lambda = 10^8) ===")
    gamma0_sig = 3.0
    c_m_sig = 1.3
    sigma_val = 0.4
    w_sig = lambda t: 1.2 + 0.3 * np.cos(t)
    dw_sig = lambda t: -0.3 * np.sin(t)
    w0_sig = float(w_sig(gamma0_sig))
    kap_sig = float(dw_sig(gamma0_sig)) / w0_sig
    lam_sig = 1.0e8
    b1_sigma_results = {}
    for m in [1, 2, 3, 4]:
        z_sig = lambda t, mm=m: c_m_sig * ((t - gamma0_sig) ** mm) * (1.0 + sigma_val * (t - gamma0_sig))
        dz_sig = lambda t, mm=m: c_m_sig * (
            mm * ((t - gamma0_sig) ** (mm - 1)) * (1.0 + sigma_val * (t - gamma0_sig))
            + ((t - gamma0_sig) ** mm) * sigma_val
        )
        def dV_sig(x):
            t = gamma0_sig + x
            return lam_sig * dw_sig(t) * (z_sig(t) ** 2) + 2.0 * lam_sig * w_sig(t) * z_sig(t) * dz_sig(t) + 2.0 * t
        x_asymp_s = -((gamma0_sig / (m * (c_m_sig ** 2) * lam_sig * w0_sig)) ** (1.0 / (2 * m - 1)))
        x_star_s = brentq(dV_sig, 2.5 * x_asymp_s, 0.0, xtol=1e-15, rtol=1e-15)
        t_star_s = gamma0_sig + x_star_s
        V_star_s = lam_sig * w_sig(t_star_s) * (z_sig(t_star_s) ** 2) + (t_star_s ** 2)
        _, _, E_asymp_s, ell_s = harmonic_scale_and_prefactor(lam_sig, m, gamma0_sig, c_m_sig, w0_sig)
        t_grid_s = np.linspace(t_star_s - 14.0 * ell_s, t_star_s + 14.0 * ell_s, 4001)
        ev_s = solve_sl_1d(t_grid_s, lam_sig, w_sig, z_sig, n_eigs=2, include_trap=True)
        obs_r = float(ev_s[0] - V_star_s) / E_asymp_s
        c_drift_s = (
            -((4 * m * m - 4 * m - 1) / (2.0 * m * (2 * m - 1))) * kap_sig
            + ((2 * m + 1) / (1.0 * m * (2 * m - 1))) * sigma_val
            + (2 * m - 3) / (2.0 * (2 * m - 1) * gamma0_sig)
        )
        pred_r = 1.0 + c_drift_s * x_star_s
        res_s = abs(obs_r - pred_r)
        b1_sigma_results[f"m={m}"] = {
            "sigma": sigma_val,
            "x_star": float(f"{x_star_s:.6e}"),
            "observed_ratio": round(obs_r, 8),
            "predicted_drift_ratio": round(pred_r, 8),
            "drift_residual": float(f"{res_s:.3e}"),
        }
        print(f"  m={m} (sigma={sigma_val}) | obs={obs_r:.6f} | pred={pred_r:.6f} | residual={res_s:.2e}")

    ok_b1 = all(
        b1[f"m={m}"]["alpha_abs_error"] < 3.0e-3
        and b1[f"m={m}"]["drift_residual_at_1e8"] < 1.0e-3
        and b1_sigma_results[f"m={m}"]["drift_residual"] < 1.0e-3
        for m in [1, 2, 3, 4]
    )
    ok_b2 = all(abs(b2[f"m={m}"]["tilted_E1_over_E0_at_1e8"] - 3.0) < 1.0e-3 for m in [1, 2, 3, 4])
    ok_b3 = (
        abs(b3[0]["alpha_effective"] - 1.0) < 1.0e-3
        and abs(b3[-1]["alpha_effective"] - 5.0 / 6.0) < 3.0e-3
        and rs_err_200 < 1.0e-4
        and rs_err_gen < 1.0e-4
        and rs2_err_gen < 2.0e-4
    )
    ok_b4 = b4["agmon_relative_error"] < 0.025 and b4["wkb_relative_error"] < 0.01

    this_file = Path(__file__).resolve()
    out = {
        "suite": "Confinement-Tilted Multiplicity Scaling — Standalone Mathematical Physics Verification",
        "author": "Jason Matthew Bolin (ORCID: 0009-0003-6792-0370)",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy_version": np.__version__,
        },
        "provenance_sha256": {
            "verify_physics.py": hashlib.sha256(this_file.read_bytes()).hexdigest(),
        },
        "elapsed_seconds": round(time.time() - t0, 3),
        "benchmark_1_multiplicity_exponents": b1,
        "benchmark_1b_nonzero_sigma_drift": b1_sigma_results,
        "benchmark_2_harmonic_restoration": b2,
        "benchmark_3_universal_crossover_m2": b3,
        "benchmark_3_rayleigh_schrodinger_check": {
            "exact_coeff_29_over_36_sqrt_2_over_3": round(rs_coeff, 8),
            "predicted_E1_over_E0_at_eta_200": round(rs_pred_200, 6),
            "observed_E1_over_E0_at_eta_200_kappa1": rs_obs_200,
            "abs_error_kappa1": float(f"{rs_err_200:.3e}"),
            "general_case_w0_1p95_c2_2p3_kappa": round(c2_gen ** (-4.0 / 3.0), 6),
            "observed_E1_over_E0_at_eta_200_general": round(r10_gen, 6),
            "abs_error_general": float(f"{rs_err_gen:.3e}"),
            "exact_E2_over_E0_coeff_25_over_9_sqrt_2_over_3": round(rs2_coeff, 8),
            "predicted_E2_over_E0_at_eta_200": round(rs2_pred_200, 6),
            "observed_E2_over_E0_at_eta_200_general": round(r20_gen, 6),
            "abs_error_E2_over_E0_general": float(f"{rs2_err_gen:.3e}"),
        },
        "benchmark_4_agmon_tunneling": b4,
        "all_assertions_passed": bool(ok_b1 and ok_b2 and ok_b3 and ok_b4),
    }

    root = Path(__file__).resolve().parent
    out_path = root / "results" / "physics_verification_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved verification results to {out_path} in {out['elapsed_seconds']}s")
    print(f"ALL PHYSICS BENCHMARK ASSERTIONS PASSED: {out['all_assertions_passed']}")
    if not out["all_assertions_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
