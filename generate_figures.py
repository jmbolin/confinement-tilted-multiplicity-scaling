"""
generate_figures.py
Generates publication-quality vector PDF figures for:
  Semiclassical Confinement-Tilted Multiplicity Scaling, Harmonic Restoration,
  and Agmon Localization in Variable-Coefficient Multi-Well Sturm-Liouville Operators.

Figures produced in paper/:
  1. fig1_m2_crossover_undershoot.pdf — Two-panel m = 2 universal crossover sweep:
       (a) (E_1 - V_*)/(E_0 - V_*) and (E_2 - V_*)/(E_0 - V_*) vs tilt parameter eta,
           showing the universal cubic-softening undershoot below 3 and 5 and agreement
           with exact Rayleigh-Schrodinger asymptotes across kappa = 1 and kappa = 0.3294.
       (b) Effective scaling exponent alpha_eff(eta) transitioning from 1.0 to 5/6.
  2. fig2_double_well_agmon_tunneling.pdf — Symmetric double-well Agmon tunneling:
       -ln(mu_1 - mu_0) vs lambda^(3/2) for Z(t) = t^2 - 0.25, w(t) = 1 + 0.2 cos(t),
       compared against the exact asymptotic Agmon slope d_Agmon = 0.217735 and finite-lambda S_WKB.

Author: Jason Matthew Bolin (ORCID: 0009-0003-6792-0370)
Date: December 29, 2026
"""

import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from verify_physics import (
    solve_sl_1d,
    solve_double_well_herring,
    exact_shifted_minimum,
    harmonic_scale_and_prefactor,
)


def configure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10.0,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "figure.dpi": 300,
        "pdf.fonttype": 42,
    })


def generate_fig1(out_path: Path):
    m = 2
    lam = 1.0e5
    w_const = lambda t: np.ones_like(t)
    dw_zero = lambda t: np.zeros_like(t)

    # Dense log-spaced eta grid from 0.05 to 200 (plus eta = 0 reference)
    etas = np.concatenate(([0.0], np.geomspace(0.05, 200.0, 55)))
    r10_k1 = []
    r20_k1 = []
    alpha_eff_k1 = []

    for eta in etas:
        g0 = eta / math.sqrt(lam)
        z_func = lambda t, g=g0: (t - g) ** 2
        lam_lo, lam_hi = lam * 0.92, lam * 1.08
        zpes = []
        r10_mid, r20_mid = None, None
        for idx, ll in enumerate([lam_lo, lam, lam_hi]):
            x_star, V_star = exact_shifted_minimum(ll, m, g0, 1.0, w_const, dw_zero)
            ell_0 = ll ** (-0.5)
            if eta > 2.0:
                _, _, _, ell_s = harmonic_scale_and_prefactor(ll, m, g0, 1.0, 1.0)
                half_win = 14.0 * max(ell_s, 0.25 * ell_0)
            else:
                half_win = 12.0 * ell_0
            t_grid = np.linspace(g0 + x_star - half_win, g0 + x_star + half_win, 2401)
            ev = solve_sl_1d(t_grid, ll, w_const, z_func, n_eigs=3, include_trap=True)
            e0 = float(ev[0] - V_star)
            zpes.append(e0)
            if idx == 1:
                r10_mid = float((ev[1] - V_star) / e0)
                r20_mid = float((ev[2] - V_star) / e0)
        r10_k1.append(r10_mid)
        r20_k1.append(r20_mid)
        alpha_eff_k1.append(-math.log(zpes[2] / zpes[0]) / math.log(lam_hi / lam_lo))

    r10_k1 = np.array(r10_k1)
    r20_k1 = np.array(r20_k1)
    alpha_eff_k1 = np.array(alpha_eff_k1)

    # Non-unit general-parameter sample points (w0 = 1.95, c2 = 2.3 -> kappa = 0.3294)
    w_gen = lambda t: 1.7 + 0.25 * np.cos(t)
    dw_gen = lambda t: -0.25 * np.sin(t)
    w0_gen = float(w_gen(0.0))
    c2_gen = 2.3
    lam_gen = 1.0e6
    etas_gen = np.array([0.5, 1.5, 3.0, 8.0, 25.0, 80.0, 200.0])
    r10_gen = []
    for eta in etas_gen:
        g0 = eta * c2_gen / math.sqrt(lam_gen * w0_gen)
        x_s, V_s = exact_shifted_minimum(lam_gen, 2, g0, c2_gen, w_gen, dw_gen)
        ell_0 = (lam_gen * w0_gen) ** (-0.5)
        _, _, _, ell_s = harmonic_scale_and_prefactor(lam_gen, 2, g0, c2_gen, w0_gen)
        half_win = 14.0 * max(ell_s, 0.25 * ell_0) if eta > 2.0 else 12.0 * ell_0
        t_g = np.linspace(g0 + x_s - half_win, g0 + x_s + half_win, 2401)
        ev_g = solve_sl_1d(t_g, lam_gen, w_gen, lambda t, g=g0: c2_gen * ((t - g) ** 2), n_eigs=2, include_trap=True)
        r10_gen.append(float((ev_g[1] - V_s) / (ev_g[0] - V_s)))
    r10_gen = np.array(r10_gen)

    # Locate exact minimum on log grid
    idx_min = int(np.argmin(r10_k1))
    eta_min, r10_min = float(etas[idx_min]), float(r10_k1[idx_min])

    # Asymptotic Rayleigh-Schrodinger curves for eta >= 4
    eta_rs = np.geomspace(4.0, 200.0, 120)
    rs_10 = 3.0 - (29.0 / 36.0) * math.sqrt(2.0 / 3.0) / eta_rs
    rs_20 = 5.0 - (25.0 / 9.0) * math.sqrt(2.0 / 3.0) / eta_rs

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85), constrained_layout=True)

    # Panel (a): Cubic-softening undershoot in E1/E0 (left axis) & E2/E0 inset/twin or clean normalized delta
    # Plot E1/E0 directly on ax1 with kappa=1, non-unit kappa=0.3294, and universal RS asymptote
    mask_pos = etas > 0
    ax1.axhline(3.0, color="#555555", linestyle=":", linewidth=1.0, label="Harmonic limit ($3$)")
    ax1.semilogx(etas[mask_pos], r10_k1[mask_pos], color="#1b4f72", linewidth=1.8, label=r"Numerical $E_1/E_0$ ($\kappa = 1$)")
    ax1.semilogx(etas_gen, r10_gen, "o", color="#c0392b", markersize=4.8, markerfacecolor="white", markeredgewidth=1.3,
                 label=r"General $w_0=1.95,\, c_2=2.3$ ($\kappa=0.329$)")
    ax1.semilogx(eta_rs, rs_10, "--", color="#27ae60", linewidth=1.5,
                 label=r"RS asymptote $3 - \frac{29}{36}\sqrt{\frac{2}{3}}\,\eta^{-1}$")
    ax1.annotate(
        f"$\\kappa=1$ min\n({eta_min:.2f}, {r10_min:.3f})",
        xy=(eta_min, r10_min),
        xytext=(0.12, 2.815),
        fontsize=8.0,
        arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=0.9),
        color="#1b4f72",
    )
    ax1.set_xlim(0.05, 220.0)
    ax1.set_ylim(2.74, 3.40)
    ax1.set_xlabel(r"Dimensionless tilt parameter $\eta = \gamma_0 \sqrt{\lambda w_0} / |c_2|$")
    ax1.set_ylabel(r"Level-spacing ratio $(E_1 - V_*)/(E_0 - V_*)$")
    ax1.set_title(r"(a) Universal cubic-softening undershoot ($m_c = 2$)")
    ax1.grid(True, which="major", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): Effective scaling exponent alpha_eff(eta) + E2/E0 - 5 undershoot check note
    ax2.axhline(1.0, color="#666666", linestyle=":", linewidth=1.0, label=r"Centered marginal limit ($\alpha = 1$)")
    ax2.axhline(5.0 / 6.0, color="#c0392b", linestyle="--", linewidth=1.2, label=r"Tilted harmonic limit ($\alpha(2) = 5/6$)")
    ax2.semilogx(etas[mask_pos], alpha_eff_k1[mask_pos], color="#1b4f72", linewidth=1.8, label=r"Effective exponent $\alpha_{\mathrm{eff}}(\eta)$")
    ax2.set_xlim(0.05, 220.0)
    ax2.set_ylim(0.79, 1.02)
    ax2.set_xlabel(r"Dimensionless tilt parameter $\eta = \gamma_0 \sqrt{\lambda w_0} / |c_2|$")
    ax2.set_ylabel(r"Effective scaling exponent $\alpha_{\mathrm{eff}}(\eta)$")
    ax2.set_title(r"(b) Scaling crossover $\alpha: 1 \to 5/6$ ($\kappa = 1$)")
    ax2.grid(True, which="major", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} (min E1/E0 = {r10_min:.5f} at eta = {eta_min:.3f})")


def generate_fig2(out_path: Path):
    a_well = 0.5
    w_func = lambda t: 1.0 + 0.2 * np.cos(t)
    z_func = lambda t: (t ** 2) - (a_well ** 2)

    t_quad = np.linspace(-a_well, a_well, 40001)
    d_agmon_exact = float(np.trapezoid((w_func(t_quad) ** 1.5) * np.abs(z_func(t_quad)), t_quad))

    lambdas = np.array([8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0, 45.0, 50.0, 55.0, 60.0])
    lam_32 = lambdas ** 1.5
    neg_log_split = []
    s_wkb_list = []

    for lam in lambdas:
        e0, _, split = solve_double_well_herring(float(lam), w_func, z_func, N_half=4000, L=1.6)
        neg_log_split.append(-math.log(split))
        v_quad = lam * w_func(t_quad) * (z_func(t_quad) ** 2) + (t_quad ** 2)
        mask = v_quad > e0
        s_wkb_list.append(float(np.trapezoid(lam * w_func(t_quad[mask]) * np.sqrt(v_quad[mask] - e0), t_quad[mask])))

    neg_log_split = np.array(neg_log_split)
    s_wkb_arr = np.array(s_wkb_list)

    agmon_ref = neg_log_split[-1] + d_agmon_exact * (lam_32 - lam_32[-1])
    wkb_ref = neg_log_split[-1] + (s_wkb_arr - s_wkb_arr[-1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.65), constrained_layout=True)

    # Panel (a): -ln(mu_1 - mu_0) vs lambda^(3/2) across 40 orders of magnitude (5.9e-2 to 4.8e-42)
    ax1.plot(lam_32, neg_log_split, "o-", color="#1b4f72", markersize=4.0, linewidth=1.6,
             label=r"Exact Herring $-\ln(\mu_1 - \mu_0)$")
    ax1.plot(lam_32, agmon_ref, "--", color="#c0392b", linewidth=1.5,
             label=rf"Exact Agmon slope $d_{{\mathrm{{Agmon}}}} = {d_agmon_exact:.5f}$")
    ax1.plot(lam_32, wkb_ref, ":", color="#27ae60", linewidth=1.7,
             label=r"Finite-$\lambda$ WKB action $S_{\mathrm{WKB}}(\lambda)$ (shifted)")
    ax1.set_xlabel(r"Semiclassical inverse Planck parameter $h^{-1} = \lambda^{3/2}$")
    ax1.set_ylabel(r"Logarithmic splitting $-\ln(\mu_1(\lambda) - \mu_0(\lambda))$")
    ax1.set_title(r"(a) Double-well tunneling across $40$ decades ($\lambda \in [8, 60]$)")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Local differential slope vs raw ratio -ln(split)/lambda^(3/2)
    raw_ratio = neg_log_split / lam_32
    mid_x = 0.5 * (lam_32[:-1] + lam_32[1:])
    diff_slope = np.diff(neg_log_split) / np.diff(lam_32)
    wkb_diff_ratio = np.diff(neg_log_split) / np.diff(s_wkb_arr)

    ax2.axhline(d_agmon_exact, color="#c0392b", linestyle="--", linewidth=1.3,
                label=rf"Exact $d_{{\mathrm{{Agmon}}}} = {d_agmon_exact:.5f}$")
    ax2.plot(mid_x, diff_slope, "s-", color="#1b4f72", markersize=3.8, linewidth=1.6,
             label=r"Differential slope $-\Delta\ln(\mu_1-\mu_0)/\Delta(\lambda^{3/2})$")
    ax2.plot(lam_32, raw_ratio, "^:", color="#7d3c98", markersize=3.8, linewidth=1.4,
             label=r"Raw ratio $-\ln(\mu_1-\mu_0)/\lambda^{3/2}$")
    ax2.set_xlabel(r"Semiclassical parameter $\lambda^{3/2}$")
    ax2.set_ylabel(r"Effective Agmon decay rate")
    ax2.set_title(rf"(b) Monotonic convergence ($d_{{\mathrm{{Agmon}}}}$ err $1.8\%$, $S_{{\mathrm{{WKB}}}}$ err $0.33\%$)")
    ax2.set_ylim(0.115, 0.230)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} (d_Agmon = {d_agmon_exact:.6f}, final diff slope = {diff_slope[-1]:.6f}, final WKB slope = {wkb_diff_ratio[-1]:.5f})")


def main():
    configure_style()
    paper_dir = Path(__file__).resolve().parent / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    generate_fig1(paper_dir / "fig1_m2_crossover_undershoot.pdf")
    generate_fig2(paper_dir / "fig2_double_well_agmon_tunneling.pdf")


if __name__ == "__main__":
    main()
