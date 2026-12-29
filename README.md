# Semiclassical Confinement-Tilted Multiplicity Scaling, Harmonic Restoration, and Agmon Localization (v1.1.0 Audited Preprint)

- Author: Jason Matthew Bolin (ORCID: 0009-0003-6792-0370)
- Affiliation: JBOSI LLC, Independent Research Division, Stuart and Juno Beach, Florida
- Date: December 29, 2026 (v1.1.0 Audited Release)
- Scope: Standalone semiclassical mathematical physics preprint, completely decoupled from Riemann Hypothesis claims.

## Quick Start (One-Command Verification & Figure Generation)

- Install dependencies: `pip install -r requirements.txt` (`numpy >= 1.26.0`, `scipy >= 1.12.0`, `matplotlib >= 3.8.0`).
- Execute all spectral benchmarks (including nonzero subleading `Z^(m+1)` drift `C_drift`, exact Rayleigh-Schrodinger `E_1/E_0` and `E_2/E_0` cubic-softening checks across normalized and non-unit `(w_0, c_2)`, exact discrete Green/Herring 40-decade double-well Agmon tunneling across `lambda = 8..60`, and SHA-256 provenance export): `python verify_physics.py` (~0.16 seconds).
- Regenerate both publication vector PDF figures (`paper/fig1_m2_crossover_undershoot.pdf`, `paper/fig2_double_well_agmon_tunneling.pdf`): `python generate_figures.py`.

## Key Audited Theorems

- Explicit Friedrichs operator domain `D(H(lambda))`, uniform ellipticity/boundedness assumptions (H1)-(H3), and local-well vs global-spectrum energy-window isolation.
- Theorem 3.1 & Lemma 3.2: Explicit IMS localization cutoff at `R_lambda = lambda_eff^(-1/(4m))` with uniform moving-annulus Agmon estimate, explicit variable-mass derivative perturbation `+2*kappa*ell_* d/dy(y d/dy) + O(ell_*^2) d/dy(y^2 d/dy)` and general-`m` quadratic coercivity moment control, proving `alpha(m) = (4m - 3) / (4m - 2)`, harmonic ladder restoration, and exact three-term `C_drift` (verified for both `sigma = 0` and nonzero `sigma = 0.4`).
- Theorem 4.1 & Lemma 4.2: Exact general-parameter `m_c = 2` crossover family `K(kappa, eta) = -d^2/dy^2 + y^4 + kappa*y^2 + 2*eta*y` (`kappa = |c_2|^(-4/3)`, `eta = gamma_0 * sqrt(lambda * w_0) / |c_2|`), two-sided `O(lambda^(-1/2))` fixed-eigenvalue rate, and `kappa`-invariant Rayleigh-Schrodinger proof of the cubic-softening undershoot `E_1/E_0 = 3 - (29/36)*sqrt(2/3)*eta^(-1) + O_kappa(eta^(-5/3))` (verified to `2.1e-5` for `kappa = 1` and `2.6e-5` for non-unit `w_0 = 1.95, c_2 = 2.3`, plus `E_2/E_0 = 5 - (25/9)*sqrt(2/3)*eta^(-1)` to `9.95e-5` at `eta = 200`).
- Theorem 5.1: Variable-coefficient Agmon weighted `H^1` decay (`ds_Agmon = w(t)^(3/2)|Z(t)| dt`, `h = lambda^(-3/2)`, trap `h^(2/3) t^2 = lambda^(-1) t^2` inducing `O(lambda^(1/2) ln lambda) = o(lambda^(3/2))` subleading action shift) and symmetric double-well tunneling verified across 40 orders of magnitude (`5.90e-2` down to `4.82e-42`) via the exact discrete Green/Herring half-line identity (`0.34%` differential WKB action error; `1.79%` differential `d_Agmon` slope error).
