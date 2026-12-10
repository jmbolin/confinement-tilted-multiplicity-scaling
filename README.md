# Semiclassical Confinement-Tilted Multiplicity Scaling, Harmonic Restoration, and Agmon Localization (Audited Preprint)

- Author: Jason Matthew Bolin (ORCID: 0009-0003-6792-0370)
- Affiliation: JBOSI LLC, Independent Research Division, Stuart and Juno Beach, Florida
- Date: December 9, 2026
- Scope: Standalone semiclassical mathematical physics preprint, completely decoupled from Riemann Hypothesis claims.

## Quick Start (One-Command Verification)

- Install dependencies: pip install -r requirements.txt (numpy >= 1.26.0, scipy >= 1.12.0).
- Execute all four Sturm-Liouville spectral benchmarks (including exact Rayleigh-Schrodinger cubic-softening verification and SHA-256 provenance export): python verify_physics.py
- Expected runtime: ~0.13 seconds.

## Key Audited Theorems

- Explicit Friedrichs operator domain D(H(lambda)), uniform ellipticity/boundedness assumptions (H1)-(H3), and local-well vs global-spectrum energy-window isolation.
- Theorem 3.1: Explicit IMS localization cutoff at R_lambda = lambda_eff^(-1/(4m)) proving alpha(m) = (4m - 3) / (4m - 2), harmonic ladder restoration, and explicit metric-drift remainder from w'(gamma_0).
- Theorem 4.1: Exact universal crossover family K(eta) = -d^2/dy^2 + y^4 + y^2 + 2*eta*y and rigorous second-order Rayleigh-Schrodinger proof of the cubic-softening undershoot E_1/E_0 = 3 - (29/36)*sqrt(2/3)*eta^(-1) + O(eta^(-5/3)) (verified to 2.0e-5 at eta = 200).
- Theorem 5.1: Explicit separation of the proved variable-coefficient Agmon exponential upper bound (ds_Agmon = w(t)^(3/2)|Z(t)| dt, h = lambda^(-3/2)) from the sharp logarithmic splitting asymptote under Helffer-Sjostrand symmetry and simple-zero hypotheses (verified to 0.71%).
