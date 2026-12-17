"""Independent NumPy transcription of the M2 single-asset hourly model (paper Section 9.2, the
discretization of eq. (rs-jump-sde) as used by AlphaPulse MarketDataSimulator @ 7e29554d):

    R_0 = sideways;  R_k ~ P[R_{k-1}, .]
    X_k = X_{k-1} + xi_k + [mu(i) - kappa(i) (X_{k-1} + xi_k - X_0)] dt + sigma(i) sqrt(dt) eps_k,
    xi_k = Y_k 1[M_k > 0],  M_k ~ Poisson(lambda(i) dt),  Y_k ~ N(mu_J(i), sigma_J(i)^2),  i = R_k.

Written against the paper text and with its own copy of the constants, not against envs_xl, so that the reduction test compares two
implementations.
"""
from __future__ import annotations

import numpy as np

# Transcribed from docs/m2-regimes.md ("The simulator (latent regime)") and checks/regime_generator.py,
# independently of envs_xl.config. Order: bull, bear, sideways, high-vol, low-vol.
DT_HOUR = 1.0 / 8760.0
SIDEWAYS = 2
P = np.array([
    [0.85, 0.05, 0.05, 0.03, 0.02],
    [0.03, 0.85, 0.07, 0.03, 0.02],
    [0.10, 0.10, 0.70, 0.05, 0.05],
    [0.05, 0.10, 0.10, 0.70, 0.05],
    [0.15, 0.05, 0.15, 0.05, 0.60],
])
#                 mu     sigma kappa lambda mu_J   sigma_J
REGIME = np.array([
    [0.15, 0.4, 0.1, 10.0, 0.02, 0.01],
    [-0.20, 0.6, 0.15, 15.0, -0.03, 0.015],
    [0.0, 0.3, 0.3, 5.0, 0.0, 0.008],
    [0.05, 0.8, 0.05, 25.0, 0.0, 0.025],
    [0.08, 0.2, 0.2, 2.0, 0.01, 0.005],
])


def simulate(n_paths: int, n_hours: int, seed: int):
    rng = np.random.default_rng(seed)
    mu, sig, kap, lam, mu_j, sig_j = REGIME.T
    cum = np.cumsum(P, axis=1)
    r = np.full(n_paths, SIDEWAYS)
    x = np.zeros(n_paths)
    xs = np.zeros((n_paths, n_hours))
    rs = np.zeros((n_paths, n_hours), dtype=int)
    for k in range(n_hours):
        u = rng.random(n_paths)
        r = (u[:, None] > cum[r]).sum(1)
        m = rng.poisson(lam[r] * DT_HOUR)
        xi = np.where(m > 0, rng.normal(mu_j[r], sig_j[r]), 0.0)
        eps = rng.standard_normal(n_paths)
        x = x + xi + (mu[r] - kap[r] * (x + xi)) * DT_HOUR + sig[r] * np.sqrt(DT_HOUR) * eps
        xs[:, k] = x
        rs[:, k] = r
    return xs, rs
