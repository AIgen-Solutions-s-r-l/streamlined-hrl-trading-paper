"""Preset `s` with execution off reduces to the single-asset hourly model of M2 (distributional check).

Each of the 4 assets of preset `s` must have the M2 marginal law. The env (JAX, factor model,
common + idiosyncratic jumps) is compared with an independent NumPy transcription of the M2
discretization (``m2_reference.py``) on independent paths; regime occupancy is also compared with
the exact law e_sideways P^k. Seeds are fixed, so the outcome is deterministic.
"""
from __future__ import annotations

import jax
import numpy as np
import pytest
from scipy import stats

from envs_xl import XLEnv, default_params, make_config
from envs_xl.config import DT_HOUR as ENV_DT
from m2_reference import DT_HOUR, P as M2_P, REGIME as M2_REGIME, SIDEWAYS

import m2_reference
from helpers import rollout

N_PATHS = 4000
N_HOURS = 168
CHECK_HOURS = (1, 6, 24, 72, 168)
P_MIN = 1e-3  # per KS test; 4 assets x (5 levels + 2 increments) = 28 tests


def _x_and_regime(s0, a, s1, r, d, info):
    return s1.x, info.regime


@pytest.fixture(scope="module")
def paths():
    cfg = make_config("s", execution=False, episode_hours=N_HOURS)
    env = XLEnv(cfg)
    _, (x, reg) = rollout(env, default_params(cfg), jax.random.key(2026), N_HOURS, N_PATHS,
                          collect=_x_and_regime)
    x_env = np.asarray(x, np.float64)  # (paths, hours, assets)
    reg_env = np.asarray(reg)
    x_ref, reg_ref = m2_reference.simulate(N_PATHS, N_HOURS, seed=2026)
    return x_env, reg_env, x_ref, reg_ref


def test_env_constants_equal_m2_transcription():
    """The env's parameters equal the independent transcription of M2 (and the reference is used for
    every expected value below, so a shared error in envs_xl.config cannot pass silently)."""
    import envs_xl.config as c

    np.testing.assert_array_equal(c.M2_P, M2_P)
    np.testing.assert_array_equal(c.M2_REGIME, M2_REGIME)
    assert ENV_DT == DT_HOUR and c.SIDEWAYS == SIDEWAYS
    p = default_params(make_config("s"))
    np.testing.assert_allclose(np.exp(np.asarray(p.log_p, np.float64)), M2_P, rtol=1e-6)
    for k, name in enumerate(("mu", "sigma", "kappa", "lam", "mu_j", "sig_j")):
        np.testing.assert_allclose(np.asarray(getattr(p, name)), M2_REGIME[:, k], rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(p.vol_mult), 1.0)


def test_levels_match_m2(paths):
    x_env, _, x_ref, _ = paths
    for h in CHECK_HOURS:
        for a in range(x_env.shape[-1]):
            p = stats.ks_2samp(x_env[:, h - 1, a], x_ref[:, h - 1]).pvalue
            assert p > P_MIN, (h, a, p)


def test_increments_match_m2(paths):
    x_env, _, x_ref, _ = paths
    for h in (24, 168):
        d_ref = x_ref[:, h - 1] - x_ref[:, h - 2]
        for a in range(x_env.shape[-1]):
            d_env = x_env[:, h - 1, a] - x_env[:, h - 2, a]
            p = stats.ks_2samp(d_env, d_ref).pvalue
            assert p > P_MIN, (h, a, p)


def _jump_counts(x, reg):
    """Per path: hourly moves beyond 4 regime sds (diffusive tail prob 6e-5; almost all are jumps)."""
    sd = M2_REGIME[:, 1][reg[:, 1:]] * np.sqrt(DT_HOUR)
    dx = np.diff(x, axis=1)
    if dx.ndim == 3:
        sd = sd[..., None]
    return (np.abs(dx) > 4 * sd).sum(1)


def test_jump_tail_frequency(paths):
    x_env, reg_env, x_ref, reg_ref = paths
    c_env = _jump_counts(x_env, reg_env)  # (paths, assets)
    c_ref = _jump_counts(x_ref, reg_ref)
    for a in range(x_env.shape[-1]):
        diff = c_env[:, a].mean() - c_ref.mean()
        se = np.sqrt(c_env[:, a].var() / N_PATHS + c_ref.var() / N_PATHS)
        assert abs(diff / se) < 4, (a, diff, se)
    assert c_ref.sum() > 200  # jumps actually occur in the sample


def test_regime_occupancy_by_hour(paths):
    _, reg_env, _, reg_ref = paths
    dist = np.eye(5)[SIDEWAYS]
    for h in range(1, N_HOURS + 1):
        dist = dist @ M2_P
        if h in CHECK_HOURS:
            for reg in (reg_env, reg_ref):
                freq = np.bincount(reg[:, h - 1], minlength=5) / N_PATHS
                z = (freq - dist) / np.sqrt(dist * (1 - dist) / N_PATHS)
                assert np.all(np.abs(z) < 4), (h, freq, dist)


def test_assets_are_coupled(paths):
    """The s preset is not four independent copies: factor loadings and common jumps correlate them."""
    x_env = paths[0]
    d = np.diff(x_env, axis=1).reshape(-1, x_env.shape[-1])
    c = np.corrcoef(d.T)
    assert np.all(c[np.triu_indices(4, 1)] > 0.1)
