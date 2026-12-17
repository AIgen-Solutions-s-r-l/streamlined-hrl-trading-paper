"""Distributional equivalence of the JAX simulator and the original numpy MarketDataSimulator.

The original is the archived copy of AlphaPulse @ 7e29554d (checks/data/). Both simulators are
run with the same parameters over many independent paths; the JAX port is not expected to
reproduce numpy's random stream, only its distribution.

Decision rule (stated before running): every two-sample test below must have p > ALPHA / M,
where ALPHA = 0.01 and M is the number of tests in the family (Bonferroni). Tests:
  - KS on hourly log returns, per regime (5)
  - KS on completed regime sojourn times, per regime (5)
  - KS on per-path regime occupancy fractions, per regime (5)
  - KS on log volume, per regime (5)
  - KS on the 7-day total log return of each path (1)
  - two-proportion z-test on the per-hour jump frequency, per regime (5)
Moments (mean, std, excess kurtosis of hourly log returns per regime) are also compared with
stated tolerances. The original simulator does not store jumps; they are recorded by wrapping
np.random.poisson, which leaves the random stream unchanged.
"""
from __future__ import annotations

import importlib.util
import warnings

import jax
import numpy as np
import pytest
from scipy import stats

from conftest import ORIGINAL_SIMULATOR
from m1.config import REGIMES, model_annual_vol, scenario_arrays, v1_sim_params
from m1.simulator import apply_condition, simulate_batch

N_PATHS = 400
N_STEPS = 168  # 7 days of hourly steps (v1 short horizon)
ALPHA = 0.01
M_TESTS = 26
THRESHOLD = ALPHA / M_TESTS


def _load_original():
    spec = importlib.util.spec_from_file_location("ap_market_simulator", ORIGINAL_SIMULATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def samples():
    orig = _load_original()
    real_poisson = np.random.poisson
    rec: list[int] = []

    def poisson(*a, **k):
        out = real_poisson(*a, **k)
        rec.append(int(out > 0))
        return out

    closes, vols, regs, jumps = [], [], [], []
    np.random.poisson = poisson
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for s in range(1, N_PATHS + 1):  # random_seed=0 would not seed (falsy)
                sim = orig.MarketDataSimulator(initial_price=50000.0, random_seed=s)
                rec.clear()
                d = sim.simulate_price_path(N_STEPS)
                closes.append(d["close"].to_numpy())
                vols.append(d["volume"].to_numpy())
                regs.append([sim.regime_names.index(r) for r in d["regime"]])
                jumps.append([0] + rec[:])
    finally:
        np.random.poisson = real_poisson
    orig_s = dict(close=np.array(closes), volume=np.array(vols), regime=np.array(regs),
                  jump=np.array(jumps))
    b = jax.jit(lambda k: simulate_batch(k, v1_sim_params(), N_PATHS, N_STEPS))(
        jax.random.PRNGKey(20261217))
    jax_s = dict(close=np.asarray(b.close, np.float64), volume=np.asarray(b.volume, np.float64),
                 regime=np.asarray(b.regime), jump=np.asarray(b.jump).astype(int))
    return orig, orig_s, jax_s


def _per_regime_returns(s):
    lr = np.diff(np.log(s["close"]), axis=1)
    reg = s["regime"][:, 1:]  # the return of step i is generated with regime i
    return [lr[reg == k] for k in range(5)]


def _sojourns(regime):
    out = [[] for _ in range(5)]
    for row in regime:
        change = np.flatnonzero(np.diff(row)) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [len(row)]])
        for a, e in zip(starts[:-1], ends[:-1]):  # the last run is censored: dropped
            out[row[a]].append(e - a)
    return [np.array(x) for x in out]


def test_parameters_match_original(samples):
    orig, _, _ = samples
    sim = orig.MarketDataSimulator(initial_price=50000.0)
    p = v1_sim_params()
    np.testing.assert_array_equal(sim.transition_matrix, p.P)
    for i, r in enumerate(sim.regime_names):
        rp = sim.regime_params[r]
        assert r.value == REGIMES[i]
        assert (rp.drift, rp.volatility, rp.mean_reversion, rp.jump_intensity, rp.jump_size_mean,
                rp.jump_size_std) == (p.drift[i], p.vol[i], p.kappa[i], p.jump_lambda[i],
                                      p.jump_mean[i], p.jump_std[i])
    assert sim.dt == p.dt and sim.initial_price == p.s0
    assert sim.regime_names[p.init_regime] == orig.MarketRegime.SIDEWAYS


def test_initial_conditions(samples):
    _, o, j = samples
    for s in (o, j):
        assert np.all(s["regime"][:, 0] == 2)
        np.testing.assert_allclose(s["close"][:, 0], 50000.0, rtol=1e-6)
        assert np.all(s["volume"][:, 0] == 0.0)


def test_ks_returns_per_regime(samples):
    _, o, j = samples
    for k, (a, b) in enumerate(zip(_per_regime_returns(o), _per_regime_returns(j))):
        p = stats.ks_2samp(a, b).pvalue
        assert p > THRESHOLD, f"{REGIMES[k]}: KS p={p:.2e}"


def test_moments_per_regime(samples):
    _, o, j = samples
    for k, (a, b) in enumerate(zip(_per_regime_returns(o), _per_regime_returns(j))):
        se = np.sqrt(a.var() / len(a) + b.var() / len(b))
        assert abs(a.mean() - b.mean()) < 4 * se, REGIMES[k]
        assert abs(b.std() / a.std() - 1) < 0.05, REGIMES[k]
        ka, kb = stats.kurtosis(a), stats.kurtosis(b)
        assert abs(ka - kb) < max(1.0, 0.35 * abs(ka)), (REGIMES[k], ka, kb)


def test_ks_regime_sojourns_and_occupancy(samples):
    _, o, j = samples
    so, sj = _sojourns(o["regime"]), _sojourns(j["regime"])
    P = v1_sim_params().P
    for k in range(5):
        p = stats.ks_2samp(so[k], sj[k]).pvalue
        assert p > THRESHOLD, f"sojourn {REGIMES[k]}: p={p:.2e}"
        # mean holding time 1/(1-p_kk) (geometric), both simulators within 10%
        for s in (so[k], sj[k]):
            assert abs(s.mean() * (1 - P[k, k]) - 1) < 0.10
        occ_o = (o["regime"] == k).mean(axis=1)
        occ_j = (j["regime"] == k).mean(axis=1)
        p = stats.ks_2samp(occ_o, occ_j).pvalue
        assert p > THRESHOLD, f"occupancy {REGIMES[k]}: p={p:.2e}"


def test_ks_volume_and_total_return(samples):
    _, o, j = samples
    for k in range(5):
        a = np.log(o["volume"][:, 1:][o["regime"][:, 1:] == k])
        b = np.log(j["volume"][:, 1:][j["regime"][:, 1:] == k])
        p = stats.ks_2samp(a, b).pvalue
        assert p > THRESHOLD, f"volume {REGIMES[k]}: p={p:.2e}"
    tot_o = np.log(o["close"][:, -1] / o["close"][:, 0])
    tot_j = np.log(j["close"][:, -1] / j["close"][:, 0])
    p = stats.ks_2samp(tot_o, tot_j).pvalue
    assert p > THRESHOLD, f"total return p={p:.2e}"


def test_jump_frequency(samples):
    _, o, j = samples
    p = v1_sim_params()
    for k in range(5):
        mo = o["regime"][:, 1:] == k
        mj = j["regime"][:, 1:] == k
        xo, no = o["jump"][:, 1:][mo].sum(), mo.sum()
        xj, nj = j["jump"][:, 1:][mj].sum(), mj.sum()
        pool = (xo + xj) / (no + nj)
        z = (xo / no - xj / nj) / np.sqrt(pool * (1 - pool) * (1 / no + 1 / nj))
        pval = 2 * stats.norm.sf(abs(z))
        assert pval > THRESHOLD, f"jumps {REGIMES[k]}: p={pval:.2e}"
        theory = 1 - np.exp(-p.jump_lambda[k] * p.dt)
        for x, n in ((xo, no), (xj, nj)):
            assert abs(x / n - theory) < 5 * np.sqrt(theory / n) + 1e-12


def test_condition_scale_is_path_independent_and_hits_target():
    """The market-condition transform reaches its target volatility on average (v1 hit it
    exactly on every path by using the path's own realized std, which looked ahead)."""
    p = v1_sim_params()
    sc = scenario_arrays(p)
    b = jax.jit(lambda k: simulate_batch(k, p, 200, 720))(jax.random.PRNGKey(3))
    assert abs(model_annual_vol(p) / (np.std(np.diff(np.log(np.asarray(b.close)), axis=1))
                                      * np.sqrt(252 * 24)) - 1) < 0.03
    for i in range(1, 5):
        out = jax.vmap(lambda path: apply_condition(path, sc["transform"][i], sc["scale"][i],
                                                    sc["trend"][i]))(b)
        r = np.diff(np.asarray(out.close, np.float64), axis=1) / np.asarray(out.close)[:, :-1]
        target = [0.15, 0.25, 0.12, 0.35][i - 1]
        assert abs(r.std() * np.sqrt(252 * 24) / target - 1) < 0.05
    same = jax.vmap(lambda path: apply_condition(path, 0.0, 1.0, 0.0))(b)
    np.testing.assert_array_equal(np.asarray(same.close), np.asarray(b.close))
