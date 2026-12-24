"""ELTRA diagnostics by scenario (amendment A9): the scenario of each window is recovered from the
keys, and the pooled row equals `eltra.evaluate` on the same windows."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import run_campaign as RC
from m1 import eltra as E, market as M
from m1.config import SCENARIOS
from m1.simulator import simulate_batch

NAMES = [s.name for s in SCENARIOS]


@pytest.fixture(scope="module", params=["v1", "consistent"])
def bank(request):
    sc, s = RC.build("smoke", {"bars": request.param})
    key = jax.random.fold_in(M.split_key(jax.random.PRNGKey(RC.CAMPAIGN_SEED), "validation"), 1000)
    n = 32
    return sc, s, key, n, M.make_eltra_bank(key, n, s.sim, s.scen, s.env, s.eltra)


def test_scenario_of_each_path_is_recovered(bank):
    """Independent of the keys of the scenario draw: applying the recovered scenario to the raw
    simulated path must give back the bank's targets, and any other scenario must not."""
    sc, s, key, n, vb = bank
    ids = np.asarray(M.eltra_bank_scenarios(key, n, s.scen))
    assert set(ids) == set(range(len(SCENARIOS)))
    _, k_p = jax.random.split(key)
    raw = simulate_batch(k_p, s.sim, n, M.n_bars(s.env) + s.eltra.target_horizon)
    err = []
    for k in range(len(SCENARIOS)):
        p = jax.vmap(lambda q, k=k: M.apply_condition(q, s.scen["transform"][k],
                                                      s.scen["scale"][k], s.scen["trend"][k]))(raw)
        y = jax.vmap(lambda c: E.targets(c, s.eltra.target_horizon))(p.close)
        err.append(np.abs(np.asarray(y - vb.y))[:, vb.lo: vb.hi + 1].max((1, 2)))
    err = np.stack(err, 1)  # [path, candidate scenario]
    np.testing.assert_array_equal(err.argmin(1), ids)
    assert err[np.arange(n), ids].max() < 1e-5
    err[np.arange(n), ids] = np.inf
    assert err.min() > 1e-4


def test_windows_are_those_of_evaluate(bank):
    """sample_index names the windows `_sample` draws: the bank read there gives the same data."""
    _, s, _, _, vb = bank
    k = jax.random.PRNGKey(5)
    w, y, reg = E._sample(vb, k, 256, s.eltra.window)
    p, t = map(np.asarray, E.sample_index(vb, k, 256))
    np.testing.assert_array_equal(np.asarray(vb.y)[p, t], y)
    np.testing.assert_array_equal(np.asarray(vb.regime)[p, t], reg)
    np.testing.assert_array_equal(np.asarray(vb.feats)[p, t], np.asarray(w)[:, -1])


def test_groups_partition_and_pool_to_evaluate(bank):
    sc, s, key, n, vb = bank
    cfg, k = s.eltra, jax.random.PRNGKey(5)
    mu, sd, y_mu, y_sd = E._valid_stats(vb)
    st = E.EltraState(E.init_params(jax.random.PRNGKey(0), cfg), mu, sd, y_mu, y_sd,
                      jnp.float32(1.0))
    ids = M.eltra_bank_scenarios(key, n, s.scen)
    d = E.evaluate_by_scenario(st, vb, ids, NAMES, cfg, k, n=1024)
    assert list(d) == NAMES + ["all"]
    path = np.asarray(E.sample_index(vb, k, 1024)[0])
    assert [d[g]["n_windows"] for g in NAMES] == np.bincount(np.asarray(ids)[path],
                                                             minlength=5).tolist()
    assert d["all"]["n_windows"] == 1024
    pooled = E.evaluate(st, vb, cfg, k, n=1024)
    for name in ("r2_return", "r2_vol", "regime_accuracy", "regime_majority_rate"):
        assert np.isclose(d["all"][name], float(pooled[name]), rtol=1e-3, atol=1e-5), name
    acc = sum(d[g]["n_windows"] * d[g]["regime_accuracy"] for g in NAMES) / 1024
    assert np.isclose(acc, d["all"]["regime_accuracy"])


def test_group_diagnostics_definitions():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(500, 2))
    pred = 3.0 + 0.5 * y + rng.normal(size=(500, 2))
    reg = rng.integers(0, 5, 500)
    d = E._group_diagnostics(pred, y, reg, reg, 5)
    slope, icpt = np.polyfit(pred[:, 1], y[:, 1], 1)
    fit = 1 - np.mean((y[:, 1] - slope * pred[:, 1] - icpt) ** 2) / y[:, 1].var()
    assert np.isclose(d["r2_recalibrated_vol"], fit)  # squared correlation = R2 of the affine fit
    assert d["r2_vol"] < 0 < d["r2_recalibrated_vol"]
    assert d["regime_accuracy"] == 1.0 and d["regime_majority_rate"] == np.bincount(reg).max() / 500
    empty = E._group_diagnostics(pred[:0], y[:0], reg[:0], reg[:0], 5)
    assert empty["n_windows"] == 0 and np.isnan(empty["r2_vol"])
