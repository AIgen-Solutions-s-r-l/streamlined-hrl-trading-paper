"""XL implements M1's environment interface (experiments/m1/README.md): Path market data, timing,
HourInfo and metric definitions. Where possible M1's own code (experiments/m1/m1/) consumes XL's
output. Those tests are skipped if experiments/m1 is not in the tree."""
from __future__ import annotations

import ast
import sys
from pathlib import Path as FsPath

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from envs_xl import Action, XLEnv, default_params, make_config
from envs_xl.m1_interface import (HourInfo, Path, XLSim, asset_major, episode_metrics, hour_info,
                                  simulate_batch, simulate_path)

M1_DIR = FsPath(__file__).resolve().parents[2] / "m1"
needs_m1 = pytest.mark.skipif(not (M1_DIR / "m1" / "simulator.py").exists(), reason="experiments/m1 not present")


@pytest.fixture(scope="module")
def m1():
    sys.path.insert(0, str(M1_DIR))
    import m1.config as config  # noqa: PLC0415
    import m1.features as features  # noqa: PLC0415
    import m1.metrics as metrics  # noqa: PLC0415
    import m1.simulator as simulator  # noqa: PLC0415

    return config, simulator, features, metrics


def _sim(preset="s", **kw):
    cfg = make_config(preset, **kw)
    return cfg, XLSim(cfg, default_params(cfg))


@needs_m1
def test_field_names_match_m1(m1):
    _, simulator, _, _ = m1
    assert Path._fields == simulator.Path._fields
    tree = ast.parse((M1_DIR / "m1" / "arms.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HourInfo")
    fields = tuple(s.target.id for s in cls.body if isinstance(s, ast.AnnAssign))
    assert HourInfo._fields == fields


def test_close_is_the_env_market_path():
    """simulate_path's close and regime equal an XLEnv rollout's fundamental with the same keys."""
    cfg, sim = _sim("m", execution=False)
    n = 50
    key = jax.random.key(3)
    path = jax.jit(lambda k: simulate_path(k, sim, n))(key)
    env = XLEnv(cfg)
    k0, k1 = jax.random.split(key)
    s, _ = env.reset(k0, sim.params)
    assert int(path.regime[0]) == int(s.regime)
    step = jax.jit(env.step)
    for i, k in enumerate(jax.random.split(k1, n - 1)):
        s, _, _, _, info = step(s, env.zero_action(), k, sim.params)
        np.testing.assert_allclose(np.asarray(path.close[i + 1]), np.asarray(sim.params.p0 * jnp.exp(s.x)), rtol=1e-6)
        assert int(path.regime[i + 1]) == int(info.regime)
        np.testing.assert_array_equal(np.asarray(path.jump[i + 1]), np.asarray(s.jump))


def test_bar_consistency():
    cfg, sim = _sim("m")
    p = jax.jit(lambda k: simulate_batch(k, sim, 16, 200))(jax.random.key(0))
    o, h, lo, c, v = (np.asarray(a, np.float64) for a in (p.open, p.high, p.low, p.close, p.volume))
    assert o.shape == (16, 200, cfg.n_assets) and p.regime.shape == (16, 200)
    np.testing.assert_array_equal(o[:, 1:], c[:, :-1])  # open_t = close_{t-1}
    assert np.all(h >= np.maximum(o, c) * (1 - 1e-7)) and np.all(lo <= np.minimum(o, c) * (1 + 1e-7))
    assert np.all(v[:, 0] == 0) and np.all(v[:, 1:] > 0)
    assert np.all(h[:, 1:] > lo[:, 1:])  # the intrahour bridge gives a real range


@needs_m1
def test_m1_pipeline_consumes_xl_paths(m1):
    config, simulator, features, _ = m1
    cfg, sim = _sim("m")
    p = asset_major(jax.jit(lambda k: simulate_path(k, sim, 300))(jax.random.key(1)))
    feats = jax.vmap(features.compute_features)(p.close, p.high, p.low, p.volume)
    assert feats.shape == (cfg.n_assets, 300, features.N_FEATURES)
    assert np.all(np.isfinite(np.asarray(feats[:, features.FEATURE_LOOKBACK:])))
    rv = jax.vmap(features.realized_vol)(p.close)
    assert np.all(np.isfinite(np.asarray(rv)))
    cond = jax.vmap(simulator.apply_condition, (0, None, None, None))(
        simulator.Path(*p), jnp.float32(1.0), jnp.float32(1.2), jnp.float32(0.0))
    assert np.all(np.isfinite(np.asarray(cond.close)))


@needs_m1
def test_close_law_matches_m1_port(m1):
    """Preset s: each asset's log close has the law of M1's port of MarketDataSimulator (a third,
    separate implementation of M2), at 24 and 168 hours."""
    config, simulator, _, _ = m1
    n_paths, n = 3000, 169
    _, sim = _sim("s")
    xl = jax.jit(lambda k: simulate_batch(k, sim, n_paths, n))(jax.random.key(10))
    ref = jax.jit(lambda k: simulator.simulate_batch(k, config.v1_sim_params(), n_paths, n))(jax.random.key(11))
    x_xl = np.log(np.asarray(xl.close, np.float64) / np.asarray(sim.params.p0, np.float64))
    x_ref = np.log(np.asarray(ref.close, np.float64) / float(config.v1_sim_params().s0))
    for h in (24, 168):
        for a in range(4):
            assert stats.ks_2samp(x_xl[:, h, a], x_ref[:, h]).pvalue > 1e-3, (h, a)
        occ_xl = np.bincount(np.asarray(xl.regime[:, h]), minlength=5) / n_paths
        occ_ref = np.bincount(np.asarray(ref.regime[:, h]), minlength=5) / n_paths
        assert np.abs(occ_xl - occ_ref).max() < 0.04


def _hourly_run(hours=48, batch=8):
    cfg = make_config("m", execution=False, episode_hours=hours)
    env = XLEnv(cfg)
    params = default_params(cfg)

    def one(k):
        k0, k1 = jax.random.split(k)
        s, o = env.reset(k0, params)

        def body(c, kk):
            s, o = c
            ka, ks = jax.random.split(kk)
            a = env.sample_action(ka)
            v_before, _ = env._value(s, params)
            s2, o2, r, d, info = env.step(s, a, ks, params)
            hi = hour_info(info, o2, s2, v_before, decisions=1)
            return (s2, o2), (hi, r)

        _, out = jax.lax.scan(body, (s, o), jax.random.split(k1, hours))
        return out

    hi, r = jax.jit(jax.vmap(one))(jax.random.split(jax.random.key(2), batch))
    return params, hi, r


def test_hour_info_consistency():
    params, hi, r = _hourly_run()
    v = np.asarray(hi.value, np.float64)
    v0 = float(params.v0)
    prev = np.concatenate([np.full((v.shape[0], 1), v0), v[:, :-1]], axis=1)
    np.testing.assert_allclose(np.asarray(hi.ret, np.float64), v / prev - 1, atol=1e-6)
    np.testing.assert_allclose(np.asarray(hi.reward), np.asarray(r), atol=1e-6)
    assert np.all(np.asarray(hi.fee) >= 0)
    assert hi.w_actual.shape == v.shape + (20,)
    # recorded targets are the capped directive
    assert np.all(np.abs(np.asarray(hi.w_target)).sum(-1) <= float(params.max_gross) * (1 + 1e-6))


def test_hour_info_notional_and_issuing_price():
    """Notional is the traded notional summed over slices, and shortfall can be measured from an
    earlier decision price (a parent issued by a slower level)."""
    cfg = make_config("s", execution=True)
    env = XLEnv(cfg)
    params = default_params(cfg)
    s, _ = env.reset(jax.random.key(0), params)
    v0, _ = env._value(s, params)
    s, o, r, d, info = env.step_hour(s, jnp.array([0.8, 0, 0, 0], jnp.float32), jax.random.key(1), params)
    hi = hour_info(info, o, s, v0, decisions=13)
    traded = float(jnp.sum(jnp.abs(s.paid)))  # fees are zero by default
    np.testing.assert_allclose(float(hi.notional), traded, rtol=1e-5)
    np.testing.assert_allclose(float(hi.is_cost), float(info.is_exec), rtol=1e-5, atol=1e-3)
    earlier = s.arrival * 0.9  # the issuing level decided at a 10 % lower price
    hi2 = hour_info(info, o, s, v0, decisions=13, arrival=earlier)
    extra = float(jnp.sum(s.filled * (s.arrival - earlier)))
    np.testing.assert_allclose(float(hi2.is_cost) - float(hi.is_cost), extra, rtol=1e-4)


@needs_m1
def test_metrics_match_m1_definitions(m1):
    _, _, _, metrics = m1
    params, hi, _ = _hourly_run()
    v0 = float(params.v0)
    ours = episode_metrics(hi, v0)
    gap = np.abs(np.asarray(hi.w_actual, np.float64) - np.asarray(hi.w_target, np.float64)).sum(-1)
    scalar = hi._replace(w_actual=gap, w_target=np.zeros_like(gap))
    theirs = metrics.episode_metrics(scalar, v0)
    for k in theirs:
        if k == "mean_weight":
            continue
        np.testing.assert_allclose(ours[k], theirs[k], rtol=1e-9, atol=1e-12, err_msg=k)
