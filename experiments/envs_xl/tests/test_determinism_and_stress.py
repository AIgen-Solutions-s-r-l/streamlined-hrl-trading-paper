"""Determinism given a key, vmap consistency, and the effect of each stress/shift scenario."""
from __future__ import annotations

import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs_xl import BEAR, XLEnv, default_params, make_config, with_scenario

from helpers import rollout


@pytest.mark.parametrize("execution", [False, True])
def test_same_key_same_trajectory(execution):
    cfg = make_config("m", execution=execution)
    env = XLEnv(cfg)
    params = with_scenario(default_params(cfg), "all", crash_start=[1.0, 5.0])
    a = rollout(env, params, jax.random.key(5), 60, 4, random_actions=True)
    b = rollout(env, params, jax.random.key(5), 60, 4, random_actions=True)
    c = rollout(env, params, jax.random.key(6), 60, 4, random_actions=True)
    for la, lb in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(np.asarray(la), np.asarray(lb))
    assert not np.array_equal(np.asarray(a[0].x), np.asarray(c[0].x))


def test_vmap_matches_single_env():
    cfg = make_config("s", execution=True)
    env = XLEnv(cfg)
    params = default_params(cfg)
    keys = jax.random.split(jax.random.key(9), 3)
    act = env.sample_action(jax.random.key(1))
    vreset, vstep = jax.vmap(env.reset, (0, None)), jax.vmap(env.step, (0, None, 0, None))
    sb, _ = vreset(keys, params)
    singles = [env.reset(k, params)[0] for k in keys]
    for t in range(15):
        ks = jax.random.split(jax.random.key(100 + t), 3)
        sb, _, rb, _, _ = vstep(sb, act, ks, params)
        for i in range(3):
            singles[i], _, r, _, _ = env.step(singles[i], act, ks[i], params)
            np.testing.assert_allclose(np.asarray(sb.cash[i]), np.asarray(singles[i].cash), rtol=1e-6)
            np.testing.assert_allclose(np.asarray(sb.x[i]), np.asarray(singles[i].x), rtol=1e-6, atol=1e-7)


def _hourly(preset, scenario, hours=120, batch=256, **kw):
    cfg = make_config(preset, execution=False, episode_hours=hours)
    env = XLEnv(cfg)
    params = with_scenario(default_params(cfg), scenario, **kw)
    _, out = rollout(env, params, jax.random.key(3), hours, batch)
    return env, params, out


def test_crash_episode():
    env, params, (s0, a, s1, r, d, info) = _hourly("m", "crash", crash_start=[40.0, 41.0], crash_len=24.0,
                                                   crash_lam_mult=50.0)
    reg = np.asarray(info.regime)
    assert np.all(reg[:, 40:64] == BEAR)
    dx = np.diff(np.asarray(s1.x), axis=1, prepend=0.0)
    onset = dx[:, 40].mean()
    m = np.asarray(params.vol_mult)
    assert onset < 0.5 * float(params.crash_jump) * m.min()  # large common drop at the onset
    # jumps are more frequent in the window than before it (threshold: 4 bear-regime hourly sds)
    thr = 4 * 0.6 * m * np.sqrt(1 / 8760)
    big = (np.abs(dx) > thr).mean(axis=(0, 2))
    assert big[41:64].mean() > 3 * big[:40].mean()


def test_vol_shift_out_of_distribution():
    env, params, (s0, a, s1, r, d, info) = _hourly("m", "vol_shift", shift_start=[60.0, 61.0])
    dx = np.diff(np.asarray(s1.x), axis=1)
    before, after = dx[:, 5:59].std(), dx[:, 61:].std()
    assert after > 1.6 * before
    # more persistent regimes after the shift (mean holding time x10 per state)
    reg = np.asarray(info.regime)
    sw_before = (np.diff(reg[:, :60], axis=1) != 0).mean()
    sw_after = (np.diff(reg[:, 61:], axis=1) != 0).mean()
    assert sw_after < 0.3 * sw_before


def test_liquidity_drought():
    cfg = make_config("m", execution=True, episode_hours=40)
    env = XLEnv(cfg)
    k = 5.0
    params = with_scenario(default_params(cfg), "liquidity_drought", drought_start=[10.0, 11.0],
                           drought_len=10.0, drought_k=k, spread_sd=0.0)
    _, (s0, a, s1, r, d, info) = rollout(env, params, jax.random.key(4), 30 * cfg.n_sub, 8)
    hs = np.asarray(s1.hs)[:, :: cfg.n_sub]  # (B, hours, N)
    reg = np.asarray(info.regime)[:, :: cfg.n_sub]
    base = np.asarray(params.half_spread)[None, None] * np.asarray(params.spread_regime)[reg][..., None]
    ratio = hs / base
    np.testing.assert_allclose(ratio[:, 10:20], k, rtol=1e-5)
    np.testing.assert_allclose(ratio[:, :10], 1.0, rtol=1e-5)
    np.testing.assert_allclose(ratio[:, 20:], 1.0, rtol=1e-5)
    depth = np.asarray(s1.depth)[:, :: cfg.n_sub]
    ev = np.asarray(s1.ev)[:, :: cfg.n_sub]
    np.testing.assert_allclose(depth[:, 10:20] / ev[:, 10:20], float(params.depth_ratio) / k, rtol=1e-5)


def test_correlation_breakdown():
    env, params, (s0, a, s1, r, d, info) = _hourly("m", "corr_breakdown", hours=200, batch=512,
                                                   corr_start=[100.0, 101.0], corr_len=100.0)
    dx = np.diff(np.asarray(s1.x), axis=1)  # (B, 199, N)
    sign = np.asarray(params.corr_load)[:, 0] > 0
    i, j = np.flatnonzero(sign)[0], np.flatnonzero(~sign)[0]  # one unflipped, one flipped asset

    def corr(sl):
        return np.corrcoef(dx[:, sl, i].ravel(), dx[:, sl, j].ravel())[0, 1]

    assert corr(slice(0, 99)) > 0.1
    assert corr(slice(101, 199)) < -0.1
    # marginal volatilities are unchanged by the breakdown
    s_before, s_after = dx[:, :99].std(axis=(0, 1)), dx[:, 101:].std(axis=(0, 1))
    np.testing.assert_allclose(s_after / s_before, 1.0, atol=0.2)


def test_scenarios_vmap_over_params():
    """One compiled step serves a batch with a different scenario per lane."""
    cfg = make_config("s", execution=False, episode_hours=50)
    env = XLEnv(cfg)
    base = default_params(cfg)
    lanes = [with_scenario(base, s) for s in ("base", "crash", "vol_shift", "liquidity_drought", "corr_breakdown")]
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *lanes)
    keys = jax.random.split(jax.random.key(0), 5)
    st, _ = jax.vmap(env.reset)(keys, stacked)
    step = jax.jit(jax.vmap(env.step, (0, None, 0, 0)))
    for t in range(30):
        st, obs, r, d, info = step(st, env.zero_action(), jax.random.split(jax.random.key(t), 5), stacked)
    assert np.all(np.isfinite(np.asarray(st.x)))


def test_scenario_selection_is_exclusive():
    p = default_params(make_config("s"))
    both = with_scenario(with_scenario(p, "all"), "base")
    assert all(float(getattr(both, k)) == 0.0 for k in ("crash_on", "shift_on", "drought_on", "corr_on"))
    one = with_scenario(with_scenario(p, "all"), "crash")
    assert float(one.crash_on) == 1.0 and float(one.shift_on) == 0.0


def test_onsets_fall_inside_short_episodes():
    for hours in (4, 12, 47, 720):
        cfg = make_config("s", episode_hours=hours)
        p = with_scenario(default_params(cfg), "all")
        st, _ = jax.vmap(XLEnv(cfg).reset, (0, None))(jax.random.split(jax.random.key(0), 256), p)
        for f in ("crash_t0", "shift_t0", "drought_t0", "corr_t0"):
            t0 = np.asarray(getattr(st, f))
            assert t0.min() >= 0 and t0.max() < hours, (hours, f, t0.min(), t0.max())


def test_spread_is_not_a_function_of_the_regime():
    """Half spreads carry idiosyncratic noise, so the observed spread does not reveal the latent regime."""
    cfg = make_config("m", execution=False)
    env = XLEnv(cfg)
    params = default_params(cfg)
    _, (hs, reg) = rollout(env, params, jax.random.key(1), 200, 16,
                           collect=lambda s0, a, s1, r, d, info: (s1.hs, info.regime))
    ratio = np.asarray(hs) / (np.asarray(params.half_spread)[None, None] * np.asarray(params.spread_regime)[np.asarray(reg)][..., None])
    np.testing.assert_allclose(np.log(ratio).std(), float(params.spread_sd), rtol=0.05)


def test_x64_actions_do_not_break_tracing():
    """With jax_enable_x64, float64 actions are cast at the boundary (no cond/scan dtype errors)."""
    code = (
        "import jax; jax.config.update('jax_enable_x64', True)\n"
        "import jax.numpy as jnp\n"
        "from envs_xl import *\n"
        "cfg = make_config('s', execution=True); env = XLEnv(cfg); p = default_params(cfg)\n"
        "s, o = env.reset(jax.random.key(0), p)\n"
        "a = Action(jnp.full(4, 0.2), jnp.ones(4), jnp.zeros(4))\n"
        "s, o, r, d, i = jax.jit(env.step)(s, a, jax.random.key(1), p)\n"
        "ex = lambda obs, j, n: (jnp.ones(4), jnp.zeros(4))\n"
        "s, o, r, d, i = jax.jit(lambda s, k: env.step_hour(s, jnp.full(4, 0.2), k, p, ex))(env.reset(jax.random.key(0), p)[0], jax.random.key(2))\n"
        "print('ok', s.cash.dtype)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "ok float32" in out.stdout
