"""Accounting invariants: cash and positions, quantity conservation, non-negative costs,
participation limit, gross-exposure cap. Random actions, all stress scenarios on, both modes,
presets s and m. Cash and positions are read as float64 (hi + lo) from the state."""
from __future__ import annotations

import jax
import numpy as np
import pytest

import jax.numpy as jnp

from envs_xl import Action, XLEnv, default_params, make_config, with_scenario

from helpers import rollout

CASES = [("s", False), ("s", True), ("m", False), ("m", True)]


def cash64(s):
    return np.asarray(s.cash, np.float64) + np.asarray(s.cash_lo, np.float64)


def pos64(s):
    return np.asarray(s.pos, np.float64) + np.asarray(s.pos_lo, np.float64)


def _run(preset, execution, steps=96, batch=64):
    cfg = make_config(preset, execution=execution, episode_hours=10_000)
    env = XLEnv(cfg)
    params = with_scenario(default_params(cfg), "all", taker_fee=2e-4, maker_fee=1e-4,
                           crash_start=[2.0, 4.0], drought_start=[0.0, 3.0], corr_start=[0.0, 3.0],
                           shift_start=[1.0, 3.0], ruin_frac=0.0)
    _, (s0, a, s1, r, d, info) = rollout(env, params, jax.random.key(7), steps, batch, random_actions=True)
    return env, params, s0, a, s1, r, info


@pytest.fixture(scope="module", params=CASES, ids=[f"{p}-{'exec' if e else 'hourly'}" for p, e in CASES])
def run(request):
    return _run(*request.param)


def test_cash_and_value_accounting(run):
    env, params, s0, a, s1, r, info = run
    pf0 = np.asarray(params.p0, np.float64) * np.exp(np.asarray(s0.x, np.float64))
    pos0, pos1 = pos64(s0), pos64(s1)
    v0 = cash64(s0) + (pos0 * pf0).sum(-1)
    v_trade = cash64(s1) + (pos1 * pf0).sum(-1)  # after trades, before the market moves
    # value change from trading at fixed P_f equals minus the cost decomposition
    cost = np.asarray(info.spread_paid + info.temp_impact + info.perm_own + info.perm_carry + info.fees
                      - info.spread_captured, np.float64)
    scale = np.abs(v0).max()
    np.testing.assert_allclose(v_trade - v0, -cost, atol=1e-6 * scale)
    np.testing.assert_allclose(np.asarray(info.trade_dvalue, np.float64), v_trade - v0, atol=1e-6 * scale)
    # reported value is cash + positions marked at the new fundamental, and reward is its log change
    pf1 = np.asarray(params.p0, np.float64) * np.exp(np.asarray(s1.x, np.float64))
    v1 = cash64(s1) + (pos1 * pf1).sum(-1)
    np.testing.assert_allclose(np.asarray(info.value, np.float64), v1, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(r, np.float64), np.log(v1 / v0), atol=1e-6)
    # positions change only by fills
    np.testing.assert_allclose(pos1 - pos0, np.asarray(info.mkt_fill + info.pas_fill, np.float64),
                               atol=1e-6 * np.abs(pos1).max() + 1e-3)


def test_quantity_conservation(run):
    env, params, s0, a, s1, r, info = run
    parent = np.asarray(info.parent, np.float64)
    fills = np.asarray(info.mkt_fill + info.pas_fill, np.float64)
    rem = np.asarray(info.remaining, np.float64)
    tol = 1e-5 * np.abs(parent).max() + 1e-3
    if env.cfg.execution:
        # per hour: sum of slice fills + remainder at the last slice = parent order
        L = env.cfg.n_sub
        b, steps, n = fills.shape
        h = steps // L
        f = fills[:, : h * L].reshape(b, h, L, n).sum(2)
        p = parent[:, : h * L].reshape(b, h, L, n)[:, :, 0]
        r_end = rem[:, : h * L].reshape(b, h, L, n)[:, :, -1]
        np.testing.assert_allclose(f + r_end, p, atol=tol)
        filled = np.asarray(s1.filled, np.float64)[:, : h * L].reshape(b, h, L, n)[:, :, -1]
        np.testing.assert_allclose(filled, f, atol=tol)
    else:
        np.testing.assert_allclose(fills + rem, parent, atol=tol)
    # no fill overshoots or reverses the parent order
    assert np.all(fills * parent >= -tol)
    assert np.all(np.abs(fills) <= np.abs(parent) + tol)
    assert np.all(rem * parent >= -tol)


def test_costs_non_negative(run):
    env, params, s0, a, s1, r, info = run
    for name in ("spread_paid", "temp_impact", "perm_own", "fees", "spread_captured"):
        v = np.asarray(getattr(info, name))
        assert np.all(v >= 0.0), name
        assert np.all(np.isfinite(v)), name
    # the scenario mix produces nonzero costs and passive fills
    assert np.asarray(info.spread_paid).sum() > 0
    if env.cfg.execution:
        assert np.abs(np.asarray(info.pas_fill)).sum() > 0


def test_participation_limit(run):
    env, params, s0, a, s1, r, info = run
    total = np.abs(np.asarray(info.mkt_fill)) + np.abs(np.asarray(info.pas_fill))
    cap = np.asarray(info.cap)
    np.testing.assert_allclose(cap, float(params.participation) * np.asarray(info.slice_volume), rtol=1e-6)
    assert np.all(total <= cap * (1 + 1e-5) + 1e-6)
    # the cap binds somewhere, so the test is not vacuous
    assert np.any(total >= cap * (1 - 1e-4))


def test_trades_never_raise_gross_above_cap(run):
    """Gross after the step's trades <= max(max_gross, gross before the trades)."""
    env, params, s0, a, s1, r, info = run
    pf0 = np.asarray(params.p0, np.float64) * np.exp(np.asarray(s0.x, np.float64))
    v0 = cash64(s0) + (pos64(s0) * pf0).sum(-1)
    g0 = (np.abs(pos64(s0)) * pf0).sum(-1) / v0
    g1 = np.asarray(info.gross, np.float64)
    bound = np.maximum(float(params.max_gross), g0)
    assert np.all(g1 <= bound * (1 + 1e-5)), float((g1 / bound).max())


def test_gross_cap_binds_during_rebalance():
    """Selling asset 0 is capped by participation while buying 1..3 is not: without the gross check
    the book would reach about 1.36x (the case found in review); with it, buys are scaled down."""
    cfg = make_config("s", execution=False)
    env = XLEnv(cfg)
    params = default_params(cfg)
    s, _ = env.reset(jax.random.key(0), params)
    z = jnp.zeros(4, jnp.float32)
    for k in (1, 2):
        s, _, _, _, info = env.step(s, Action(jnp.array([1.0, 0, 0, 0], jnp.float32), z, z), jax.random.key(k), params)
    s, _, _, _, info = env.step(s, Action(jnp.array([0, 1 / 3, 1 / 3, 1 / 3], jnp.float32), z, z), jax.random.key(5), params)
    fills = np.asarray(info.mkt_fill)
    parent = np.asarray(info.parent)
    assert float(info.gross) <= 1.0 + 1e-5
    assert np.all(np.abs(fills[1:]) < np.abs(parent[1:]))  # buys were trimmed
