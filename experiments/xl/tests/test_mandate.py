"""The HRL search's mandate task in the simulator (docs/hrl-search.md, sections 4.3-4.6): account,
settlement, shortfall, controls, arms H and F, and the information, capacity and look-ahead rules.
Small shapes (preset s, 48-hour episodes: two directives) unless a rule needs preset m."""
from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from m1.config import PPOConfig
from m1.market import Normalizer
from xl import marms as MA
from xl import mandate as M
from xl import mtask as T
from xl.backend import SimBackend
from xl.market import Need, env_params, episode_keys, make_market

NORM = Normalizer(jnp.zeros(50), jnp.ones(50))
H48 = 48


@functools.lru_cache(maxsize=None)
def cell(preset="s", horizon=H48, n_envs=2):
    rc = T.task_rc(preset, n_envs=n_envs, horizon=horizon)
    return rc, T.task_params(env_params(rc)), SimBackend(rc)


def eps(rc, pe, n=2, seed=1, feats=True):
    keys = episode_keys(jax.random.PRNGKey(seed), 0, n)
    rcb = dataclasses.replace(rc, n_envs=n)
    return jax.jit(make_market, static_argnames=("rc", "need", "ecfg"))(
        keys, jnp.zeros((n, 4)), rc=rcb, params=pe, need=Need(feats=feats), norm=NORM)


def run(pol, ep, be, pe, mkt_fn=None, tape="mandate", key=0):
    def one(e, k):
        mk = None if mkt_fn is None else mkt_fn(e)
        return T.run_episode(pol, e, k, be, pe, mk, tape)
    return jax.jit(jax.vmap(one))(ep, jax.random.split(jax.random.PRNGKey(key), ep.key.shape[0]))


def small_cfg(**sh):
    """Small shapes; no matched initial pace (calibrated for preset m only)."""
    sh = dict(dict(ppo=PPOConfig(epochs=1, minibatches=2), n_envs=2, init_pace="default"), **sh)
    return MA.ArmsCfg(MA.Shared(**sh))


def nopace(over: dict) -> dict:
    return dict(over, shared=dict(over.get("shared", {}), init_pace="default"))


def first(tree, i=0):
    return jax.tree_util.tree_map(lambda a: a[i], tree)


def constant_prices(pe):
    """No price moves: no drift, diffusion, mean reversion or jumps."""
    z = jnp.zeros_like(pe.sigma)
    return pe._replace(mu=z, sigma=z, kappa=z, lam=z)


# ------------------------------------------------------------------------------------------------
# Settlement (section 4.3)
# ------------------------------------------------------------------------------------------------
def _state_at_hour(rc, pe, be, d):
    ep = first(eps(rc, pe, 1))
    s = be.start(ep, pe)
    s = be.env._plan_hour(s, jax.random.PRNGKey(3), pe)
    # constant prices through the hour's slices; a nonzero prior displacement d; holdings
    s = s._replace(x_hour0=s.x, x_end=s.x, path=jnp.zeros_like(s.path), d=d, sub=jnp.int32(be.L - 1),
                   pos=jnp.full_like(s.pos, 1e4))
    return s


@pytest.mark.parametrize("fee", [0.0, 5e-4])
def test_settlement_is_an_uncapped_market_order_plus_the_worst_of_adjustment(fee):
    rc, pe, be = cell()
    pe = pe._replace(taker_fee=jnp.float32(fee))
    env = be.env
    d = jnp.array([3e-3, -2e-3, 1e-3, 5e-4], jnp.float32)
    s = _state_at_hour(rc, pe, be, d)
    _, pf = env._value(s, pe)
    r = jnp.array([4000.0, -2500.0, 1500.0, -800.0], jnp.float32)
    side = jnp.sign(r)
    # the ordinary market order: envs_xl's slice with aggr = 1, no participation cap, no gross check
    pe_unc = pe._replace(participation=jnp.float32(1e12), max_gross=jnp.float32(1e12))
    m = s._replace(parent=r, remaining=r, resting=jnp.zeros(4), queue=jnp.zeros(4))
    m2, _, info = env._slice(m, jnp.ones(4), jnp.zeros(4), pe_unc)
    np.testing.assert_allclose(np.asarray(info.mkt_fill), np.asarray(r))  # nothing capped
    cash_mkt = float((m2.cash + m2.cash_lo) - (s.cash + s.cash_lo))
    # settlement at constant prices with B = P_f: exactly that order
    s2, st = T.settle(env, s, r, pf, side, pe)
    cash_set = float((s2.cash + s2.cash_lo) - (s.cash + s.cash_lo))
    assert cash_set == pytest.approx(cash_mkt, rel=1e-6, abs=1e-2)
    np.testing.assert_allclose(np.asarray(s2.d), np.asarray(m2.d), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(np.asarray(be.pos(s2)), np.asarray(be.pos(m2)), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(st["timing"]), 0.0, atol=1e-6)
    # per asset: C_settle = what the market order paid beyond r x P_f (spread, impact, carried d, fee)
    paid = np.asarray(m2.paid - m.paid)
    np.testing.assert_allclose(np.asarray(st["c_settle"]), paid - np.asarray(r * pf), rtol=1e-4, atol=1e-2)
    # prices moved against every remainder (arrival better than now): the order at P_settle = B
    B = pf * (1.0 - 0.01 * side)  # buys arrived 1 % lower, sells 1 % higher
    s3, st3 = T.settle(env, s, r, B, side, pe)
    np.testing.assert_allclose(np.asarray(st3["p_settle"]), np.asarray(pf), rtol=1e-7)
    # prices moved in favour of every remainder: the remainder pays the arrival price, never gains
    B = pf * (1.0 + 0.01 * side)
    s4, st4 = T.settle(env, s, r, B, side, pe)
    np.testing.assert_allclose(np.asarray(st4["p_settle"]), np.asarray(B), rtol=1e-7)
    np.testing.assert_allclose(np.asarray(st4["timing"]), 0.0, atol=1e-6)
    # cash of the adjusted order = the ordinary order scaled by P_settle / P_f (the worst-of price)
    scale = np.asarray(B / pf, np.float64)
    want = -(paid * scale).sum()
    got = float((s4.cash + s4.cash_lo) - (s.cash + s.cash_lo))
    assert got == pytest.approx(want, rel=1e-5)


def test_a_remainder_can_never_gain_from_a_price_move():
    rc, pe, be = cell()
    s = _state_at_hour(rc, pe, be, jnp.zeros(4))
    _, pf = be.env._value(s, pe)
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = jnp.asarray(rng.normal(0, 3000, 4), jnp.float32)
        B = pf * jnp.asarray(np.exp(rng.normal(0, 0.05, 4)), jnp.float32)
        _, st = T.settle(be.env, s, r, B, jnp.sign(r), pe)
        side = np.sign(np.asarray(r))
        ps = np.asarray(st["p_settle"])
        assert np.all(side * (ps - np.asarray(B)) >= -1e-4)  # never better than arrival
        assert np.all(side * (ps - np.asarray(pf)) >= -1e-4)  # never better than now
        assert np.all(np.asarray(st["timing"]) >= -1e-3)


# ------------------------------------------------------------------------------------------------
# Disposition, costs counted once, one tape, fills within the remainder
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def batch_s():
    """A tight participation cap, so that remainders are left and settled."""
    rc, pe, be = cell()
    pe = pe._replace(participation=jnp.float32(0.002))
    return rc, pe, be, eps(rc, pe, 2)


@pytest.fixture(scope="module")
def all_runs(batch_s):
    rc, pe, be, ep = batch_s
    cfg = small_cfg()
    h, f, _ = MA.make_arms(cfg, be.n)
    out = {c: run(T.control(c), ep, be, pe)[0] for c in T.CONTROLS}
    for arm in (h, f):
        p = arm.init(jax.random.PRNGKey(7))
        out[arm.name] = run(arm.policy(p, rc.horizon, be.L, False), ep, be, pe,
                            lambda e: MA.market_inputs(e, cfg))[0]
    return out


def test_every_unit_is_filled_or_settled_exactly_once_and_holdings_follow_the_tape(batch_s, all_runs):
    rc, pe, be, ep = batch_s
    for name, out in all_runs.items():
        p = out.parents
        q = np.asarray(p.q, np.float64)
        np.testing.assert_allclose(np.asarray(p.filled) + np.asarray(p.settled), q,
                                   rtol=1e-4, atol=1e-2, err_msg=name)
        np.testing.assert_allclose(np.asarray(out.pos_end), np.asarray(out.u_ref_end), rtol=1e-4,
                                   atol=1e-2, err_msg=name)
        assert (np.sign(np.asarray(p.filled)) * np.sign(q) >= 0).all(), name  # never reversed
        assert (np.abs(np.asarray(p.filled)) <= np.abs(q) * (1 + 1e-5) + 1e-3).all(), name
        assert not bool(out.gross_bound.any()) and not bool(out.bad.any()), name


def test_costs_are_counted_once(batch_s, all_runs):
    """Account cash out = tape notional + sum of shortfalls, so no cost is missed or doubled; the
    cost and timing parts add up to the shortfall."""
    rc, pe, be, ep = batch_s
    v0 = float(pe.v0)
    for name, out in all_runs.items():
        p = out.parents
        q, B = np.asarray(p.q, np.float64), np.asarray(p.B, np.float64)
        S = np.asarray(p.S, np.float64)
        cash_out = v0 - np.asarray(out.cash_end, np.float64)
        want = (q * B).reshape(2, -1).sum(1) + S.reshape(2, -1).sum(1)
        # float32 accounts (about 1e-7 of the notional per operation); far below the costs, and
        # below the settlements' costs, so a component counted twice or missed would show
        tol = 4.0 + 1e-6 * np.abs(q * B).reshape(2, -1).sum(1)
        assert (np.abs(cash_out - want) <= tol).all(), (name, cash_out - want, tol)
        if name in ("twap", "hourly", "H", "F"):
            assert (np.asarray(p.c_settle).reshape(2, -1).sum(1) > 3 * tol).all(), name
        np.testing.assert_allclose(np.asarray(p.cost) + np.asarray(p.timing), S, rtol=1e-5, atol=1e-2)
        assert S.sum() != 0


def test_one_tape_for_every_arm_and_control(all_runs):
    ref = all_runs["twap"].parents
    for name, out in all_runs.items():
        for f in ("q", "B", "v_ref", "deadline", "issue"):
            np.testing.assert_array_equal(np.asarray(getattr(out.parents, f)),
                                          np.asarray(getattr(ref, f)), err_msg=f"{name}.{f}")


def test_tape_is_the_reference_portfolio_of_the_generator(batch_s, all_runs):
    rc, pe, be, ep = batch_s
    p = first(all_runs["twap"].parents)
    e = first(ep)
    dk = M.directive_key_sim(e.key)
    u = np.zeros(be.n)
    cash = float(pe.v0)
    for k in range(T.n_directives(rc.horizon)):
        w, _, D = M.draw_directive(dk, k, jnp.ones(be.n, bool))
        B = np.asarray(p.B[k], np.float64)
        v = cash + (u * B).sum()
        q = np.asarray(w, np.float64) * v / B - u
        np.testing.assert_allclose(np.asarray(p.q[k]), q, rtol=2e-4, atol=1e-2)
        assert int(p.deadline[k]) == int(D)
        u, cash = u + q, cash - (q * B).sum()


def test_fills_never_exceed_or_reverse_the_remainder_even_for_a_greedy_executor(batch_s):
    rc, pe, be, ep = batch_s
    greedy = T.Policy(lambda n: (), lambda pc, mh, k: (jnp.full_like(mh.rem, 5.0), pc, None),
                      lambda pc, ms, k: (jnp.full_like(ms.rem, 3.0), jnp.full_like(ms.rem, 2.0), pc, None))
    out, _, _ = run(greedy, ep, be, pe)
    rf = np.asarray(out.steps.rem_frac)  # [E, H, L, N]
    act = np.asarray(out.steps.active)
    assert (rf[act] <= 1.0 + 1e-6).all() and (rf >= 0).all()
    st = rf.reshape(rf.shape[0], -1, rf.shape[-1])
    a = act.reshape(st.shape)
    both = a[:, 1:] & a[:, :-1]
    H, L = rf.shape[1], rf.shape[2]
    new_parent = np.zeros((H, L), bool)
    new_parent[::M.DIRECTIVE_EVERY_H, 0] = True  # a new directive's first slice
    both &= ~new_parent.reshape(-1)[1:][None, :, None]
    assert (np.diff(st, axis=1)[both] <= 1e-6).all()  # the remainder never grows inside a window
    p = out.parents
    assert (np.sign(np.asarray(p.filled)) * np.sign(np.asarray(p.q)) >= 0).all()


def test_gross_scaling_is_detected_from_the_slices_own_requests():
    """The detector rebuilds envs_xl's requests before its gross check: without a binding cap they
    equal the fills exactly (no flag, for any mix of market and passive orders); a cap that scales
    a buy is flagged even when a passive sale elsewhere ends the slice below the cap."""
    rc, pe, be = cell()
    env = be.env
    ep = first(eps(rc, pe, 1))
    s = be.start(ep, pe)
    s = env._plan_hour(s, jax.random.PRNGKey(3), pe)
    rng = np.random.default_rng(1)
    for _ in range(10):
        R = jnp.asarray(rng.normal(0, 3e3, 4), jnp.float32)
        st = s._replace(parent=R, remaining=R, pos=jnp.full(4, 2e3, jnp.float32),
                        sub=jnp.int32(rng.integers(0, be.L)))
        a, p_ = (jnp.asarray(rng.uniform(size=4), jnp.float32) for _ in range(2))
        _, _, info = env._slice(st, a, p_, pe._replace(max_gross=jnp.float32(1e6)))
        assert not bool(T.gross_scaled(st, a, p_, info, pe._replace(max_gross=jnp.float32(1e6))))
    # holdings near the cap: a buy of asset 0 is scaled, a resting sale of asset 1 lowers the gross
    v, pf = env._value(s, pe)
    pos = jnp.array([0.0, 1.0, 0.0, 0.0], jnp.float32) * 0.95 * v / pf
    R = jnp.array([0.3, -0.9, 0.0, 0.0], jnp.float32) * v / pf
    st = s._replace(pos=pos, cash=v - jnp.sum(pos * pf), cash_lo=jnp.float32(0.0), parent=R,
                    remaining=R, resting=jnp.zeros(4), queue=jnp.zeros(4), depth=jnp.zeros(4),
                    sub=jnp.int32(0))
    pe1 = pe._replace(max_gross=jnp.float32(1.0), participation=jnp.float32(1e9))
    a, p_ = jnp.array([1.0, 0.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0, 0.0])
    _, _, info = env._slice(st, a, p_, pe1)
    assert abs(float(info.mkt_fill[0])) < 0.3 * float(v / pf[0]) * 0.99  # the buy was scaled
    assert float(info.gross) < 1.0  # and the slice ends below the cap
    assert bool(T.gross_scaled(st, a, p_, info, pe1))


def test_gross_cap_binding_is_flagged_on_episodes():
    rc, pe, be = cell()
    ep = eps(rc, pe, 1)
    pol = T.control("immediate")
    out, _, _ = run(pol, ep, be, pe._replace(max_gross=jnp.float32(0.6)))
    assert bool(out.gross_bound.all())
    out, _, _ = run(pol, ep, be, pe)
    assert not bool(out.gross_bound.any())


def test_episode_must_hold_whole_directives():
    rc, pe, be = cell(horizon=36)
    rc0, pe0, be0 = cell()
    ep = first(eps(rc0, pe0, 1))
    with pytest.raises(ValueError):
        T.run_episode(T.control("twap"), ep, jax.random.PRNGKey(0), be, pe)


def test_gross_cap_binding_is_flagged(batch_s):
    rc, pe, be, ep = batch_s
    out, _, _ = run(T.control("immediate"), ep, be, pe._replace(max_gross=jnp.float32(0.3)))
    assert bool(out.gross_bound.all())
    out, _, _ = run(T.control("immediate"), ep, be, pe)
    assert not bool(out.gross_bound.any()) and float(out.max_gross.max()) < 1.5


def test_equal_weight_tape():
    rc, pe, be = cell()
    ep = eps(rc, pe, 1)
    out, _, _ = run(T.control("twap"), ep, be, pe, tape="equal_weight")
    p = first(out.parents)
    w = np.asarray(p.q[0] * p.B[0] / p.v_ref[0])
    np.testing.assert_allclose(w, 1.0 / be.n, rtol=1e-5)
    main, _, _ = run(T.control("twap"), ep, be, pe)
    np.testing.assert_array_equal(np.asarray(p.deadline), np.asarray(first(main.parents).deadline))


# ------------------------------------------------------------------------------------------------
# Controls against hand-computed schedules
# ------------------------------------------------------------------------------------------------
def _fills(out, e=0):
    """[H, L, N] units filled per slice, from the remaining fraction."""
    st = out.steps
    rf = np.asarray(st.rem_frac[e], np.float64)
    act = np.asarray(st.active[e])
    p = first(out.parents, e)
    k = (np.arange(rf.shape[0]) // M.DIRECTIVE_EVERY_H)
    qabs = np.abs(np.asarray(p.q, np.float64))[k][:, None, :]
    rem = np.where(act, rf * qabs, 0.0)
    prev = np.concatenate([np.zeros((1,) + rem.shape[1:]), rem[:-1]], 0)
    before = np.concatenate([prev[:, -1:], rem[:, :-1]], 1)  # remaining before each slice
    issue = (np.arange(rf.shape[0]) % M.DIRECTIVE_EVERY_H == 0)[:, None, None]
    first_slice = (np.arange(rf.shape[1]) == 0)[None, :, None]
    before = np.where(issue & first_slice, qabs, before)
    return np.where(act, before - rem, 0.0), qabs, act


def test_controls_follow_their_hand_computed_schedules():
    rc, pe, be = cell()
    # liquidity never binds: no participation cap, passive orders never reach the front
    pe = pe._replace(participation=jnp.float32(1e9), depth_ratio=jnp.float32(1e9))
    ep = eps(rc, pe, 1)
    L = be.L
    for name in T.CONTROLS:
        out, _, _ = run(T.control(name), ep, be, pe)
        fills, qabs, act = _fills(out)
        p = first(out.parents)
        np.testing.assert_allclose(np.asarray(p.settled), 0.0, atol=1e-2 * np.abs(np.asarray(p.q)).max())
        for k in range(T.n_directives(rc.horizon)):
            D = int(p.deadline[k])
            hrs = slice(24 * k, 24 * k + D)
            got = fills[hrs]  # [D, L, N]
            qk = qabs[24 * k, 0]
            want = np.zeros_like(got)
            if name == "twap":
                want[:] = qk / (D * L)
            elif name == "immediate":
                want[0, 0] = qk
            elif name == "hourly":
                want[:, 0] = qk / D
            else:  # passive-first: nothing fills passively here, the last 3 slices catch up
                want[:, L - 3:] = qk / D / 3
            np.testing.assert_allclose(got, want, rtol=2e-3, atol=1e-3 * qk.max(), err_msg=f"{name} k={k}")
            assert np.all(fills[24 * k + D:24 * (k + 1)] == 0.0)  # nothing between windows


def test_hourly_slice_resends_what_the_cap_leaves_within_the_hour():
    rc, pe, be = cell()
    ep = eps(rc, pe, 1)
    out, _, _ = run(T.control("hourly"), ep, be, pe._replace(participation=jnp.float32(0.02)))
    fills, qabs, act = _fills(out)
    p = first(out.parents)
    D = int(p.deadline[0])
    hour_tot = fills[:D].sum(1)  # [D, N]
    assert (fills[:D, 1:].sum() > 0)  # re-sent at later slices
    # never more than the hour's quantity R / h
    rem = qabs[0, 0].copy()
    for h in range(D):
        assert (hour_tot[h] <= rem / (D - h) * (1 + 1e-4) + 1e-3).all()
        rem = rem - hour_tot[h]


# ------------------------------------------------------------------------------------------------
# Cost scaling
# ------------------------------------------------------------------------------------------------
def test_cost_scale_doubles_every_cost_component_and_nothing_else():
    rc, pe, be = cell()
    p2 = T.cost_scale(pe, 2.0)
    for f in pe._fields:
        a, b = np.asarray(getattr(pe, f)), np.asarray(getattr(p2, f))
        if f in ("eta", "kappa_perm", "half_spread", "taker_fee", "maker_fee"):
            np.testing.assert_allclose(b, 2 * a)
        else:
            np.testing.assert_array_equal(a, b, err_msg=f)
    pe = constant_prices(pe)._replace(participation=jnp.float32(1e9), taker_fee=jnp.float32(3e-4))
    ep = eps(rc, pe, 1)
    o1, _, _ = run(T.control("twap"), ep, be, pe)
    o2, _, _ = run(T.control("twap"), ep, be, T.cost_scale(pe, 2.0))
    c1, c2 = np.asarray(o1.parents.cost, np.float64), np.asarray(o2.parents.cost, np.float64)
    f1, f2 = np.asarray(o1.parents.fee, np.float64), np.asarray(o2.parents.fee, np.float64)
    np.testing.assert_allclose(c2.sum(), 2 * c1.sum(), rtol=1e-3)
    np.testing.assert_allclose(f2.sum(), 2 * f1.sum(), rtol=1e-3)
    np.testing.assert_allclose(np.asarray(o1.parents.timing), 0.0, atol=1e-2)


# ------------------------------------------------------------------------------------------------
# Arms: information, capacity, override, re-evaluation, look-ahead
# ------------------------------------------------------------------------------------------------
def _random_hour_slice(n, m, key=0):
    rng = np.random.default_rng(key)
    v = lambda *s: jnp.asarray(rng.normal(size=s), jnp.float32)  # noqa: E731
    pos = lambda *s: jnp.asarray(rng.uniform(0.5, 2.0, size=s), jnp.float32)  # noqa: E731
    mh = T.MHour(h=jnp.int32(30), fresh=jnp.bool_(False), hours_left=jnp.int32(5),
                 is_dl=jnp.bool_(False), active=jnp.asarray(rng.uniform(size=n) > 0.3), q=v(n) * 100,
                 B=pos(n) * 100, rem=v(n) * 50, v_ref=jnp.float32(1e7), pos=v(n), px=pos(n) * 100,
                 mid=pos(n) * 100, value=jnp.float32(1e7), weights=v(n), cash_w=jnp.float32(0.3),
                 half_spread=pos(n) * 1e-4, close=pos(n) * 100, volume=pos(n) * 1e6,
                 sigma=pos(n) * 1e-2, ret=v(n) * 1e-2, mkt=v(n, m))
    ms = T.MSlice(j=jnp.int32(4), hour=mh, rem=v(n) * 40, qty_h=v(n) * 10, rem_h=v(n) * 5, pos=v(n),
                  px=pos(n) * 100, mid=pos(n) * 100, value=jnp.float32(1e7), sub_ret=v(n) * 1e-3,
                  volume=pos(n), half_spread=pos(n) * 1e-4)
    return mh, ms


def test_f_never_sees_less_than_h():
    n, m = 20, 50
    mh, ms = _random_hour_slice(n, m)
    f_step = dict(MA.f_step_parts(ms, 12))
    f_hour = dict(MA.f_hourly_parts(mh, 168))
    seen = 0
    for name, val in MA.lower_parts(ms, 12):
        if name in MA.H_DECISIONS:
            continue
        np.testing.assert_array_equal(np.asarray(f_step[name]), np.asarray(val), err_msg=name)
        seen += 1
    for allot in (None, ms.qty_h):  # the top level and a level below another
        for name, val in MA.upper_parts(mh, 168, allot):
            if name in MA.H_DECISIONS:
                continue
            np.testing.assert_array_equal(np.asarray(f_hour[name]), np.asarray(val), err_msg=name)
            seen += 1
    assert seen > 20
    assert set(MA.H_DECISIONS) & (set(f_step) | set(f_hour)) == set()
    # and F's network input is exactly [step part ; hourly part]
    cfg = MA.ArmsCfg()
    d = MA.obs_dims(cfg, n)
    _, f, info = MA.make_arms(cfg, n)
    p = f.init(jax.random.PRNGKey(0))
    assert p["f"]["emb"]["w"].shape[0] == d["f_step"] + d["f_hourly"]


@pytest.mark.parametrize("over", [dict(), dict(h=dict(cadences=[6, 1], upper_hidden=[64, 64])),
                                  dict(shared=dict(net="mlp")), dict(shared=dict(inputs="none"))])
@pytest.mark.parametrize("n", [4, 20])
def test_parameter_counts_within_five_percent(over, n):
    cfg = MA.cfg_from_dict(nopace(over))
    h, f, info = MA.make_arms(cfg, n)
    ch = MA.n_params(h.init(jax.random.PRNGKey(0)))
    cf = MA.n_params(f.init(jax.random.PRNGKey(0)))
    assert ch == info["h_params"] and cf == info["f_params"]
    assert abs(cf - ch) <= 0.05 * ch
    bad = dataclasses.replace(cfg, f=MA.FCfg(hidden=8))
    with pytest.raises(ValueError):
        MA.f_hidden(bad, n)


def test_parity_list_names_every_field_and_both_arms():
    cfg = MA.cfg_from_dict(dict(shared=dict(lambda_speed=0.1), h=dict(lower_hidden=48)))
    rows = {r["field"]: r for r in MA.parity_list(cfg, 4)}
    assert set(f"shared.{f.name}" for f in dataclasses.fields(MA.Shared)) <= set(rows)
    assert rows["shared.lambda_speed"]["changed"] and rows["shared.lambda_speed"]["F"].startswith("applied")
    assert rows["h.lower_hidden"]["changed"] and "hierarchy" in rows["h.lower_hidden"]["F"]
    assert "parameters" in rows["f.hidden"]["F"]


def _floor_params(arm, key=0):
    """Policies whose every share is ~0 (actor bias -20): only the override trades."""
    p = arm.init(jax.random.PRNGKey(key))
    return {lv: dict(v, a=dict(v["a"], b=v["a"]["b"] - 20.0)) for lv, v in p.items()}


@pytest.mark.parametrize("cadences", [(1,), (4, 1)])
@pytest.mark.parametrize("name", ["H", "F"])
def test_deadline_override_is_the_same_for_h_and_f(name, cadences):
    rc, pe, be = cell()
    pe = pe._replace(participation=jnp.float32(1e9), depth_ratio=jnp.float32(1e9))
    ep = eps(rc, pe, 1)
    cfg = dataclasses.replace(small_cfg(), h=MA.HCfg(cadences, (64,) * len(cadences)))
    arms = dict(zip(("H", "F"), MA.make_arms(cfg, be.n)[:2]))
    arm = arms[name]
    out, _, _ = run(arm.policy(_floor_params(arm), rc.horizon, be.L, True), ep, be, pe,
                    lambda e: MA.market_inputs(e, cfg))
    fills, qabs, act = _fills(out)
    p = first(out.parents)
    for k in range(T.n_directives(rc.horizon)):
        D = int(p.deadline[k])
        before = fills[24 * k: 24 * k + D - 1]
        assert np.abs(before).max() <= 1e-6 * qabs[24 * k].max()  # nothing traded before the last hour
        last = fills[24 * k + D - 1]  # [L, N]: the TWAP pace over the deadline hour
        np.testing.assert_allclose(last, np.broadcast_to(qabs[24 * k, 0] / be.L, last.shape),
                                   rtol=1e-3, atol=1e-3 * qabs[24 * k].max())
    np.testing.assert_allclose(np.asarray(p.settled), 0.0, atol=1e-2 * np.abs(np.asarray(p.q)).max())


@pytest.mark.parametrize("over", [dict(), dict(h=dict(cadences=[6, 1], upper_hidden=[32, 32])),
                                  dict(shared=dict(net="mlp"))])
def test_ppo_re_evaluation_matches_the_rollout(over):
    """The sequences PPO re-evaluates (from a zero state; F's hourly part embedded once per hour)
    give the rollout's log-probabilities and values, for every level."""
    rc, pe, be = cell()
    ep = first(eps(rc, pe, 1))
    cfg = MA.cfg_from_dict(dict(over, shared=dict(over.get("shared", {}), n_envs=2, init_pace="default",
                                                  ppo=dict(epochs=1, minibatches=2))))
    for arm in MA.make_arms(cfg, be.n)[:2]:
        p = arm.init(jax.random.PRNGKey(1))
        out, ah, as_ = jax.jit(lambda e: T.run_episode(arm.policy(p, rc.horizon, be.L, False), e,
                                                       jax.random.PRNGKey(2), be, pe,
                                                       MA.market_inputs(e, cfg)))(ep)
        trs = MA.trajectories(arm, out.steps, ah, as_, cfg.shared)
        for lv, tr in trs.items():
            obs = tr.obs
            if lv == "f":
                obs = MA.SplitObs(obs.step, jnp.broadcast_to(obs.hourly, (obs.step.shape[0],) + obs.hourly.shape))
            else:
                obs = obs if obs.ndim == 3 else obs[None]
            mean, log_std, v = MA.level_apply(arm, lv, be.L)(p[lv], obs)
            act = tr.act if tr.act.ndim == 3 else tr.act[None]
            lp = MA.gaussian_logp(mean, log_std, act)
            np.testing.assert_allclose(np.asarray(lp).reshape(-1), np.asarray(tr.logp).reshape(-1),
                                       rtol=1e-4, atol=2e-3, err_msg=f"{arm.name}/{lv}")
            np.testing.assert_allclose(np.asarray(v).reshape(-1), np.asarray(tr.value).reshape(-1),
                                       rtol=1e-4, atol=2e-4, err_msg=f"{arm.name}/{lv}")


def test_no_look_ahead_future_keys_and_market_arrays_do_not_change_earlier_decisions():
    rc, pe, be = cell()
    ep = first(eps(rc, pe, 1))
    cfg = small_cfg()
    t0 = 30
    for arm in MA.make_arms(cfg, be.n)[:2]:
        p = arm.init(jax.random.PRNGKey(4))
        pol = arm.policy(p, rc.horizon, be.L, True)
        hx = T.hours_of(ep, be, MA.market_inputs(ep, cfg))
        fut = jnp.arange(rc.horizon) >= t0
        g = lambda a, c: jnp.where(fut.reshape((-1,) + (1,) * (a.ndim - 1)), a * c + 0.37, a)  # noqa: E731
        hx2 = hx._replace(hkey=jnp.where(fut[:, None], jax.random.split(jax.random.PRNGKey(99), rc.horizon),
                                         hx.hkey),
                          close=g(hx.close, 1.3), volume=g(hx.volume, 0.2), sigma=g(hx.sigma, 3.0),
                          ret=g(hx.ret, -1.0), mkt=g(hx.mkt, 2.0))
        f = jax.jit(lambda h: T.run_episode(pol, ep, jax.random.PRNGKey(5), be, pe, None, "mandate", h))
        o1, ah1, as1 = f(hx)
        o2, ah2, as2 = f(hx2)
        a1, a2 = np.asarray(as1[1]), np.asarray(as2[1])  # slice actions [H, L, N, 2]
        np.testing.assert_array_equal(a1[:t0], a2[:t0], err_msg=arm.name)
        assert not np.array_equal(a1[t0:], a2[t0:])  # the perturbation reaches later decisions
        r1, r2 = np.asarray(o1.steps.rem_frac), np.asarray(o2.steps.rem_frac)
        np.testing.assert_array_equal(r1[:t0], r2[:t0])
        if arm.name == "H":
            np.testing.assert_array_equal(np.asarray(ah1[0][1])[:t0], np.asarray(ah2[0][1])[:t0])


def test_the_hours_own_plan_never_reaches_its_first_decisions():
    """Perturb only the market plan of hour t0 on (its key): the hour-level decision at t0 and the
    first slice's decision, made before or at the hour's start, are unchanged."""
    rc, pe, be = cell()
    ep = first(eps(rc, pe, 1))
    cfg = small_cfg()
    t0 = 30
    for arm in MA.make_arms(cfg, be.n)[:2]:
        p = arm.init(jax.random.PRNGKey(4))
        pol = arm.policy(p, rc.horizon, be.L, True)
        hx = T.hours_of(ep, be, MA.market_inputs(ep, cfg))
        fut = jnp.arange(rc.horizon) >= t0
        hx2 = hx._replace(hkey=jnp.where(fut[:, None], jax.random.split(jax.random.PRNGKey(98),
                                                                        rc.horizon), hx.hkey))
        f = jax.jit(lambda h: T.run_episode(pol, ep, jax.random.PRNGKey(5), be, pe, None, "mandate", h))
        (_, ah1, as1), (_, ah2, as2) = f(hx), f(hx2)
        a1, a2 = np.asarray(as1[1]), np.asarray(as2[1])
        np.testing.assert_array_equal(a1[:t0 + 1, 0], a2[:t0 + 1, 0], err_msg=arm.name)
        assert not np.array_equal(a1[t0:, 1:], a2[t0:, 1:])
        if arm.name == "H":
            np.testing.assert_array_equal(np.asarray(ah1[0][1])[:t0 + 1], np.asarray(ah2[0][1])[:t0 + 1])


def test_one_ppo_iteration_of_each_arm_is_finite():
    rc, pe, be = cell(n_envs=2)
    ep = eps(rc, pe, 2)
    cfg = small_cfg(slice_assets=2)
    for arm in MA.make_arms(cfg, be.n)[:2]:
        pk = jnp.stack([jax.random.PRNGKey(0), jax.random.PRNGKey(1)])
        lr = jnp.full((2,), 3e-4)
        params, opt = jax.jit(jax.vmap(MA.make_init(arm)))(pk, lr)
        upd = jax.jit(jax.vmap(MA.make_update(arm, be, pe), in_axes=(0, 0, None, 0, None, 0)))
        p2, _, log = upd(params, opt, ep, pk, jnp.int32(0), lr)
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(p2))
        assert np.isfinite(np.asarray(log["train_is_bp"])).all()
        changed = any(not np.array_equal(np.asarray(a), np.asarray(b))
                      for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(p2)))
        assert changed


# ------------------------------------------------------------------------------------------------
# Measures
# ------------------------------------------------------------------------------------------------
def test_measures_hand_computed():
    d = dict(q=np.array([10.0, -5.0, 0.0, 2.0]), notional=np.array([1000.0, 500.0, 0.0, 200.0]),
             S=np.array([1.0, 0.5, 7.0, -0.1]), cost=np.array([0.8, 0.5, 7.0, 0.1]),
             timing=np.array([0.2, 0.0, 0.0, -0.2]), fee=np.array([0.1, 0.05, 0.0, 0.0]),
             unfilled=np.array([10.0, 0.0, 0.0, 20.0]), adv=np.array([3.0, 1.0, 9.0, 2.0]),
             directive=np.array([0, 0, 1, 1]), asset=np.array([0, 1, 0, 1]),
             dev=np.zeros(4), slices=np.ones(4))
    d["scored"] = d["q"] != 0
    assert T.pooled_is(d) == pytest.approx(1e4 * 1.4 / 1700)
    assert T.pooled_is(d, ex_fee=True) == pytest.approx(1e4 * 1.25 / 1700)
    np.testing.assert_allclose(T.directive_is(d), [1e4 * 1.5 / 1500, 1e4 * -0.1 / 200])
    assert T.unfilled_frac(d) == pytest.approx(30 / 1700)
    np.testing.assert_array_equal(T.adv_terciles(d), [2, 0, -1, 1])
    assert T.mre(5.0) == 1.0 and T.mre(30.0) == pytest.approx(3.0)
    x = np.arange(100, dtype=float)
    assert T.cvar95(x) == pytest.approx(x[95:].mean())


def test_eltra_inputs_have_the_shape_the_arms_expect():
    rc, pe, be = cell()
    ep = eps(rc, pe, 1, feats=False)
    ep = ep._replace(skb=jnp.zeros(ep.close.shape + (8,), jnp.float32) + 0.1)
    cfg = MA.cfg_from_dict(dict(shared=dict(inputs="eltra", n_envs=2, init_pace="default")))
    for arm in MA.make_arms(cfg, be.n)[:2]:
        p = arm.init(jax.random.PRNGKey(0))
        out, _, as_ = run(arm.policy(p, rc.horizon, be.L, True), ep, be, pe,
                          lambda e: MA.market_inputs(e, cfg))
        assert np.isfinite(np.asarray(as_[1])).all() and not bool(out.bad.any())
