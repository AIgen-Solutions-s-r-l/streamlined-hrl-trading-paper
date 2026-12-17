"""Execution model: Almgren-Chriss convention of item M3, queue mechanics, mode consistency."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from envs_xl import Action, XLEnv, default_params, make_config, twap_executor


def _frozen_market(cfg, **kw):
    """sigma = mu = kappa = jumps = spread = 0, deterministic volumes and liquidity, no cap: P_f stays at p0."""
    p = default_params(cfg)
    z5 = jnp.zeros(5, jnp.float32)
    p = p._replace(mu=z5, sigma=z5, kappa=z5, lam=z5, half_spread=jnp.zeros_like(p.half_spread),
                   volume_sd=jnp.float32(0.0), liquidity_sd=jnp.float32(0.0), participation=jnp.float32(1e9),
                   flow_adverse=jnp.float32(0.0))
    return p._replace(**{k: jnp.asarray(v, dtype=getattr(p, k).dtype) for k, v in kw.items()})


def _schedule_run(env, params, w_target, fractions):
    """Run one hour with the 5-minute API; fractions[j] = share of the remaining order sent at slice j."""
    s, _ = env.reset(jax.random.key(0), params)
    infos = []
    for j, f in enumerate(fractions):
        a = Action(jnp.full(env.n, w_target, jnp.float32), jnp.full(env.n, f, jnp.float32), jnp.zeros(env.n, jnp.float32))
        s_prev = s
        s, _, _, _, info = env.step(s, a, jax.random.key(10 + j), params)
        infos.append(info)
        if j == 0:
            ev = np.asarray(s.ev, np.float64)
    return s, infos, ev


def _ac_cost(q, P, khat, ehat):
    """Paper eq. (80) for an acquisition program (M3 convention): sum_t q_t P (khat cum_incl_t + ehat q_t)."""
    cum = np.cumsum(q)
    return float(np.sum(q * P * (khat * cum + ehat * q)))


def test_almgren_chriss_convention():
    cfg = make_config("s", execution=True)
    env = XLEnv(cfg)
    params = _frozen_market(cfg, max_gross=10.0)  # the gross cap must not trim the schedule here
    P = float(params.p0[0])
    khat = float(params.kappa_perm[0] / params.adv[0])
    L = cfg.n_sub
    results = {}
    schedules = {
        "uniform": [1.0 / (L - j) for j in range(L)],
        "front": [0.5] * (L - 1) + [1.0],
    }
    for name, fr in schedules.items():
        s, infos, ev = _schedule_run(env, params, 0.25, fr)
        ehat = float(params.eta) / ev[0]
        q = np.array([float(i.mkt_fill[0]) for i in infos], np.float64)
        X0 = q.sum()
        is_exec = float(infos[-1].is_exec) / env.n  # same program on every asset
        direct = _ac_cost(q, P, khat, ehat)
        # reduced form of eq. (80): kappa_p X0^2 / 2 + (eta + kappa_p / 2) sum q^2
        kp, et = P * khat, P * ehat
        reduced = kp * X0**2 / 2 + (et + kp / 2) * np.sum(q**2)
        np.testing.assert_allclose(direct, reduced, rtol=1e-9)
        np.testing.assert_allclose(is_exec, direct, rtol=2e-3)
        # the value lost by trading equals the cost (P_f is frozen)
        lost = -sum(float(i.trade_dvalue) for i in infos) / env.n
        np.testing.assert_allclose(lost, direct, rtol=2e-3)
        results[name] = (X0, direct)
    # same quantity, and at phi = 0 the uniform schedule is the cheaper one (M3: optimum is uniform)
    np.testing.assert_allclose(results["uniform"][0], results["front"][0], rtol=1e-5)
    assert results["uniform"][1] < results["front"][1]


def test_twap_matches_single_hourly_slice():
    """Temporary impact is normalised by expected slice volume, so TWAP over 12 slices costs the
    same as one hourly slice when nothing binds (and the regime-dependent volume is the same)."""
    out = {}
    for execution in (False, True):
        cfg = make_config("s", execution=execution, init_regime="sideways")
        env = XLEnv(cfg)
        params = _frozen_market(cfg, kappa_perm=np.zeros(4), max_gross=10.0)
        s, _ = env.reset(jax.random.key(0), params)
        w = jnp.full(env.n, 0.25, jnp.float32)
        s, _, _, _, info = env.step_hour(s, w, jax.random.key(1), params, twap_executor)
        out[execution] = (float(info.temp_impact), int(info.regime), np.asarray(s.pos))
    assert out[False][1] == out[True][1]
    np.testing.assert_allclose(out[True][2], out[False][2], rtol=1e-5)
    np.testing.assert_allclose(out[True][0], out[False][0], rtol=1e-4)


def test_exec_and_hourly_share_the_fundamental_path():
    """Given the same per-hour keys, the end-of-hour fundamental is identical in both modes."""
    xs = {}
    for execution in (False, True):
        cfg = make_config("m", execution=execution)
        env = XLEnv(cfg)
        params = default_params(cfg)
        s, _ = env.reset(jax.random.key(3), params)
        step = jax.jit(lambda s, k: env.step_hour(s, jnp.full(env.n, 0.03, jnp.float32), k, params))
        path = []
        for h in range(48):
            s, _, _, _, info = step(s, jax.random.key(100 + h))
            path.append((np.asarray(s.x), int(info.regime)))
        xs[execution] = path
    for (xa, ra), (xb, rb) in zip(xs[False], xs[True]):
        assert ra == rb
        np.testing.assert_array_equal(xa, xb)


def test_queue_position_and_partial_fills():
    cfg = make_config("s", execution=True)
    env = XLEnv(cfg)
    params = _frozen_market(cfg, depth_ratio=1.0, queue_cancel=0.3, participation=0.1)
    s, _ = env.reset(jax.random.key(0), params)
    a = Action(jnp.full(4, 0.25, jnp.float32), jnp.zeros(4, jnp.float32), jnp.ones(4, jnp.float32))
    s, _, _, _, i0 = env.step(s, a, jax.random.key(1), params)
    ev = np.asarray(s.ev)
    # slice 0: posted at the back of a queue equal to expected slice volume; side flow is half the
    # volume (no adverse selection), so nothing fills and the queue ahead shrinks to 0.5 * 0.7 ev
    np.testing.assert_allclose(np.asarray(i0.pas_fill), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(s.queue), 0.35 * ev, rtol=1e-5)
    s, _, _, _, i1 = env.step(s, a, jax.random.key(2), params)
    # slice 1: available = 0.5 ev - 0.35 ev = 0.15 ev, capped by participation 0.1 ev -> partial fill
    np.testing.assert_allclose(np.asarray(i1.pas_fill), 0.1 * ev, rtol=1e-5)
    assert np.all(np.abs(np.asarray(i1.remaining)) > 0)
    # passive fills earn the half spread (zero here) and pay no temporary impact
    assert float(i1.temp_impact) == 0.0


def test_adverse_selection_direction():
    """Passive buys fill more when the slice return is negative (sell flow hits the bid)."""
    cfg = make_config("s", execution=True)
    env = XLEnv(cfg)
    params = default_params(cfg)
    s, _ = env.reset(jax.random.key(0), params)
    s = env._begin_hour(s, jnp.full(4, 0.25, jnp.float32), jax.random.key(5), params)
    fb = np.asarray(s.flow_bid)
    steps = np.diff(np.asarray(s.path), axis=0, prepend=0.0)
    assert np.all((fb > 0.5) == (steps < 0))


def _value64(s, params):
    pf = np.asarray(params.p0, np.float64) * np.exp(np.asarray(s.x, np.float64))
    pos = np.asarray(s.pos, np.float64) + np.asarray(s.pos_lo, np.float64)
    return float(np.asarray(s.cash, np.float64) + np.asarray(s.cash_lo, np.float64) + (pos * pf).sum())


def test_no_gain_from_rounding_small_trades():
    """Tiny purchases ($0.4 each) against $10M cash, then liquidation, at a frozen price: the
    compensated cash keeps every cent, so the round trip cannot end above the start."""
    cfg = make_config("s", execution=True)
    env = XLEnv(cfg)
    params = _frozen_market(cfg, participation=0.1)
    s, _ = env.reset(jax.random.key(0), params)
    v0 = _value64(s, params)
    w = jnp.array([4.8e-7, 0, 0, 0], jnp.float32)
    total_cost = 0.0
    for h, target in enumerate((w, jnp.zeros(4, jnp.float32))):
        s, _, _, _, info = env.step_hour(s, target, jax.random.key(h + 1), params, twap_executor)
        total_cost += -float(info.trade_dvalue)
    assert abs(float(s.pos[0] + s.pos_lo[0])) < 1e-6
    v1 = _value64(s, params)
    assert v1 <= v0 + 1e-6
    np.testing.assert_allclose(v1 - v0, -total_cost, atol=1e-4)


def test_no_round_trip_arbitrage_with_passive_orders():
    """Frozen price, zero spread and fees, large permanent impact, passive orders only, targets that
    alternate between long and short: no sequence ends above the start (each fill pays its own
    permanent impact, M3 convention). A passive fill at the pre-impact price would gain k q^2 P per
    round trip, which this test detects."""
    cfg = make_config("s", execution=True)
    env = XLEnv(cfg)
    params = _frozen_market(cfg, participation=0.1, depth_ratio=0.0, flow_adverse=0.0,
                            kappa_perm=np.full(4, 5.0))
    s, _ = env.reset(jax.random.key(0), params)
    v0 = _value64(s, params)
    step = jax.jit(env.step)
    rng = np.random.default_rng(0)
    worst, filled = -np.inf, 0.0
    for t in range(12 * 20):
        sign = 1.0 if (t // 12) % 2 == 0 else -1.0
        a = Action(jnp.asarray(sign * rng.uniform(0.1, 0.25, 4), jnp.float32), jnp.zeros(4, jnp.float32),
                   jnp.ones(4, jnp.float32))
        s, _, _, _, info = step(s, a, jax.random.key(t), params)
        filled += float(jnp.sum(jnp.abs(info.pas_fill)))
        worst = max(worst, _value64(s, params) - v0)
    assert filled > 0
    assert worst <= 1e-6, worst


def test_hold_target_is_no_trade():
    """Submitting the observed weights as the target produces a zero parent order."""
    cfg = make_config("s", execution=False)
    env = XLEnv(cfg)
    params = default_params(cfg)
    s, obs = env.reset(jax.random.key(0), params)
    s, obs, _, _, _ = env.step(s, Action(jnp.array([0.25, -0.1, 0.0, 0.3], jnp.float32), *env.zero_action()[1:]),
                               jax.random.key(1), params)
    s, obs, _, _, info = env.step(s, Action(obs.weights, *env.zero_action()[1:]), jax.random.key(2), params)
    pos = np.abs(np.asarray(s.pos)) + 1.0
    assert np.all(np.abs(np.asarray(info.parent)) <= 1e-5 * pos)
    assert float(info.spread_paid) < 1e-2


def test_step_hour_equals_twelve_steps():
    """step_hour and the 5-minute API give the same result with an observation-dependent executor."""
    cfg = make_config("m", execution=True)
    env = XLEnv(cfg)
    params = default_params(cfg)

    def executor(obs, j, n_sub):
        aggr = jnp.clip(obs.half_spread * 2e3 + 0.05 * obs.sub_frac + obs.volume * 0.05, 0.0, 1.0)
        return aggr, jnp.clip(1.0 - aggr, 0.0, 1.0)

    target = jnp.linspace(-0.05, 0.05, env.n).astype(jnp.float32)
    s0, obs0 = env.reset(jax.random.key(4), params)
    sa, s, obs = s0, s0, obs0
    for h in range(3):
        key = jax.random.key(50 + h)
        sa, _, ra, _, _ = env.step_hour(sa, target, key, params, executor)
        rsum = 0.0
        for j in range(cfg.n_sub):
            aggr, passive = executor(obs, jnp.int32(j), cfg.n_sub)
            s, obs, r, _, _ = env.step(s, Action(target, aggr, passive), key, params)
            rsum += float(r)
        np.testing.assert_allclose(np.asarray(sa.pos), np.asarray(s.pos), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(float(sa.cash), float(s.cash), rtol=1e-7)
        np.testing.assert_allclose(float(ra), rsum, atol=1e-6)


def test_intrahour_ruin_ends_the_episode():
    cfg = make_config("s", execution=True)
    env = XLEnv(cfg)
    params = _frozen_market(cfg, ruin_frac=0.999)
    s, _ = env.reset(jax.random.key(0), params)
    a = Action(jnp.full(4, 0.25, jnp.float32), jnp.ones(4, jnp.float32), jnp.zeros(4, jnp.float32))
    s, _, _, done, info = env.step(s, a, jax.random.key(1), params)
    # the whole order fills in slice 0 (no cap); its temporary impact costs more than 0.1 % of value
    assert float(info.value) < 0.999 * float(params.v0)
    assert bool(done) and int(s.sub) == 1 and not bool(info.hour_end)


def test_reward_keeps_small_costs():
    """Rewards are log1p of the exact value change: cents of cost on $10M are not rounded away."""
    cfg = make_config("s", execution=True)
    env = XLEnv(cfg)
    params = _frozen_market(cfg, participation=0.1)
    s, _ = env.reset(jax.random.key(0), params)
    v0 = _value64(s, params)
    total = 0.0
    for h, target in enumerate((jnp.array([0.024, 0, 0, 0], jnp.float32), jnp.zeros(4, jnp.float32))):
        s, _, r, _, _ = env.step_hour(s, target, jax.random.key(h + 1), params, twap_executor)
        total += float(r)
    v1 = _value64(s, params)
    assert v1 < v0
    np.testing.assert_allclose(total, np.log(v1 / v0), rtol=1e-3, atol=1e-11)


def test_execution_mechanics_do_not_reveal_the_regime():
    """Expected volume, depth and impact go through a noisy liquidity level; the side-flow response
    uses a regime-free volatility scale. So fills and prices carry regime information only as noisily
    as the observed spread and volume do."""
    from envs_xl.config import DT_HOUR

    cfg = make_config("m", execution=True)
    env = XLEnv(cfg)
    params = default_params(cfg)
    keys = jax.random.split(jax.random.key(0), 400)
    s, _ = env.reset(jax.random.key(1), params)
    plan = jax.jit(jax.vmap(lambda k: env._plan_hour(s, k, params)))(keys)
    reg = np.asarray(plan.regime)
    lev = np.asarray(plan.ev) / (np.asarray(params.adv) / 24.0 / cfg.n_sub)
    ratio = lev / np.asarray(params.volume_regime)[reg][:, None]
    np.testing.assert_allclose(np.log(ratio).std(), float(params.liquidity_sd), rtol=0.05)
    np.testing.assert_allclose(np.asarray(plan.depth) / np.asarray(plan.ev), float(params.depth_ratio), rtol=1e-5)
    steps = np.diff(np.asarray(plan.path, np.float64), axis=1, prepend=0.0)
    sd = float(params.flow_vol_ref) * np.asarray(params.vol_mult) * np.sqrt(DT_HOUR / cfg.n_sub)
    expected = 1.0 / (1.0 + np.exp(float(params.flow_adverse) * steps / sd))
    np.testing.assert_allclose(np.asarray(plan.flow_bid), expected, rtol=1e-4, atol=1e-6)
