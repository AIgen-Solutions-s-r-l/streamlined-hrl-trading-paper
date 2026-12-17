"""Environment backends behind one interface: an hour of trading toward target units.

Every agent of `arms.py` and every baseline talks to the market through:

    bs              = backend.start(ep, params)                 # state at the first decision bar
    px, mid, value  = backend.marks(bs, params)                 # conversion price, arrival price, V
    units           = backend.pos(bs)                           # [N]
    bs, out, exc, aux = backend.hour(bs, target_units, k, ep, params, executor, exc)

`target_units` fixes the hour's parent orders (target - position). In hourly mode the parent is
sent as one market slice at the start of the hour (envs_xl's hourly mode). With execution on, the
hour has 12 five-minute slices and `executor(SliceObs, j, exc) -> (aggr, passive, new_rem, exc,
aux)` acts at every slice (aggr: share of the remaining parent sent as a market order; passive:
share of the rest rested at the touch; `new_rem`, if not None, replaces the remaining parent before
the slice: the flat agent's per-slice retargeting). `out` carries per-slice, per-asset fills and
amounts paid (fees included), so the levels can compute implementation shortfall against their own
decision prices.

`SimBackend` wraps `envs_xl.XLEnv` (pure functions of its state). The real-data replay is
`real.RealBackend` (same interface, slots of the point-in-time top 20).
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from . import paths  # noqa: F401
from envs_xl import Action, XLEnv  # noqa: E402
from envs_xl.config import EnvParams  # noqa: E402
from envs_xl.env import EnvState  # noqa: E402

from .config import RunCfg  # noqa: E402
from .market import MarketEp, env_config, with_switches  # noqa: E402

F32 = jnp.float32
TINY = 1e-12


class SliceObs(NamedTuple):
    """What an executor sees before slice j (envs_xl's convention: at slice 0 the observation from
    before the hour, then the observation after each slice)."""

    rem: jax.Array  # [N] remaining parent of the hour (units)
    pos: jax.Array  # [N] units held
    px: jax.Array  # [N] conversion price (fundamental)
    mid: jax.Array  # [N] mid including own permanent impact
    value: jax.Array  # [] portfolio value
    weights: jax.Array  # [N]
    cash_w: jax.Array  # []
    sub_ret: jax.Array  # [N] last slice log return of the mid
    volume: jax.Array  # [N] last slice volume / regime-free baseline
    half_spread: jax.Array  # [N] last observed half spread


class HourOut(NamedTuple):
    value: jax.Array  # [] after the hour
    logret: jax.Array  # [] log(V_after / V_before) (exact, from the env's reward)
    slice_logret: jax.Array  # [L]
    fill: jax.Array  # [L, N] signed units filled per slice
    paid: jax.Array  # [L, N] signed amount paid per slice, fees included
    notional: jax.Array  # [] traded notional
    spread: jax.Array  # [] half spread paid minus half spread earned
    impact: jax.Array  # [] temporary + own permanent + carried permanent impact
    fee: jax.Array
    opp: jax.Array  # [] opportunity cost of the parent left unfilled at the hour end
    gross: jax.Array  # [] gross exposure / value
    ruined: jax.Array  # [] bool
    rem_end: jax.Array  # [N] unfilled remainder of the hour's parent (before it is dropped)
    mid_end: jax.Array  # [N] mid at the end of the hour
    extra_is: jax.Array  # [] shortfall of fills outside the slots (replay: compulsory exits)
    pos_end: jax.Array  # [N] units after the hour, in the slot layout of the hour's decision
    px_end: jax.Array  # [N] conversion prices after the hour, same layout


Executor = Callable


def feasible_target(pos, target, px, value, cap):
    """Item C on targets without reversing any parent order: long-only target units whose
    exposure-increasing legs are scaled by one common factor so that sum(target * px) <= cap * V.
    Decreasing legs are kept, so a partially executed rebalance never turns a buy into a sale (a
    proportional projection of the whole target vector would; independent review, 2026-12-17)."""
    target = jnp.maximum(jnp.nan_to_num(target), 0.0)
    keep = jnp.minimum(target, pos)  # sells and holds
    inc = jnp.maximum(target - pos, 0.0)  # buys
    room = cap * (1.0 - 1e-6) * jnp.maximum(value, 0.0) - jnp.sum(keep * px)
    add = jnp.sum(inc * px)
    alpha = jnp.clip(room / jnp.maximum(add, TINY), 0.0, 1.0)
    return keep + alpha * inc


class SimBackend:
    """XL simulator. The environment state is jump-started at bar warmup - 1 from the market pass
    (`MarketEp.x_prev` etc.), then one warm-up hour is stepped without trading, so the env clock,
    regime, fundamental and observation buffers at the first decision are those of an env that ran
    from bar 0 (the fundamental is exogenous and nobody traded before)."""

    def __init__(self, rc: RunCfg):
        self.rc = rc
        self.cfg = env_config(rc)
        self.env = XLEnv(self.cfg)
        self.n = self.cfg.n_assets
        self.n_ids = self.n  # asset identities (slots never change asset in the simulator)
        self.L = self.env.L

    # -- keys --------------------------------------------------------------------------------
    def hour_keys(self, ep: MarketEp) -> jax.Array:
        """[warmup + H] per-hour keys: hour i (bar i-1 -> i) uses keys[i - 1], as
        envs_xl.m1_interface.simulate_path."""
        _, k1 = jax.random.split(ep.key)
        return jax.random.split(k1, self.rc.warmup + self.rc.horizon)

    def params(self, ep: MarketEp, params: EnvParams) -> EnvParams:
        return with_switches(params, ep.switches)

    # -- start -------------------------------------------------------------------------------
    def start(self, ep: MarketEp, params: EnvParams) -> EnvState:
        p = self.params(ep, params)
        k0, _ = jax.random.split(ep.key)
        s, _ = self.env.reset(k0, p)
        W = self.rc.warmup
        s = s._replace(t=jnp.int32(W - 1), x=ep.x_prev, regime=ep.reg_prev.astype(jnp.int32),
                       ret_window=jnp.broadcast_to(ep.ret_prev, s.ret_window.shape).astype(F32))
        k = self.hour_keys(ep)[W - 1]
        z = jnp.zeros(self.n, F32)
        if self.cfg.execution:
            s, _, _, _, _ = self.env.step_hour(s, z, k, p)
        else:
            s, _, _, _, _ = self.env.step(s, Action(z, z, z), k, p)
        return s

    # -- state queries ---------------------------------------------------------------------------
    def marks(self, s: EnvState, params: EnvParams):
        v, pf = self.env._value(s, params)
        return pf, pf * (1.0 + s.d), v

    def pos(self, s: EnvState):
        return s.pos + s.pos_lo

    def cash_w(self, s: EnvState, params: EnvParams):
        v, _ = self.env._value(s, params)
        return (s.cash + s.cash_lo) / jnp.where(jnp.abs(v) > TINY, v, TINY)

    def feasible(self, s: EnvState, target_units, params: EnvParams):
        px, _, v = self.marks(s, params)
        return feasible_target(self.pos(s), target_units, px, v, params.max_gross)

    # -- one hour ------------------------------------------------------------------------------
    def hour(self, s: EnvState, target_units, key, params: EnvParams,
             executor: Executor | None = None, exc=None):
        env = self.env
        v, pf = env._value(s, params)
        pos = self.pos(s)
        target_units = feasible_target(pos, target_units, pf, v, params.max_gross)
        w = target_units * pf / jnp.where(jnp.abs(v) > TINY, v, TINY)

        def begin(s):
            # envs_xl's hour start (regime, path, liquidity), then the parent set to exactly
            # target - position: the env's own proportional projection of the target vector, which
            # binds when held positions alone exceed the cap after price moves, would reverse
            # pending orders (review, 2026-12-17). Exposure-increasing fills stay capped by the
            # env's fill check.
            s = env._begin_hour(s, w, key, params)
            parent = target_units - pos
            return s._replace(parent=parent, remaining=parent, w_target=w)

        if not self.cfg.execution:  # envs_xl's hourly step with the exact parent
            ones = jnp.ones(self.n, F32)
            s2 = begin(s)
            s2, r, info = env._slice(s2, ones, jnp.zeros_like(ones), params)
            s2, info, _ = env._end_hour(s2, info, params)
            out = HourOut(value=info.value, logret=r, slice_logret=r[None], fill=s2.filled[None],
                          paid=s2.paid[None], notional=info.notional,
                          spread=info.spread_paid - info.spread_captured,
                          impact=info.temp_impact + info.perm_own + info.perm_carry,
                          fee=info.fees, opp=info.is_opp, gross=info.gross, ruined=s2.ruined,
                          rem_end=info.remaining, mid_end=self.marks(s2, params)[1],
                          extra_is=jnp.float32(0.0), pos_end=self.pos(s2),
                          px_end=self.marks(s2, params)[0])
            return s2, out, exc, None

        obs_pre = env._obs(s, params)
        s = begin(s)
        L = self.L

        def body(carry, j):
            s, exc = carry
            o = env._obs(s, params)
            o = jax.tree_util.tree_map(lambda a, b: jnp.where(j == 0, a, b), obs_pre, o)
            vv, pff = env._value(s, params)
            so = SliceObs(rem=s.remaining, pos=s.pos + s.pos_lo, px=pff, mid=pff * (1.0 + s.d),
                          value=vv, weights=o.weights, cash_w=o.cash_w, sub_ret=o.sub_ret,
                          volume=o.volume, half_spread=o.half_spread)
            aggr, passive, new_rem, exc, aux = executor(so, j, exc)
            if new_rem is not None:
                z = jnp.zeros_like(new_rem)
                s = s._replace(remaining=new_rem, parent=s.filled + new_rem, resting=z, queue=z)
            f0, p0 = s.filled, s.paid
            s, r, info = env._slice(s, aggr, passive, params)
            s = s._replace(sub=jnp.minimum(s.sub + 1, L - 1))
            return (s, exc), (r, info, s.filled - f0, s.paid - p0, aux)

        (s, exc), (rs, infos, dfill, dpaid, aux) = jax.lax.scan(body, (s, exc), jnp.arange(L),
                                                                unroll=self.rc.unroll)
        tot = lambda f: jnp.sum(getattr(infos, f))  # noqa: E731
        last = jax.tree_util.tree_map(lambda a: a[-1], infos)
        rem_end = s.remaining
        s, info, _ = env._end_hour(s, last, params)
        out = HourOut(value=last.value, logret=jnp.sum(rs), slice_logret=rs, fill=dfill,
                      paid=dpaid, notional=tot("notional"),
                      spread=tot("spread_paid") - tot("spread_captured"),
                      impact=tot("temp_impact") + tot("perm_own") + tot("perm_carry"),
                      fee=tot("fees"), opp=info.is_opp, gross=last.gross, ruined=s.ruined,
                      rem_end=rem_end, mid_end=self.marks(s, params)[1], extra_is=jnp.float32(0.0),
                      pos_end=self.pos(s), px_end=self.marks(s, params)[0])
        return s, out, exc, aux
