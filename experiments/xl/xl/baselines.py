"""Non-RL baselines on N assets (protocol XL-4 and XL-3c; no training, no GPU needed).

* `equal_weight`: equal weights over the eligible assets at L_max, set at the start of every day
  (target units fixed for the day and re-sent every hour until filled); TWAP over the 12 slices
  with execution on.
* `buy_and_hold`: equal-weight target units fixed at the first decision, re-sent until filled,
  then held.
* `cash`: never trades.
* M1's v1 rules (`m1.baselines._target`: ma_5_20, ma_10_50, mean_reversion_z2, momentum_12h,
  random) applied per asset to a sleeve of V0 / N: each asset's sleeve has its own cash (initial
  V0 / N minus everything paid for that asset), so the v1 sizing quirks (targets from current cash,
  minimum trade 0.01 units, buys capped at cash / price) apply per sleeve, as in M1. Orders go
  through the same environment as the learned arms (hourly slice or TWAP).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from . import paths  # noqa: F401
from m1.baselines import _target  # noqa: E402

from .arms import HourRec, hours_of, ARMS, _state_view  # noqa: E402
from .market import MarketEp  # noqa: E402

F32 = jnp.float32
V1_RULES = ("ma_5_20", "ma_10_50", "mean_reversion_z2", "momentum_12h", "random")
BASELINES = ("equal_weight", "buy_and_hold", "cash") + V1_RULES


def twap(so, j, exc):
    L = 12
    a = 1.0 / (L - j.astype(F32))
    return jnp.full_like(so.rem, a), jnp.zeros_like(so.rem), None, exc, None


def rollout(rule: str, ep: MarketEp, key, backend, params_env):
    rc = backend.rc
    env = rc.m1env
    pe = backend.params(ep, params_env)
    hx_all = hours_of(ARMS["hrl2"], ep, backend)
    bs0 = backend.start(ep, pe)
    n = ep.close.shape[-1]
    v0 = backend.marks(bs0, pe)[2]
    ex = twap if rc.execution else None
    sleeve_v0 = v0 / n

    def hour(carry, xs):
        bs, q_fix, cash_s, bought, hold_val, slot_prev, key = carry
        hx, rin = xs
        # state is kept per asset: when a slot changes asset (replay), its fixed quantity is
        # dropped (the replay sells the departed asset) and its sleeve inherits the departed
        # holding's last value as cash (the forced sale's proceeds)
        changed = hx.slot != slot_prev
        q_fix = jnp.where(changed, 0.0, q_fix)
        cash_s = jnp.where(changed, cash_s + hold_val, cash_s)
        bought = bought & ~changed
        pos, px, mid, v, w_act, _ = _state_view(backend, bs, pe)
        key, k1, k2 = jax.random.split(key, 3)
        if rule in ("equal_weight", "buy_and_hold", "cash"):
            ne = jnp.maximum(jnp.sum(hx.elig > 0), 1)
            w_eq = env.max_leverage * (hx.elig > 0) / ne
            if rule == "equal_weight":
                q_fix = jnp.where(hx.step % env.k_spa == 0, w_eq * v / px, q_fix)
            elif rule == "buy_and_hold":
                q_fix = jnp.where(hx.step == 0, w_eq * v / px, q_fix)
            else:
                q_fix = jnp.zeros_like(pos)
            q = q_fix - pos
            q = jnp.where(jnp.abs(q) * px / v > env.done_tol, q, 0.0)
        else:
            u = jax.random.uniform(k1, (n,))
            side = jax.random.bernoulli(k2, 0.5, (n,))
            tgt = jax.vmap(lambda r, c, cs, un, b, uu, sd: _target(rule, r, c, cs, un, b,
                                                                     sleeve_v0, uu, sd))(
                rin, hx.close, cash_s, pos, bought, u, side)
            q = tgt - pos
            q = jnp.where(jnp.abs(q) < env.min_trade_units, 0.0, q)
            q = jnp.where(q > 0, jnp.minimum(q, jnp.maximum(cash_s, 0.0) / hx.close), q)
            q = jnp.where(q < 0, jnp.maximum(q, -pos), q)
            q = jnp.where(jnp.abs(q) > env.min_trade_units, q, 0.0)
            q = q * (hx.elig > 0) - pos * (hx.elig <= 0)  # ineligible slots are sold
        # what is actually sent: item C on targets, scaling only exposure-increasing legs
        target = backend.feasible(bs, pos + q, pe)
        bs2, out, _, _ = backend.hour(bs, target, hx.hkey, pe, ex, None)
        cash_s = cash_s - out.paid.sum(0)
        pos2, px2, _, v2, w2, _ = _state_view(backend, bs2, pe)
        sent = target - pos
        traded = jnp.any(sent != 0).astype(F32)
        hi = HourRec(out.value, jnp.expm1(out.logret), out.logret, out.notional, out.spread,
                     out.impact, out.fee, jnp.sum(out.paid - out.fill * mid) + out.extra_is, w2,
                     target * px / v, jnp.sum(sent != 0).astype(F32), traded, jnp.float32(0.0),
                     pos2, target, out.opp, out.gross, out.ruined, px2)
        carry = (bs2, q_fix, cash_s, bought | (out.fill.sum(0) != 0), pos2 * px2, hx.slot, key)
        return carry, hi

    c0 = (bs0, jnp.zeros(n, F32), jnp.full((n,), sleeve_v0, F32), jnp.zeros(n, bool),
          jnp.zeros(n, F32), ep.slot[0], key)
    _, hi = jax.lax.scan(hour, c0, (hx_all, ep.rules if ep.rules.shape[-1] == 6
                                    else jnp.zeros(ep.close.shape + (6,), F32)))
    return hi


def make_eval(rule: str, backend, params_env):
    """evaluate(ep [E], key) -> HourRec [E, H]."""

    def evaluate(ep: MarketEp, key):
        E = ep.key.shape[0]
        return jax.vmap(lambda e, k: rollout(rule, e, k, backend, params_env))(
            ep, jax.random.split(key, E))

    return evaluate
