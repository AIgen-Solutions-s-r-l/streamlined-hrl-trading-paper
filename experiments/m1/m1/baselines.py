"""The six v1 rule-based strategies (AlphaPulse @ 7e29554d, experiments/baselines.py) in JAX,
plus a cash baseline (never trades).

The signal logic and the v1 position-sizing quirks are kept: targets are in units and computed
from *current cash* (e.g. MA crossover: target = 0.8 cash / price), so a rule that already holds
the asset can sell part of it on a "buy" signal; the minimum trade is 0.01 units; buys are capped
at cash / price. Two things change, identically for every method of M1:
  * orders are decided at the close of bar t and filled at the next open (= close_t) through the
    common cost model (v1: filled at the close of the signal bar, with no cost);
  * the random strategy uses JAX random numbers (v1: numpy's global seed 42).
Rule inputs (moving averages, z-score, momentum) are computed from closes <= t, as v1's
`data.iloc[:i+1]`, in market._rule_inputs.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .arms import HourInfo, Setup
from .execution import hour_step, init_port
from .market import Episodes

BASELINES = ("buy_and_hold", "ma_5_20", "ma_10_50", "mean_reversion_z2", "momentum_12h",
             "random", "cash")


def _target(rule: str, rin, close, cash, units, bought, v0, u, side):
    ma5, ma20, ma10, ma50, z20, mom12 = (rin[i] for i in range(6))
    hold = units
    if rule == "buy_and_hold":
        return jnp.where(bought, hold, v0 / close)
    if rule in ("ma_5_20", "ma_10_50"):
        s, lo = (ma5, ma20) if rule == "ma_5_20" else (ma10, ma50)
        return jnp.where(s > lo, cash * 0.8 / close, jnp.where((s < lo) & (units > 0), 0.0, hold))
    if rule == "mean_reversion_z2":
        return jnp.where(z20 < -2.0, cash * 0.6 / close,
                         jnp.where((z20 > 2.0) & (units > 0), 0.0, hold))
    if rule == "momentum_12h":
        return jnp.where(mom12 > 0.02, cash * 0.7 / close,
                         jnp.where((mom12 < -0.02) & (units > 0), 0.0, hold))
    if rule == "random":
        buy = jnp.minimum(units + cash * 0.2 / close, cash * 0.8 / close)
        sell = jnp.where(units > 0, 0.8 * units, hold)
        return jnp.where(u < 0.05, jnp.where(side, buy, sell), hold)
    if rule == "cash":
        return jnp.float32(0.0) * units
    raise ValueError(rule)


def rollout(rule: str, ep: Episodes, key, s: Setup) -> HourInfo:
    """One environment, one episode of a v1 rule."""
    env = s.env

    def hour(carry, xs):
        port, bought, key = carry
        close, close_next, vol_next, sigma, rin = xs
        key, k1, k2 = jax.random.split(key, 3)
        u = jax.random.uniform(k1)
        side = jax.random.bernoulli(k2)
        tgt = _target(rule, rin, close, port.cash, port.units, bought, port.v0, u, side)
        q = tgt - port.units
        q = jnp.where(jnp.abs(q) < env.min_trade_units, 0.0, q)
        q = jnp.where(q > 0, jnp.minimum(q, jnp.maximum(port.cash, 0.0) / close), q)
        q = jnp.where(q < 0, jnp.maximum(q, -port.units), q)
        q = jnp.where(jnp.abs(q) > env.min_trade_units, q, 0.0)
        bought = bought | (rule == "buy_and_hold")
        port2, info = hour_step(port, q, close, close_next, vol_next, sigma, s.cost, env)
        traded = (jnp.abs(q) > 0).astype(jnp.float32)
        w = port2.units * close_next / port2.value
        hi = HourInfo(port2.value, info.ret, info.reward, info.notional, info.spread_cost,
                      info.impact_cost, info.fee, info.dq * (info.p_exec - close) + info.fee, w,
                      w, traded, traded, jnp.float32(0.0), port2.units, tgt)
        return (port2, bought, key), hi

    xs = (ep.close, ep.close_next, ep.volume_next, ep.sigma, ep.rules)
    _, hi = jax.lax.scan(hour, (init_port(env), jnp.bool_(False), key), xs)
    return hi


def make_eval(rule: str, s: Setup):
    """evaluate(path_key, scenario_ids, norm, policy_key) -> (HourInfo [N, H], regime [N, H]).
    path_key fixes the market paths (shared with the learned methods); policy_key only drives
    the random strategy."""

    def evaluate(key, scenario_ids, norm, policy_key):
        from .market import make_episodes  # noqa: PLC0415

        n = scenario_ids.shape[0]
        ep = make_episodes(key, n, scenario_ids, s.sim, s.scen, s.env, s.eltra, norm, None,
                           need_feats=False, need_rules=True)
        hi = jax.vmap(lambda e, k: rollout(rule, e, k, s))(ep, jax.random.split(policy_key, n))
        return hi, ep.regime

    return evaluate
