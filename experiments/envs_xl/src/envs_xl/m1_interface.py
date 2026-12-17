"""The M1 environment interface (``experiments/m1/README.md``, ``origin/v2`` @ 992c346) for the XL market.

M1 builds environments from three contracts. XL implements all three:

1. **Market data.** ``simulate_path(key, sim, n_steps) -> Path(open, high, low, close, volume, regime,
   jump)`` and ``simulate_batch(key, sim, n_paths, n_steps)``. The prices are exogenous, so a whole
   episode is generated at reset and ``m1.market.make_episodes`` indexes it. Here ``sim`` is an
   ``XLSim(cfg, params)`` instead of M1's ``SimParams``. Arrays carry a trailing asset axis
   ``[n_steps, N]``, and ``asset_major`` gives the ``[N, n_steps]`` layout in which M1's per-environment
   code (``compute_features``, ``realized_vol``, ``apply_condition``) treats each asset as one
   environment. Bar 0 is the initial bar (close = p0, volume 0, regime R_0), as in M1's port.
   ``close`` is the exogenous fundamental P_f at the end of each hour, the same path that ``XLEnv``
   generates from the same keys (tested). ``open_t = close_{t-1}``, as M1's execution timing assumes.
   ``high``/``low`` are the extremes of the 5-minute bridge inside the hour. ``volume`` is notional
   per bar (units x close), as M1 reads it.
2. **Timing.** Decide at the close of bar t with information up to t, fill at the open of t+1
   (= close_t), mark at close_{t+1}. ``XLEnv`` in hourly mode follows this: the target is traded at
   P_f(t) plus costs, and the value is marked at P_f(t+1).
3. **Per-hour output.** ``HourInfo`` has M1's field names. ``hour_info`` builds it from an XL
   ``Info``, and ``episode_metrics`` applies M1's metric definitions (``m1/metrics.py``), generalised
   to N assets where M1 has a scalar weight (see the docstring).

M1's ``market.make_episodes`` calls M1's own simulator, so it cannot take an ``XLSim``. An XL
``Episodes`` builder applies M1's per-environment functions (features, realised volatility, ELTRA
outputs) to ``asset_major(simulate_batch(...))``. Its warm-up must cover the feature look-back plus
the ELTRA window (``warmup >= FEATURE_LOOKBACK + T - 1``). M1's window slice uses
``lax.dynamic_slice``, which maps a negative start to the end of the array.

What XL does not take from M1: the execution model. M1's ``execution.hour_step`` is single-asset
with temporary power-law impact. XL's execution (permanent + temporary impact in the M3
convention, queue, participation, intrahour slices) is ``XLEnv.step``/``step_hour``. M1's arms
need multi-asset policy heads to use it in any case.
"""
from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .config import EnvConfig, EnvParams
from .env import EnvState, Info, Obs, XLEnv


class Path(NamedTuple):
    """Same fields, order and meaning as ``m1.simulator.Path``; arrays [..., n_steps, N]
    (``regime`` [..., n_steps], shared by all assets)."""

    open: jax.Array
    high: jax.Array
    low: jax.Array
    close: jax.Array
    volume: jax.Array
    regime: jax.Array  # int32
    jump: jax.Array  # bool


class XLSim(NamedTuple):
    cfg: EnvConfig
    params: EnvParams


def simulate_path(key: jax.Array, sim: XLSim, n_steps: int) -> Path:
    """One market path of ``n_steps`` hourly bars (bar 0 = start), no agent.

    Uses the reset key and the per-hour keys exactly as an ``XLEnv`` rollout does:
    ``k0, k1 = split(key)``; ``reset(k0)``; hour i uses ``split(k1, n_steps - 1)[i - 1]``.
    Stress scenarios in ``sim.params`` apply as in the environment.
    """
    cfg = dataclasses.replace(sim.cfg, execution=True, episode_hours=max(sim.cfg.episode_hours, n_steps))
    env = XLEnv(cfg)
    p = sim.params
    k0, k1 = jax.random.split(key)
    s, _ = env.reset(k0, p)

    def body(s, k):
        s = env._plan_hour(s, k, p)
        o = p.p0 * jnp.exp(s.x_hour0)
        c = p.p0 * jnp.exp(s.x_end)
        hi = p.p0 * jnp.exp(s.x_hour0 + jnp.maximum(s.path.max(0), 0.0))
        lo = p.p0 * jnp.exp(s.x_hour0 + jnp.minimum(s.path.min(0), 0.0))
        hi = jnp.maximum(hi, jnp.maximum(o, c))
        lo = jnp.minimum(lo, jnp.minimum(o, c))
        vol = s.vol.sum(0) * c
        s = s._replace(x=s.x_end, t=s.t + 1)
        return s, (o, hi, lo, c, vol, s.regime, s.jump)

    _, (o, hi, lo, c, vol, reg, jump) = jax.lax.scan(body, s, jax.random.split(k1, n_steps - 1))
    first = lambda a, v: jnp.concatenate([v[None], a])  # noqa: E731
    p0 = p.p0.astype(jnp.float32)
    return Path(
        open=first(o, p0), high=first(hi, p0), low=first(lo, p0), close=first(c, p0),
        volume=first(vol, jnp.zeros_like(p0)), regime=first(reg, s.regime),
        jump=first(jump, jnp.zeros(p0.shape, bool)),
    )


def simulate_batch(key: jax.Array, sim: XLSim, n_paths: int, n_steps: int) -> Path:
    return jax.vmap(lambda k: simulate_path(k, sim, n_steps))(jax.random.split(key, n_paths))


def asset_major(path: Path) -> Path:
    """[..., n_steps, N] -> [..., N, n_steps] with the regime broadcast to every asset: each asset
    becomes one M1 environment (``jax.vmap(m1.features.compute_features)`` etc.)."""
    n = path.close.shape[-1]
    sw = lambda a: jnp.swapaxes(a, -1, -2)  # noqa: E731
    reg = jnp.broadcast_to(path.regime[..., None, :], path.regime.shape[:-1] + (n, path.regime.shape[-1]))
    return Path(sw(path.open), sw(path.high), sw(path.low), sw(path.close), sw(path.volume), reg, sw(path.jump))


class HourInfo(NamedTuple):
    """Same field names as ``m1.arms.HourInfo``. Portfolio-level fields are scalars per hour; the
    per-asset fields ``w_actual``, ``w_target``, ``units``, ``q_target`` are [N] where M1 has scalars."""

    value: jax.Array  # portfolio value at close_{t+1} (marked at P_f)
    ret: jax.Array  # value / previous value - 1
    reward: jax.Array  # the env reward: log value change (M1's arms add their own risk terms)
    notional: jax.Array  # traded notional at execution prices
    spread: jax.Array  # half spread paid by market orders minus half spread earned by passive fills
    impact: jax.Array  # temporary + own permanent + carried permanent impact
    fee: jax.Array
    is_cost: jax.Array  # sum fills (p_exec - arrival mid) + fees, currency
    w_actual: jax.Array  # [N] weights after the hour
    w_target: jax.Array  # [N] target weights (after the gross cap)
    new_order: jax.Array  # a parent order was issued this hour
    order_active: jax.Array  # a parent order was worked this hour (XL parents live one hour)
    decisions: jax.Array  # policy evaluations this hour (all levels), supplied by the caller
    units: jax.Array  # [N] units held after the hour
    q_target: jax.Array  # [N] target units of the hour's parent order


def hour_info(info: Info, obs_after: Obs, state_after: EnvState, value_before, decisions,
              arrival=None) -> HourInfo:
    """HourInfo of one hour from the output of ``XLEnv.step`` (hourly mode) or ``step_hour``.

    ``arrival`` (N,) is the price at which the order-issuing level decided (M1: SPA for hrl2, the
    tactical level for hrl3), so implementation shortfall is measured from the issuing decision even
    when the parent is worked over several hours. Default: the mid at the start of this hour (XL's
    own parent orders live one hour).
    """
    arr = state_after.arrival if arrival is None else jnp.asarray(arrival, jnp.float32)
    units = state_after.pos + state_after.pos_lo
    active = jnp.sum(jnp.abs(info.parent)) > 0
    return HourInfo(
        value=info.value,
        ret=info.value / value_before - 1.0,
        reward=jnp.log(info.value / value_before),
        notional=info.notional,
        spread=info.spread_paid - info.spread_captured,
        impact=info.temp_impact + info.perm_own + info.perm_carry,
        fee=info.fees,
        is_cost=jnp.sum(state_after.paid - state_after.filled * arr),
        w_actual=obs_after.weights,
        w_target=info.w_target,
        new_order=active,
        order_active=active,
        decisions=jnp.asarray(decisions, jnp.float32),
        units=units,
        q_target=units - state_after.filled + info.parent,
    )


def _cvar_ru(losses: np.ndarray, beta: float = 0.95) -> np.ndarray:
    """Rockafellar-Uryasev CVaR of the empirical distribution along the last axis (as M1)."""
    s = np.sort(losses, axis=-1)
    n = s.shape[-1]
    k = math.ceil(beta * n - 1e-9)
    return ((k - beta * n) * s[..., k - 1] + s[..., k:].sum(-1)) / ((1.0 - beta) * n)


def episode_metrics(hi: HourInfo, v0: float, hours_per_day: int = 24) -> dict[str, np.ndarray]:
    """M1's per-episode metrics (``m1/metrics.py`` definitions) on HourInfo arrays [n_episodes, H].

    Identical to M1 for every portfolio-level metric. Where M1 has a scalar weight, XL uses:
      tracking_gap  mean over hours of sum_a |w_actual_a - w_target_a| (L1 distance; M1's |w - w*|
                    for one asset);
      mean_weight   mean over hours of the gross exposure sum_a |w_actual_a|.
    """
    g = lambda name: np.asarray(getattr(hi, name), np.float64)  # noqa: E731
    value = g("value")
    n, h = value.shape
    path = np.concatenate([np.full((n, 1), v0), value], axis=1)
    peak = np.maximum.accumulate(path, axis=1)
    days = h / hours_per_day
    w, wt = g("w_actual"), g("w_target")
    if w.ndim == 2:
        w, wt = w[..., None], wt[..., None]
    return dict(
        net_return=value[:, -1] / v0 - 1.0,
        max_drawdown=(1.0 - path / peak).max(axis=1),
        hourly_cvar95=_cvar_ru(-g("ret"), 0.95),
        turnover=g("notional").sum(1) / path.mean(1),
        is_bps=1e4 * g("is_cost").sum(1) / v0,
        spread_bps=1e4 * g("spread").sum(1) / v0,
        impact_bps=1e4 * g("impact").sum(1) / v0,
        fee_bps=1e4 * g("fee").sum(1) / v0,
        orders_per_day=g("new_order").sum(1) / days,
        tracking_gap=np.abs(w - wt).sum(-1).mean(1),
        decisions_per_day=g("decisions").sum(1) / days,
        mean_weight=np.abs(w).sum(-1).mean(1),
    )
