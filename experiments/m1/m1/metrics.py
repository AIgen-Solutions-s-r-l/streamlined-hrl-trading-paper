"""Per-episode and per-run metrics (numpy, from HourInfo arrays [N, H]).

Definitions (fixed here; docs/protocol-m1.md refers to them):
  net_return        V_H / V_0 - 1, after all costs (one episode).
  max_drawdown      max_t (1 - V_t / max_{s<=t} V_s), V_0 included.
  hourly_cvar95     CVaR_0.95 of the episode's hourly losses L = -R (Rockafellar-Uryasev, loss
                    convention of item C), as a fraction of portfolio value.
  turnover          sum of traded notional / mean portfolio value over the episode.
  is_bps            implementation shortfall: sum over fills of dq (p_exec - p_arrival) + fees,
                    in bps of V_0. p_arrival is the price when the order-issuing level decided
                    (SPA for hrl2, TAA for hrl3, the agent itself for flat and the rules).
  spread/impact/fee_bps  cost components in bps of V_0 (relative to the fill's reference price).
  orders_per_day    parent orders issued per day.
  tracking_gap      mean |w_actual - w_target| over hours (coordination: how far execution lags
                    the directive).
  decisions_per_day policy evaluations per day, all levels. The recurrent EOA is evaluated every
                    hour (it updates its hidden state), also with no order to work.
Per run (one method, one seed, one scenario): the mean over test episodes of each metric, plus
  episode_cvar95    CVaR_0.95 of the episode loss -net_return across test episodes (RU).
"""
from __future__ import annotations

import math

import numpy as np


def cvar_ru(losses: np.ndarray, beta: float = 0.95, axis: int = -1) -> np.ndarray:
    s = np.sort(losses, axis=axis)
    n = s.shape[axis]
    k = math.ceil(beta * n - 1e-9)
    s = np.moveaxis(s, axis, -1)
    return ((k - beta * n) * s[..., k - 1] + s[..., k:].sum(-1)) / ((1.0 - beta) * n)


def cvar_ru_minimize(losses: np.ndarray, beta: float = 0.95) -> float:
    """RU objective minimized over the sample points (reference implementation for tests)."""
    x = np.asarray(losses, float)
    obj = [a + np.maximum(x - a, 0).sum() / ((1 - beta) * len(x)) for a in x]
    return float(min(obj))


def episode_metrics(hi, v0: float, hours_per_day: int = 24) -> dict[str, np.ndarray]:
    g = lambda name: np.asarray(getattr(hi, name), np.float64)
    value = g("value")
    n, h = value.shape
    path = np.concatenate([np.full((n, 1), v0), value], axis=1)
    peak = np.maximum.accumulate(path, axis=1)
    days = h / hours_per_day
    return dict(
        net_return=value[:, -1] / v0 - 1.0,
        max_drawdown=(1.0 - path / peak).max(axis=1),
        hourly_cvar95=cvar_ru(-g("ret"), 0.95),
        turnover=g("notional").sum(1) / path.mean(1),
        is_bps=1e4 * g("is_cost").sum(1) / v0,
        spread_bps=1e4 * g("spread").sum(1) / v0,
        impact_bps=1e4 * g("impact").sum(1) / v0,
        fee_bps=1e4 * g("fee").sum(1) / v0,
        orders_per_day=g("new_order").sum(1) / days,
        tracking_gap=np.abs(g("w_actual") - g("w_target")).mean(1),
        decisions_per_day=g("decisions").sum(1) / days,
        mean_weight=g("w_actual").mean(1),
    )


def run_summary(ep: dict[str, np.ndarray]) -> dict[str, float]:
    out = {k: float(np.mean(v)) for k, v in ep.items()}
    out["episode_cvar95"] = float(cvar_ru(-ep["net_return"], 0.95))
    out["n_episodes"] = int(len(ep["net_return"]))
    return out
