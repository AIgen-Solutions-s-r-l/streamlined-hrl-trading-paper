"""Execution, cost model and portfolio accounting for one hourly step (single asset).

Timing (docs/b-evaluation-plan.md): a decision is taken at the close of bar t with information up
to t; the order executes at the open of bar t+1, which in this port is close_t (the simulator has
no gaps; v1 itself sets open_{t+1} = close_t in its transformed scenarios); the portfolio is
marked at close_{t+1}.

Execution price for a signed order dq (units), reference price P = close_t:
    p_exec = P * (1 + sign(dq) * m * (half_spread + impact_coef * sigma_t * participation^impact_exp))
    participation = |dq| P / volume_{t+1}   (simulator volume read as notional per bar)
    fee = m * fee_rate * |dq| p_exec
with m the cost multiplier and sigma_t the trailing 24-bar std of hourly log returns (causal).
Impact is temporary: it does not move later prices (the paper allows offline paths when impact
does not feed back; Sec. 5.2). Cash is signed; long-only means units >= 0 after every trade.

Portfolio reward of one hour (paper eq. for r_SPA, item C convention):
    R_t - (lambda_risk * CVaR_0.95[trailing hourly losses] + lambda_dd * DD_t) / 24
CVaR is the Rockafellar-Uryasev value of the empirical distribution of the last `cvar_window`
hourly losses L = -R (the buffer starts at zero losses).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .config import CostConfig, EnvConfig


class Port(NamedTuple):
    cash: jax.Array
    units: jax.Array
    value: jax.Array
    peak: jax.Array
    v0: jax.Array
    loss_buf: jax.Array  # [cvar_window]
    buf_idx: jax.Array


def init_port(env: EnvConfig) -> Port:
    v0 = jnp.float32(env.initial_capital)
    return Port(v0, jnp.float32(0.0), v0, v0, v0, jnp.zeros((env.cvar_window,), jnp.float32),
                jnp.int32(0))


def cvar_ru(losses: jax.Array, beta: float) -> jax.Array:
    """Rockafellar-Uryasev CVaR_beta of the empirical distribution of `losses` (1-D), closed form
    at alpha = VaR_beta (lower empirical quantile): [(k - beta N) L_(k) + sum_{j>k} L_(j)] /
    ((1 - beta) N), k = ceil(beta N). Exact also with ties (item C, checks/var_cvar_example.py)."""
    n = losses.shape[-1]
    s = jnp.sort(losses, axis=-1)
    k = math.ceil(beta * n - 1e-9)
    tail = s[..., k:].sum(-1)
    return ((k - beta * n) * s[..., k - 1] + tail) / ((1.0 - beta) * n)


class StepInfo(NamedTuple):
    ret: jax.Array  # net portfolio return of the hour
    reward: jax.Array  # portfolio reward of the hour (unscaled)
    dq: jax.Array  # executed signed units
    p_exec: jax.Array  # execution price excluding fee
    notional: jax.Array  # |dq| * reference price
    spread_cost: jax.Array  # currency
    impact_cost: jax.Array  # currency
    fee: jax.Array  # currency
    drawdown: jax.Array
    cvar: jax.Array


def hour_step(port: Port, order_units: jax.Array, close: jax.Array, close_next: jax.Array,
              volume_next: jax.Array, sigma: jax.Array, cost: CostConfig,
              env: EnvConfig) -> tuple[Port, StepInfo]:
    dq = jnp.maximum(order_units, -port.units)  # long-only: cannot sell more than held
    sgn = jnp.sign(dq)
    notional = jnp.abs(dq) * close
    part = notional / jnp.maximum(volume_next, 1.0)
    m = cost.cost_multiplier
    imp = m * cost.impact_coef * sigma * part ** cost.impact_exp
    hs = m * cost.half_spread
    p_exec = close * (1.0 + sgn * (hs + imp))
    fee = m * cost.fee * jnp.abs(dq) * p_exec
    cash = port.cash - dq * p_exec - fee
    units = port.units + dq
    value = cash + units * close_next
    ret = value / port.value - 1.0
    peak = jnp.maximum(port.peak, value)
    dd = 1.0 - value / peak
    buf = port.loss_buf.at[port.buf_idx].set(-ret)
    idx = (port.buf_idx + 1) % env.cvar_window
    cv = cvar_ru(buf, env.cvar_beta)
    reward = ret - (env.lambda_risk * cv + env.lambda_dd * dd) / 24.0
    new = Port(cash, units, value, peak, port.v0, buf, idx)
    info = StepInfo(ret, reward, dq, p_exec, notional, notional * hs, notional * imp, fee, dd, cv)
    return new, info


def weight(port: Port, close: jax.Array) -> jax.Array:
    return port.units * close / port.value


def target_units(port: Port, w: jax.Array, close: jax.Array, env: EnvConfig) -> jax.Array:
    """Units held at weight w in [0, L_max] of the current portfolio value."""
    return jnp.clip(w, 0.0, env.max_leverage) * port.value / close


def port_obs(port: Port, close: jax.Array, step: jax.Array, env: EnvConfig) -> jax.Array:
    """Portfolio part of every decision level's observation (6)."""
    return jnp.stack([
        weight(port, close),
        port.cash / port.value,
        1.0 - port.value / port.peak,
        10.0 * jnp.log(port.value / port.v0),
        step / env.horizon,
        100.0 * cvar_ru(port.loss_buf, env.cvar_beta),
    ])


PORT_OBS_DIM = 6
