"""Pure-JAX replay environment on the Binance panel: hourly allocation, 5-minute execution.

Clock. Decision hour h: the strategic action is taken at the close of hourly bar h, with the
observation built from feature rows h-L+1..h (features.py: row h reads bars <= h). The resulting
parent order is executed in the twelve 5-minute bars of hour h+1 (bars 12(h+1) .. 12(h+1)+11),
one execution action per bar. Then the state moves to decision hour h+1.

Portfolio (item C conventions). Long-only net weights w_i >= 0, signed cash c, sum(w) + c = 1,
gross exposure sum(w) <= max_gross. Weights are converted to units before any comparison with
volume: q*_i = w_i V / P_i (P = mark price at the decision).

Fills and costs (items B, C, E; parameters in Config, all *assumed* until calibrated):
  - a child order in 5-minute bar j fills at most participation x quote_volume_j / vwap_j units
    (partial fills; the unfilled part stays in the parent order until the next decision, which
    replaces the parent by target - holdings);
  - no fill in a bar without trades (vwap undefined) or before exec_delay_5m bars have passed;
  - fill price: the bar VWAP; costs, all as fractions of notional and charged to cash:
      fee            fee_bps
      half spread    per asset (2 bps BTC/ETH, 10 bps others)
      impact         square-root law on the parent order (metaorder) of the hour:
                     total impact of executed notional Q is c * sigma_d * (Q/ADV)^gamma * Q,
                     charged incrementally per child; capped at impact_cap x notional;
                     sigma_d and ADV are the as-of 30-day daily volatility and daily volume.
    Replayed prices are not moved by our trades (no feedback); impact is a cost only.
  - at the last bar of a listing episode that ends before the panel (delisting) the whole
    position is sold at that bar (VWAP, or last close if no trade) with full costs and an optional
    haircut, ignoring the participation cap. The agent never observes this flag.

Everything is a function of (cfg, data, state, action): vmap over environments and assets, jit,
and scan freely. `data` stays on the device; windows are gathered by index (dynamic_slice).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .data import ReplayData

SUBS = 12  # 5-minute bars per hour


@dataclass(frozen=True)
class Config:
    episode_hours: int = 720          # 30 days of hourly decisions
    lookback: int = 24                # hours of features in the observation
    initial_value: float = 1_000_000.0  # USDT; impact depends on absolute size
    max_gross: float = 1.0            # L_max (item C); > 1 needs a financing model, see README
    fee_bps: float = 10.0             # taker fee, assumed (item B)
    participation: float = 0.01       # of each 5-minute bar's quote volume (item B)
    impact_coef: float = 1.0          # c in c * sigma_d * sqrt(Q / ADV) (item B)
    impact_exp: float = 0.5           # gamma; the paper's alternative is 0.6 with c = 0.1
    impact_cap: float = 0.10          # max impact per unit notional (also if sigma/ADV unknown)
    cost_scale: float = 1.0           # multiplies fee, spread and impact (0.5 / 1 / 2 sensitivity)
    exec_delay_5m: int = 0            # 5-minute bars skipped after the decision (latency)
    delist_haircut: float = 0.0       # extra loss fraction on forced delisting sales


class State(NamedTuple):
    h: jax.Array            # decision hour (int32)
    h_end: jax.Array        # episode ends after executing hour h_end
    sub: jax.Array          # next 5-minute bar within the hour, 0..12
    cash: jax.Array         # USDT
    q: jax.Array            # [N] units held
    parent: jax.Array       # [N] signed units still to trade for this hour's target
    exec_notional: jax.Array  # [N] |notional| executed for this parent (impact accumulator)
    arrival: jax.Array      # [N] mark price at the decision
    v_decision: jax.Array   # portfolio value at the decision
    peak: jax.Array         # running maximum of the value (drawdown)
    acc: jax.Array          # [6] fee, spread, impact, haircut, traded notional, shortfall


class StrategicObs(NamedTuple):
    features: jax.Array     # [L, N, F] feature rows h-L+1..h, NaN -> 0
    present: jax.Array      # [L, N] hourly bar observed
    eligible: jax.Array     # [N] may be held after this decision
    weights: jax.Array      # [N] current weights q * P / V
    cash: jax.Array         # c = cash / V
    clock: jax.Array        # [4] sin/cos hour of day, sin/cos day of week (UTC)


class ExecObs(NamedTuple):
    remaining: jax.Array    # [N] remaining parent, signed notional / V at arrival price
    last_ret: jax.Array     # [N] log return of the mark over the previous 5-minute bar
    last_part: jax.Array    # [N] previous bar quote volume / (ADV / 288)
    sub: jax.Array          # bar index in the hour / 12


ACC_NAMES = ("fee", "spread", "impact", "haircut", "traded_notional", "shortfall")


def _value(data: ReplayData, cash, q, j):
    mark = data.mark5[j]
    return cash + jnp.sum(jnp.where(q != 0, q * mark, 0.0))


def strategic_obs(cfg: Config, data: ReplayData, s: State) -> StrategicObs:
    L = cfg.lookback
    n, f = data.feat.shape[1], data.feat.shape[2]
    start = s.h - L + 1
    win = jax.lax.dynamic_slice(data.feat, (start, 0, 0), (L, n, f))
    pres = jax.lax.dynamic_slice(data.present_h, (start, 0), (L, n))
    j = SUBS * (s.h + 1) - 1
    v = _value(data, s.cash, s.q, j)
    w = jnp.where(s.q != 0, s.q * data.mark5[j], 0.0) / v
    hod = 2 * jnp.pi * ((s.h + 1) % 24) / 24
    dow = 2 * jnp.pi * (((s.h + 1) // 24) % 7) / 7  # 2018-01-01 was a Monday
    return StrategicObs(
        features=jnp.nan_to_num(win, nan=0.0, posinf=0.0, neginf=0.0),
        present=pres, eligible=data.eligible[s.h], weights=w, cash=s.cash / v,
        clock=jnp.stack([jnp.sin(hod), jnp.cos(hod), jnp.sin(dow), jnp.cos(dow)]))


def exec_obs(cfg: Config, data: ReplayData, s: State) -> ExecObs:
    j = SUBS * (s.h + 1) + s.sub
    m1, m0 = data.mark5[j - 1], data.mark5[j - 2]
    ok = (m1 > 0) & (m0 > 0)
    ret = jnp.where(ok, jnp.log(jnp.where(ok, m1 / jnp.where(m0 > 0, m0, 1.0), 1.0)), 0.0)
    adv = data.adv[s.h]
    part = jnp.where(adv > 0, data.qv5[j - 1] / jnp.where(adv > 0, adv / 288.0, 1.0), 0.0)
    return ExecObs(remaining=s.parent * s.arrival / s.v_decision, last_ret=ret, last_part=part,
                   sub=s.sub.astype(jnp.float32) / SUBS)


def reset(cfg: Config, data: ReplayData, key: jax.Array, starts: jax.Array
          ) -> tuple[State, StrategicObs]:
    """Start at a decision hour drawn uniformly from `starts` (data.episode_starts)."""
    h0 = starts[jax.random.randint(key, (), 0, starts.shape[0])].astype(jnp.int32)
    return reset_at(cfg, data, h0)


def reset_at(cfg: Config, data: ReplayData, h0) -> tuple[State, StrategicObs]:
    n = data.feat.shape[1]
    z = jnp.zeros(n, jnp.float32)
    v0 = jnp.float32(cfg.initial_value)
    s = State(h=jnp.int32(h0), h_end=jnp.int32(h0) + cfg.episode_hours, sub=jnp.int32(0),
              cash=v0, q=z, parent=z, exec_notional=z, arrival=z, v_decision=v0, peak=v0,
              acc=jnp.zeros(len(ACC_NAMES), jnp.float32))
    return s, strategic_obs(cfg, data, s)


def project_weights(cfg: Config, w: jax.Array, eligible: jax.Array) -> jax.Array:
    """Long-only, ineligible assets to 0, gross exposure <= max_gross."""
    w = jnp.where(eligible, jnp.clip(jnp.nan_to_num(w), 0.0, None), 0.0)
    g = jnp.sum(w)
    return jnp.where(g > cfg.max_gross, w * (cfg.max_gross / jnp.maximum(g, 1e-12)), w)


def decide(cfg: Config, data: ReplayData, s: State, target_w: jax.Array) -> State:
    """Strategic action at the close of hour s.h: set the parent order for hour s.h + 1."""
    j = SUBS * (s.h + 1) - 1
    mark = data.mark5[j]
    v = _value(data, s.cash, s.q, j)
    w = project_weights(cfg, target_w, data.eligible[s.h])
    target_q = jnp.where(mark > 0, w * v / jnp.where(mark > 0, mark, 1.0), 0.0)
    return s._replace(sub=jnp.int32(0), parent=target_q - s.q,
                      exec_notional=jnp.zeros_like(s.q), arrival=mark, v_decision=v,
                      acc=jnp.zeros_like(s.acc))


def _fill_one(cfg: Config, active, frac, q, parent, done, arrival, vwap, qv, mark, last,
              adv, sigma, hs):
    """One asset, one 5-minute bar. Returns (fill units, cash delta, new done, costs[6])."""
    ok = active & jnp.isfinite(vwap) & (qv > 0)
    p = jnp.where(jnp.isfinite(vwap), vwap, 0.0)
    want = jnp.clip(frac, 0.0, 1.0) * parent
    want = jnp.maximum(want, -q)  # long-only: never sell more than held
    cap = jnp.where(ok & (p > 0), cfg.participation * qv / jnp.where(p > 0, p, 1.0), 0.0)
    fill = jnp.where(ok, jnp.clip(want, -cap, cap), 0.0)
    # Forced sale at the last bar of an episode that ends (delisting).
    p_liq = jnp.where(jnp.isfinite(vwap) & (qv > 0), p, mark)
    forced = last & (q > 0)
    fill = jnp.where(forced, -q, fill)
    price = jnp.where(forced, p_liq, p)
    notional = jnp.abs(fill) * price
    # Square-root impact on the hour's metaorder, charged incrementally.
    known = (adv > 0) & jnp.isfinite(sigma)
    adv_s = jnp.where(known, adv, 1.0)
    sig_s = jnp.where(known, sigma, 0.0)
    e = 1.0 + cfg.impact_exp
    inc = cfg.impact_coef * sig_s * adv_s * ((done + notional) / adv_s) ** e \
        - cfg.impact_coef * sig_s * adv_s * (done / adv_s) ** e
    impact = jnp.where(known, jnp.minimum(inc, cfg.impact_cap * notional),
                       cfg.impact_cap * notional) * cfg.cost_scale
    fee = cfg.fee_bps * 1e-4 * notional * cfg.cost_scale
    spread = hs * notional * cfg.cost_scale
    haircut = jnp.where(forced, cfg.delist_haircut * notional, 0.0)
    costs_total = fee + spread + impact + haircut
    cash_delta = -fill * price - costs_total
    # Implementation shortfall against the arrival price, costs included (buy and sell).
    shortfall = fill * (price - arrival) + costs_total
    costs = jnp.stack([fee, spread, impact, haircut, notional, shortfall])
    return fill, cash_delta, done + notional, costs, forced


def execute(cfg: Config, data: ReplayData, s: State, frac: jax.Array) -> tuple[State, dict]:
    """Execution action for the next 5-minute bar: fraction in [0, 1] of each remaining parent."""
    j = SUBS * (s.h + 1) + s.sub
    active = s.sub >= cfg.exec_delay_5m
    fill, dcash, done, costs, forced = jax.vmap(
        _fill_one, in_axes=(None, None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))(
        cfg, active, frac, s.q, s.parent, s.exec_notional, s.arrival, data.vwap5[j],
        data.qv5[j], data.mark5[j], data.last5[j], data.adv[s.h], data.sigma[s.h],
        data.half_spread)
    q = s.q + fill
    q = jnp.where(forced, 0.0, q)
    parent = jnp.where(forced, 0.0, s.parent - fill)
    s = s._replace(sub=s.sub + 1, cash=s.cash + jnp.sum(dcash), q=q, parent=parent,
                   exec_notional=done, acc=s.acc + jnp.sum(costs, axis=0))
    return s, {"fill": fill, "forced": forced}


def finish_hour(cfg: Config, data: ReplayData, s: State):
    """After the 12 bars of hour h+1: value, reward, move to decision hour h+1."""
    j = SUBS * (s.h + 2) - 1
    v = _value(data, s.cash, s.q, j)
    reward = jnp.log(v / s.v_decision)
    peak = jnp.maximum(s.peak, v)
    info = {"value": v, "drawdown": 1.0 - v / peak, "turnover": s.acc[4] / s.v_decision,
            **{k: s.acc[i] for i, k in enumerate(ACC_NAMES)},
            "unfilled_notional": jnp.sum(jnp.abs(s.parent) * s.arrival)}
    s = s._replace(h=s.h + 1, sub=jnp.int32(0), peak=peak)
    done = s.h >= s.h_end
    return s, reward, done, info


def twap_fracs(cfg: Config, n: int) -> jax.Array:
    """[12, N] fraction of the remaining parent per bar: equal slices over the active bars."""
    k = jnp.arange(SUBS)
    f = jnp.where(k >= cfg.exec_delay_5m, 1.0 / (SUBS - k), 0.0)
    return jnp.broadcast_to(f[:, None], (SUBS, n)).astype(jnp.float32)


def step_hour(cfg: Config, data: ReplayData, s: State, target_w: jax.Array,
              fracs: jax.Array | None = None):
    """Strategic action + 12 execution actions ([12, N]; TWAP if None) in one call."""
    n = data.feat.shape[1]
    fracs = twap_fracs(cfg, n) if fracs is None else fracs
    s = decide(cfg, data, s, target_w)
    s, ex = jax.lax.scan(lambda st, fr: execute(cfg, data, st, fr), s, fracs)
    s, reward, done, info = finish_hour(cfg, data, s)
    info["forced_sales"] = jnp.sum(ex["forced"])
    return s, strategic_obs(cfg, data, s), reward, done, info


def step_hour_autoreset(cfg: Config, data: ReplayData, key: jax.Array, starts: jax.Array,
                        s: State, target_w: jax.Array, fracs: jax.Array | None = None):
    """step_hour, then reset to a new start (drawn from `starts`) where the episode is done."""
    s1, obs1, reward, done, info = step_hour(cfg, data, s, target_w, fracs)
    s2, obs2 = reset(cfg, data, key, starts)
    pick = lambda a, b: jax.tree_util.tree_map(lambda x, y: jnp.where(done, y, x), a, b)
    return pick(s1, s2), pick(obs1, obs2), reward, done, info
