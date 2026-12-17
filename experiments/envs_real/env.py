"""Pure-JAX replay environment on the Binance panel: hourly allocation, 5-minute execution.

Clock. Decision hour h: the strategic action is taken at the close of hourly bar h, with the
observation built from feature rows h-L+1..h (features.py: row h reads bars <= h). The resulting
parent order is executed in the twelve 5-minute bars of hour h+1 (bars 12(h+1) .. 12(h+1)+11),
one execution action per bar. Then the state moves to decision hour h+1.

Portfolio (item C conventions). Long-only net weights w_i >= 0, signed cash c, sum(w) + c = 1,
gross exposure sum(w) <= max_gross. Weights are converted to units before any comparison with
volume: q*_i = w_i V / P_i (P = mark price at the decision). The gross cap is enforced on the
target *and* on every 5-minute bar's actual fills: buys are scaled down so that holdings after
the bar, at the previous bar's marks, stay within max_gross x value (costs included).

Fills and costs (items B, C, E; parameters in Config, all *assumed* until calibrated):
  - a child order in 5-minute bar j fills at most participation x quote_volume_j / vwap_j units
    (partial fills; the unfilled part stays in the parent order until the next decision, which
    replaces the parent by target - holdings);
  - no fill in a bar without trades (vwap undefined) or before exec_delay_5m bars have passed;
  - fill price: the bar VWAP; costs, all as fractions of notional and charged to cash:
      fee            fee_bps
      half spread    per asset (2 bps BTC/ETH, 10 bps others)
      impact         square-root law on the parent order (metaorder) of the hour: executed
                     notional Q costs I(Q) = min(c sigma_d (Q/ADV)^gamma, impact_cap) Q in total,
                     charged as I(Q_after) - I(Q_before) per child, so the split inside the hour
                     does not change it; sigma_d and ADV are the as-of 30-day daily volatility and
                     daily quote volume (impact_cap per unit if they are unknown).
    Replayed prices are not moved by our trades (no feedback); impact is a cost only.
  - an asset that is no longer eligible at a decision must be sold: its execution fraction is
    at least the TWAP pace, whatever the execution action;
  - listing episodes end causally (7 days without bars, features.py). At the first bar after an
    episode ends, holdings in it are written off at the last mark x (1 - delist_haircut). No
    future information is used: an outage and a delisting look the same for 7 days.
  - the episode ends early (done) if the value falls to min_value_frac x initial value.

Everything is a function of (cfg, data, state, action): vmap over environments and assets, jit,
and scan freely. `data` stays on the device; windows are gathered by index (dynamic_slice).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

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
    delist_haircut: float = 0.0       # loss fraction when a position is written off at delisting
    min_value_frac: float = 0.01      # episode ends if value <= this x initial value


class State(NamedTuple):
    h: jax.Array            # decision hour (int32)
    h_end: jax.Array        # episode ends after executing hour h_end
    sub: jax.Array          # next 5-minute bar within the hour, 0..12
    cash: jax.Array         # USDT
    q: jax.Array            # [N] units held
    parent: jax.Array       # [N] signed units still to trade for this hour's target
    exec_notional: jax.Array  # [N] |notional| executed for this parent (impact accumulator)
    arrival: jax.Array      # [N] mark price at the decision
    must_exit: jax.Array    # [N] held but no longer eligible: selling is compulsory
    v_decision: jax.Array   # portfolio value at the decision
    peak: jax.Array         # running maximum of the value (drawdown)
    acc: jax.Array          # [len(ACC_NAMES)] sums over the current hour


ACC_NAMES = ("fee", "spread", "impact", "writeoff_loss", "traded_notional", "shortfall_exec",
             "writeoffs")


class StrategicObs(NamedTuple):
    features: jax.Array     # [L, N, F] feature rows h-L+1..h, NaN -> 0
    present: jax.Array      # [L, N] hourly bar observed
    eligible: jax.Array     # [N] may be held after this decision
    weights: jax.Array      # [N] current weights q * P / V
    cash: jax.Array         # c = cash / V
    clock: jax.Array        # [4] sin/cos hour of day, sin/cos day of week (UTC)


class ExecObs(NamedTuple):
    remaining: jax.Array    # [N] remaining parent, signed notional / V at arrival price
    must_exit: jax.Array    # [N] compulsory sale
    last_ret: jax.Array     # [N] log return of the mark over the previous 5-minute bar
    last_part: jax.Array    # [N] previous bar quote volume / (ADV / 288)
    sub: jax.Array          # bar index in the hour / 12


def _holdings_value(q, mark):
    return jnp.sum(jnp.where(q != 0, q * mark, 0.0))


def _value(data: ReplayData, cash, q, j):
    return cash + _holdings_value(q, data.mark5[j])


def strategic_obs(cfg: Config, data: ReplayData, s: State) -> StrategicObs:
    L = cfg.lookback
    n, f = data.feat.shape[1], data.feat.shape[2]
    start = s.h - L + 1
    win = jax.lax.dynamic_slice(data.feat, (start, 0, 0), (L, n, f))
    pres = jax.lax.dynamic_slice(data.present_h, (start, 0), (L, n))
    j = SUBS * (s.h + 1) - 1
    v = jnp.maximum(_value(data, s.cash, s.q, j), 1.0)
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
    ret = jnp.where(ok, jnp.log(jnp.where(ok, m1, 1.0) / jnp.where(ok, m0, 1.0)), 0.0)
    adv = data.adv[s.h]
    part = jnp.where(adv > 0, data.qv5[j - 1] / jnp.where(adv > 0, adv / 288.0, 1.0), 0.0)
    return ExecObs(remaining=s.parent * s.arrival / s.v_decision, must_exit=s.must_exit,
                   last_ret=ret, last_part=part, sub=s.sub.astype(jnp.float32) / SUBS)


def check_start(cfg: Config, data: ReplayData, h0: int) -> None:
    """Host-side validation of a start hour (reset_at cannot raise under jit)."""
    T = data.feat.shape[0]
    if h0 - cfg.lookback + 1 < 0 or h0 + cfg.episode_hours >= T:
        raise ValueError(f"start {h0}: needs {cfg.lookback} hours of history and "
                         f"{cfg.episode_hours} hours of future in [0, {T})")


def reset(cfg: Config, data: ReplayData, key: jax.Array, starts: jax.Array
          ) -> tuple[State, StrategicObs]:
    """Start at a decision hour drawn uniformly from `starts` (data.episode_starts, which
    validates history, length and split segment)."""
    h0 = starts[jax.random.randint(key, (), 0, starts.shape[0])].astype(jnp.int32)
    return reset_at(cfg, data, h0)


def reset_at(cfg: Config, data: ReplayData, h0) -> tuple[State, StrategicObs]:
    """Start at hour h0. A Python int is validated (check_start); a traced value is not, so
    research code should use `reset` with `episode_starts`."""
    if isinstance(h0, (int, np.integer)):
        check_start(cfg, data, int(h0))
    n = data.feat.shape[1]
    z = jnp.zeros(n, jnp.float32)
    v0 = jnp.float32(cfg.initial_value)
    s = State(h=jnp.asarray(h0, jnp.int32), h_end=jnp.asarray(h0, jnp.int32) + cfg.episode_hours,
              sub=jnp.int32(0), cash=v0, q=z, parent=z, exec_notional=z, arrival=z,
              must_exit=jnp.zeros(n, bool), v_decision=v0, peak=v0,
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
    elig = data.eligible[s.h]
    w = project_weights(cfg, target_w, elig)
    target_q = jnp.where(mark > 0, w * v / jnp.where(mark > 0, mark, 1.0), 0.0)
    return s._replace(sub=jnp.int32(0), parent=target_q - s.q,
                      exec_notional=jnp.zeros_like(s.q), arrival=mark,
                      must_exit=(~elig) & (s.q > 0), v_decision=v, acc=jnp.zeros_like(s.acc))


def _impact_total(cfg: Config, Q, adv, sigma):
    """Total impact cost (USDT) of executed notional Q in one parent order (monotone in Q)."""
    known = (adv > 0) & jnp.isfinite(sigma)
    adv_s = jnp.where(known, adv, 1.0)
    sig_s = jnp.where(known, sigma, 0.0)
    law = cfg.impact_coef * sig_s * Q * (Q / adv_s) ** cfg.impact_exp
    return jnp.where(known, jnp.minimum(law, cfg.impact_cap * Q), cfg.impact_cap * Q)


def _desired_one(cfg: Config, active, frac, q, parent, vwap, qv):
    """One asset, one bar: signed units wanted, capped by participation and holdings."""
    ok = active & jnp.isfinite(vwap) & (vwap > 0) & (qv > 0)
    p = jnp.where(ok, vwap, 1.0)
    want = jnp.maximum(frac * parent, -q)  # long-only: never sell more than held
    cap = cfg.participation * qv / p
    return jnp.where(ok, jnp.clip(want, -cap, cap), 0.0)


def _costs_one(cfg: Config, fill, p, done, adv, sigma, hs):
    """One asset, one bar: fee, spread, impact (USDT), notional; new impact accumulator."""
    notional = jnp.abs(fill) * p
    impact = (_impact_total(cfg, done + notional, adv, sigma)
              - _impact_total(cfg, done, adv, sigma)) * cfg.cost_scale
    fee = cfg.fee_bps * 1e-4 * notional * cfg.cost_scale
    spread = hs * notional * cfg.cost_scale
    return jnp.stack([fee, spread, impact, notional]), done + notional


def execute(cfg: Config, data: ReplayData, s: State, frac: jax.Array) -> tuple[State, dict]:
    """Execution action for the next 5-minute bar: fraction in [0, 1] of each remaining parent."""
    j = SUBS * (s.h + 1) + s.sub
    k = s.sub
    active = (k >= cfg.exec_delay_5m) & (k < SUBS)
    frac = jnp.clip(jnp.nan_to_num(frac), 0.0, 1.0)
    twap = jnp.where(active, 1.0 / (SUBS - jnp.minimum(k, SUBS - 1)), 0.0)
    frac = jnp.where(s.must_exit, jnp.maximum(frac, twap), frac)
    vwap, qv, mark_prev = data.vwap5[j], data.qv5[j], data.mark5[j - 1]
    adv, sigma, hs = data.adv[s.h], data.sigma[s.h], data.half_spread
    p = jnp.where(jnp.isfinite(vwap), vwap, 0.0)

    d = jax.vmap(_desired_one, in_axes=(None, None, 0, 0, 0, 0, 0))(
        cfg, active, frac, s.q, s.parent, vwap, qv)
    sells, buys = jnp.minimum(d, 0.0), jnp.maximum(d, 0.0)
    # Gross-exposure budget for buys, at the previous bar's marks, costs included (item C).
    v_ref = s.cash + _holdings_value(s.q, mark_prev)
    gross_after_sells = _holdings_value(s.q + sells, mark_prev)
    unit = 1.0 + cfg.cost_scale * (cfg.fee_bps * 1e-4 + hs + cfg.impact_cap)
    need = jnp.sum(buys * p * unit)
    room = jnp.maximum(cfg.max_gross * v_ref - gross_after_sells, 0.0)
    scale = jnp.where(need > room, room / jnp.maximum(need, 1e-12), 1.0)
    fill = sells + buys * scale

    # Write-off where the listing episode has ended (no bars for 7 days, or a new episode).
    wo = data.exit5[j] & (s.q > 0) & (k < SUBS)
    fill = jnp.where(wo, 0.0, fill)
    costs, done = jax.vmap(_costs_one, in_axes=(None, 0, 0, 0, 0, 0, 0))(
        cfg, fill, p, s.exec_notional, adv, sigma, hs)
    fee, spread, impact, notional = costs.T
    paid = fee + spread + impact
    wo_value = jnp.where(wo, s.q * mark_prev * (1.0 - cfg.delist_haircut), 0.0)
    wo_loss = jnp.where(wo, s.q * mark_prev * cfg.delist_haircut, 0.0)
    shortfall = jnp.where(fill != 0, fill * (p - s.arrival), 0.0) + paid
    cash = s.cash + jnp.sum(-fill * p - paid) + jnp.sum(wo_value)
    q = jnp.where(wo, 0.0, s.q + fill)
    parent = jnp.where(wo, 0.0, s.parent - fill)
    must_exit = s.must_exit & (q > 0)
    add = jnp.stack([jnp.sum(fee), jnp.sum(spread), jnp.sum(impact), jnp.sum(wo_loss),
                     jnp.sum(notional), jnp.sum(shortfall), jnp.sum(wo).astype(jnp.float32)])
    s = s._replace(sub=s.sub + 1, cash=cash, q=q, parent=parent, exec_notional=done,
                   must_exit=must_exit, acc=s.acc + add)
    return s, {"fill": fill, "writeoff": wo, "buy_scale": scale}


def finish_hour(cfg: Config, data: ReplayData, s: State):
    """After the 12 bars of hour h+1: value, reward, move to decision hour h+1."""
    j = SUBS * (s.h + 2) - 1
    mark = data.mark5[j]
    v = _value(data, s.cash, s.q, j)
    reward = jnp.log(jnp.maximum(v, 1e-6) / s.v_decision)
    peak = jnp.maximum(s.peak, v)
    live = (s.parent != 0) & (s.arrival > 0) & (mark > 0)
    opportunity = jnp.sum(jnp.where(live, s.parent * (mark - s.arrival), 0.0))
    bankrupt = v <= cfg.min_value_frac * cfg.initial_value
    info = {"value": v, "drawdown": 1.0 - v / peak, "turnover": s.acc[4] / s.v_decision,
            **{k: s.acc[i] for i, k in enumerate(ACC_NAMES)},
            "shortfall_opportunity": opportunity,
            "shortfall_total": s.acc[5] + opportunity,
            "unfilled_notional": jnp.sum(jnp.where(live, jnp.abs(s.parent) * s.arrival, 0.0)),
            "bankrupt": bankrupt}
    s = s._replace(h=s.h + 1, sub=jnp.int32(0), peak=peak)
    done = (s.h >= s.h_end) | bankrupt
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
    if fracs.shape != (SUBS, n):
        raise ValueError(f"fracs must have shape ({SUBS}, {n}), got {fracs.shape}")
    s = decide(cfg, data, s, target_w)
    s, ex = jax.lax.scan(lambda st, fr: execute(cfg, data, st, fr), s, fracs)
    s, reward, done, info = finish_hour(cfg, data, s)
    return s, strategic_obs(cfg, data, s), reward, done, info


def step_hour_autoreset(cfg: Config, data: ReplayData, key: jax.Array, starts: jax.Array,
                        s: State, target_w: jax.Array, fracs: jax.Array | None = None):
    """step_hour, then reset to a new start (drawn from `starts`) where the episode is done."""
    s1, obs1, reward, done, info = step_hour(cfg, data, s, target_w, fracs)
    s2, obs2 = reset(cfg, data, key, starts)
    pick = lambda a, b: jax.tree_util.tree_map(lambda x, y: jnp.where(done, y, x), a, b)
    return pick(s1, s2), pick(obs1, obs2), reward, done, info
