"""Pure-JAX spot / perpetual carry environment: one asset per environment, hourly decisions.

Accounts. A spot account (USDT `cash` >= 0 and `qs` >= 0 spot units) and a USDⓈ-M futures wallet
`W` (USDT, isolated to this asset) holding a perpetual position `qp` (signed, in spot units,
short <= 0 by the action projection). `W` is marked to market at the perp mark price every hour,
so it already contains unrealised P&L: equity of the perp leg = W. Net asset value
    V = cash + qs * S + W           (S = spot mark, last close in the listing episode).
Transfers between the two accounts are free and instantaneous at a decision (Binance internal
transfers are free); they do not change V.

Clock (as envs_real). Decision at the close of hour h, observation from feature rows h-L+1..h.
Fills happen during hour h+1, then the hour is valued at its close, then funding settles if the
close of hour h+1 is a funding time. So
  - funding settled at tau accrues to the perp position held at tau: the position after the fills
    of the hour that closes at tau (positions opened in the next hour do not receive it);
  - funding cash flow = -qp * M_tau * rate (rate > 0: longs pay shorts; a short receives);
    M_tau = mark close of the hour ending at tau (Binance uses the mark price at funding time).

Action. Target weights (w_s, w_p) of V: spot long w_s in [0, 1], perp w_p <= 0 (short).
Projected so that w_s + |w_p| / perp_leverage <= 1 (all capital is spot or perp margin, no
borrowing); ineligible legs to 0 (a held ineligible leg is closed). A delta-hedged carry
position is w_p = -w_s; unhedged spot is w_p = 0. Targets become units at the decision marks.

Margin. At the decision spot cash is deposited (if available) so that the wallet covers
max(|current|, |target|) perp notional / perp_leverage: the margin buffer for the position held
before the fills and for the target. After the fills, valuation and funding, the wallet's excess
over |position| x mark / perp_leverage is released to spot cash. So a reduction of the short
frees cash for spot only from the next hour (sequencing cost of a rebalance). Liquidation (isolated margin) happens when the perp equity falls to the maintenance margin
maint_margin x |qp| x mark at the mark price: checked against the hour's mark high (short) or low
(long), for the position before the fills and for the one after them (conservative: as if the
fill came before the extreme), and once more after funding at the close mark. On liquidation the
position is closed at the liquidation price (or the current mark if already below maintenance)
and the remaining wallet equity is lost (liquidation clearance, conservative); negative equity is
absorbed (`insurance`, Binance's insurance fund) and the wallet is 0. The spot leg is untouched.

Fills and costs (all *assumed* until calibrated; Config). Each leg fills at the hour's VWAP of
its own market (quote volume / volume), at most `participation` x the hour's quote volume; no fill
without trades. Spot buys are scaled to the spot cash after costs. With couple_legs (default) a
hedged rebalance fills the same fraction of both legs (the smaller one) when both legs trade.
Costs as fractions of notional: spot fee spot_fee_bps, perp fee perp_fee_bps (taker), half spread
per asset on both legs (envs_real's 2 / 10 bps), square-root impact per leg and hour on its own
ADV (spot or perp) and the spot daily volatility, capped (envs_real's metaorder rule).

Listing. When a spot listing episode ends (7 days without bars, envs_real rule) the spot holding
is written off at the last mark x (1 - delist_haircut). When a joined spot/perp segment ends
(perpetual delisted, spot episode ended, or contract change) the perp position is settled at its
last mark. No trade happens in the hour of an exit.

Everything is a function of (cfg, data, state, action); vmap over assets and start dates, jit,
scan. Fixed shapes: one asset per environment, the asset index is part of the state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .data import CarryData

F32 = jnp.float32


@dataclass(frozen=True)
class Config:
    episode_hours: int = 720
    lookback: int = 24
    initial_value: float = 1_000_000.0
    spot_fee_bps: float = 10.0        # Binance spot VIP 0 taker (envs_real default, assumed)
    perp_fee_bps: float = 5.0         # Binance USDⓈ-M VIP 0 taker (docs/decisions/DATA.md)
    participation: float = 0.01       # of each leg's hourly quote volume
    impact_coef: float = 1.0
    impact_exp: float = 0.5
    impact_cap: float = 0.10
    cost_scale: float = 1.0           # multiplies fees, spreads and impact
    perp_leverage: float = 1.0        # wallet target = perp notional / perp_leverage
    maint_margin: float = 0.01        # maintenance margin rate (assumed, one tier)
    delist_haircut: float = 0.0
    min_value_frac: float = 0.01
    couple_legs: bool = True


class State(NamedTuple):
    a: jax.Array        # asset column (int32)
    h: jax.Array        # decision hour (int32)
    h_end: jax.Array    # last decision hour is h_end - 1
    cash: jax.Array     # spot account USDT
    qs: jax.Array       # spot units (>= 0)
    W: jax.Array        # futures wallet, marked to market (USDT)
    qp: jax.Array       # perp position in spot units (signed)
    peak: jax.Array


class Obs(NamedTuple):
    features: jax.Array  # [L, F] rows h-L+1..h of the asset, NaN -> 0, 0 if not yet known
    account: jax.Array   # [7] w_s, w_p, cash/V, W/V, delta/V, maint. margin / W, last funding
    #                      rate visible at h (settled at the close of h-1: the 60 s lag)
    eligible: jax.Array  # [2] spot leg, perp leg
    clock: jax.Array     # [4] sin/cos hour of day, day of week


INFO_NAMES = ("value", "pnl_spot", "pnl_perp", "pnl_basis", "funding", "cost_spot", "cost_perp",
              "liq_fee", "insurance", "writeoff_loss", "liquidated", "spot_fill", "perp_fill",
              "transfer", "delta", "turnover")


def _sv(v):
    return jnp.where(v > 0, v, 1.0)


def value(data: CarryData, s: State) -> jax.Array:
    return s.cash + s.qs * data.s_mark[s.h, s.a] + s.W


def observe(cfg: Config, data: CarryData, s: State) -> Obs:
    L = cfg.lookback
    f = data.feat.shape[2]
    win = jax.lax.dynamic_slice(data.feat, (s.h - L + 1, s.a, jnp.int32(0)), (L, 1, f))[:, 0, :]
    known = data.known[s.h, s.a]
    S, M = data.s_mark[s.h, s.a], data.p_mark[s.h, s.a]
    v = _sv(value(data, s))
    mm = cfg.maint_margin * jnp.abs(s.qp) * M
    hod = 2 * jnp.pi * ((s.h + 1) % 24) / 24
    dow = 2 * jnp.pi * (((s.h + 1) // 24) % 7) / 7
    acc = jnp.stack([s.qs * S / v, s.qp * M / v, s.cash / v, s.W / v,
                     (s.qs * S + s.qp * M) / v, jnp.where(s.W > 0, mm / _sv(s.W), 1.0),
                     data.p_funding[jnp.maximum(s.h - 1, 0), s.a]])
    feats = jnp.nan_to_num(win, nan=0.0, posinf=0.0, neginf=0.0)
    return Obs(features=jnp.where(known, feats, 0.0).astype(F32), account=acc.astype(F32),
               eligible=jnp.stack([data.s_ok[s.h, s.a], data.p_ok[s.h, s.a]]),
               clock=jnp.stack([jnp.sin(hod), jnp.cos(hod), jnp.sin(dow),
                                jnp.cos(dow)]).astype(F32))


def reset(cfg: Config, data: CarryData, a, h0) -> tuple[State, Obs]:
    """Start asset `a` flat (all cash) at decision hour h0 (jit/vmap-able; draw (a, h0) from
    data.pair_starts, which checks history, length and split segment)."""
    v0 = jnp.asarray(cfg.initial_value, F32)
    z = jnp.zeros((), F32)
    h0 = jnp.asarray(h0, jnp.int32)
    s = State(a=jnp.asarray(a, jnp.int32), h=h0, h_end=h0 + jnp.int32(cfg.episode_hours),
              cash=v0, qs=z, W=z, qp=z, peak=v0)
    return s, observe(cfg, data, s)


def project(cfg: Config, w_s, w_p, s_ok, p_ok):
    w_s = jnp.where(s_ok, jnp.clip(jnp.nan_to_num(w_s), 0.0, 1.0), 0.0)
    w_p = jnp.where(p_ok, jnp.clip(jnp.nan_to_num(w_p), -1e6, 0.0), 0.0)
    need = w_s + jnp.abs(w_p) / cfg.perp_leverage
    k = jnp.where(need > 1.0, 1.0 / jnp.maximum(need, 1e-12), 1.0)
    return w_s * k, w_p * k


def impact_total(cfg: Config, Q, adv, sigma):
    """Total impact (USDT) of notional Q traded in one hour (envs_real._impact_total)."""
    known = (adv > 0) & jnp.isfinite(sigma)
    adv_s = jnp.where(known, adv, 1.0)
    sig_s = jnp.where(known, sigma, 0.0)
    law = cfg.impact_coef * sig_s * Q * (Q / adv_s) ** cfg.impact_exp
    return jnp.where(known, jnp.minimum(law, cfg.impact_cap * Q), cfg.impact_cap * Q)


def funding_cashflow(qp, mark, rate):
    """Funding received by a position of qp units (signed) at mark price: -qp * mark * rate.
    rate > 0: longs pay, shorts receive; rate < 0: shorts pay, longs receive."""
    return -qp * mark * rate


def liquidation_price(A, q, mm):
    """Mark price x at which perp equity A + q x equals the maintenance margin mm |q| x."""
    return A / jnp.where(q != 0, mm * jnp.abs(q) - q, 1.0)


def _liq_check(A, q, hi, lo, mm):
    x = liquidation_price(A, q, mm)
    hit = jnp.where(q < 0, hi >= x, jnp.where(q > 0, lo <= x, False))
    return hit, x


def step(cfg: Config, data: CarryData, s: State, action: jax.Array, hold=False):
    """One hour: decide at the close of s.h, fill in hour s.h+1, value, settle funding.
    action = [w_s, w_p]. Returns (state, obs, reward, done, info).

    hold (bool, traced or static; default False): ignore `action` and target the current units
    (spot qs, perp qp) exactly, except that an ineligible leg is closed (target 0), as the
    projection does. Margin deposit and release work as for any decision. Added for batch E4
    (docs/protocol-real-e4.md): re-deriving units from float weights would trade spuriously."""
    a, h = s.a, s.h
    k = h + 1
    S0, M0 = data.s_mark[h, a], data.p_mark[h, a]
    V0 = s.cash + s.qs * S0 + s.W
    w_s, w_p = project(cfg, action[0], action[1], data.s_ok[h, a], data.p_ok[h, a])
    Vp = jnp.maximum(V0, 0.0)
    ts = jnp.where(S0 > 0, w_s * Vp / jnp.where(S0 > 0, S0, 1.0), 0.0)
    tp = jnp.where(M0 > 0, w_p * Vp / jnp.where(M0 > 0, M0, 1.0), 0.0)
    ts = jnp.where(hold, jnp.where(data.s_ok[h, a], s.qs, 0.0), ts)
    tp = jnp.where(hold, jnp.where(data.p_ok[h, a], s.qp, 0.0), tp)
    ds, dp = ts - s.qs, tp - s.qp

    # Margin buffer: transfer at the decision.
    # Deposit only: the wallet must margin both the position held before the fills and the
    # target; the excess is released after the fills (end of the hour).
    w_need = jnp.maximum(jnp.abs(tp), jnp.abs(s.qp)) * M0 / cfg.perp_leverage
    x = jnp.clip(w_need - s.W, 0.0, jnp.maximum(s.cash, 0.0))
    cash1, W1 = s.cash - x, s.W + x

    # Fills during hour k.
    hs = data.half_spread[a]
    sig = data.sigma[h, a]
    s_ex, p_ex = data.s_exit[k, a], data.p_exit[k, a]
    vs, qvs = data.s_vwap[k, a], data.s_qv[k, a]
    vp, qvp = data.p_vwap[k, a], data.p_qv[k, a]
    can_s = jnp.isfinite(vs) & (vs > 0) & (qvs > 0) & ~s_ex
    can_p = jnp.isfinite(vp) & (vp > 0) & (qvp > 0) & ~p_ex
    ps, pp = jnp.where(can_s, vs, 1.0), jnp.where(can_p, vp, 1.0)
    cap_s = cfg.participation * qvs / ps
    cap_p = cfg.participation * qvp / pp
    fs = jnp.where(can_s & (ds != 0), jnp.minimum(1.0, cap_s / jnp.maximum(jnp.abs(ds), 1e-30)),
                   0.0)
    fp = jnp.where(can_p & (dp != 0), jnp.minimum(1.0, cap_p / jnp.maximum(jnp.abs(dp), 1e-30)),
                   0.0)
    k_s = cfg.cost_scale * (cfg.spot_fee_bps * 1e-4 + hs + (1 + cfg.impact_exp) * cfg.impact_cap)
    budget = jnp.maximum(cash1, 0.0) / jnp.maximum(ds * ps * (1.0 + k_s), 1e-30)
    fs = jnp.where(ds > 0, jnp.minimum(fs, budget), fs)
    both = cfg.couple_legs & can_s & can_p & (ds != 0) & (dp != 0)
    f = jnp.minimum(fs, fp)
    fs, fp = jnp.where(both, f, fs), jnp.where(both, f, fp)
    dqs, dqp = fs * ds, fp * dp

    def costs(n, fee_bps, adv):
        return cfg.cost_scale * (fee_bps * 1e-4 * n + hs * n) + cfg.cost_scale * impact_total(
            cfg, n, adv, sig)

    n_s, n_p = jnp.abs(dqs) * ps, jnp.abs(dqp) * pp
    c_s = costs(n_s, cfg.spot_fee_bps, data.s_adv[h, a])
    c_p = costs(n_p, cfg.perp_fee_bps, data.p_adv[h, a])

    # Liquidation within hour k (isolated margin, mark price path of hour k).
    mm = cfg.maint_margin
    hi, lo = data.p_mark_high[k, a], data.p_mark_low[k, a]
    hi = jnp.where(p_ex | (hi <= 0), M0, hi)
    lo = jnp.where(p_ex | (lo <= 0), M0, lo)
    A_pre = W1 - s.qp * M0
    liq_pre, x_pre = _liq_check(A_pre, s.qp, hi, lo, mm)
    liq_pre = liq_pre & (s.qp != 0)
    dqp = jnp.where(liq_pre, 0.0, dqp)
    c_p = jnp.where(liq_pre, 0.0, c_p)
    n_p = jnp.where(liq_pre, 0.0, n_p)
    q_post = s.qp + dqp
    A_post = W1 - c_p - s.qp * M0 - dqp * pp
    liq_post, x_post = _liq_check(A_post, q_post, hi, lo, mm)
    liq_post = liq_post & ~liq_pre & (q_post != 0)
    # Close price: the liquidation price, or the reference mark if already below maintenance.
    x_l = jnp.where(liq_pre, x_pre, x_post)
    q_l = jnp.where(liq_pre, s.qp, q_post)
    p_close = jnp.where(q_l < 0, jnp.maximum(x_l, M0), jnp.minimum(x_l, M0))
    liq = liq_pre | liq_post

    # Marks at the close of hour k (held at the last mark at an exit or without a mark).
    M1 = data.p_mark[k, a]
    M1 = jnp.where(p_ex | (M1 <= 0), M0, M1)
    S1 = data.s_mark[k, a]
    S1 = jnp.where(s_ex | (S1 <= 0), S0, S1)

    pnl_perp_ok = s.qp * (M1 - M0) + dqp * (M1 - pp)
    pnl_perp_liq = s.qp * (p_close - M0) + dqp * (p_close - pp)
    pnl_perp = jnp.where(liq, pnl_perp_liq, pnl_perp_ok)
    eq = W1 - c_p + pnl_perp
    liq_fee = jnp.where(liq, jnp.maximum(eq, 0.0), 0.0)
    ins = jnp.where(liq, jnp.maximum(-eq, 0.0), 0.0)
    W2 = jnp.where(liq, 0.0, eq)
    qp2 = jnp.where(liq, 0.0, q_post)

    # Funding at the close of hour k, on the position held then.
    rate = jnp.where(p_ex, 0.0, data.p_funding[k, a])
    fund = funding_cashflow(qp2, M1, rate)
    W3 = W2 + fund
    # Maintenance after funding, at the close mark.
    liq2 = (qp2 != 0) & (W3 < mm * jnp.abs(qp2) * M1)
    liq_fee = liq_fee + jnp.where(liq2, jnp.maximum(W3, 0.0), 0.0)
    ins = ins + jnp.where(liq2, jnp.maximum(-W3, 0.0), 0.0)
    W3 = jnp.where(liq2, 0.0, W3)
    qp3 = jnp.where(liq2 | p_ex, 0.0, qp2)  # an ended segment settles at the last mark (M1 = M0)

    # Release the wallet's excess over the margin of the position now held (free transfer).
    rel = jnp.maximum(W3 - jnp.abs(qp3) * M1 / cfg.perp_leverage, 0.0)
    W3 = W3 - rel

    # Spot leg.
    cash2 = cash1 - dqs * ps - c_s + rel
    qs2 = s.qs + dqs
    pnl_spot = s.qs * (S1 - S0) + dqs * (S1 - ps)
    wo_loss = jnp.where(s_ex, qs2 * S0 * cfg.delist_haircut, 0.0)
    cash2 = cash2 + jnp.where(s_ex, qs2 * S0 * (1.0 - cfg.delist_haircut), 0.0)
    qs3 = jnp.where(s_ex, 0.0, qs2)

    V1 = cash2 + qs3 * S1 + W3
    reward = jnp.log(jnp.maximum(V1, 1e-6) / jnp.maximum(V0, 1e-6))
    peak = jnp.maximum(s.peak, V1)
    ns = s._replace(h=k, cash=cash2.astype(F32), qs=qs3.astype(F32), W=W3.astype(F32),
                    qp=qp3.astype(F32), peak=peak.astype(F32))
    done = (k >= s.h_end) | (V1 <= cfg.min_value_frac * cfg.initial_value)
    info = {
        "value": V1, "pnl_spot": pnl_spot, "pnl_perp": pnl_perp, "pnl_basis": pnl_spot + pnl_perp,
        "funding": fund, "cost_spot": c_s, "cost_perp": c_p, "liq_fee": liq_fee,
        "insurance": ins, "writeoff_loss": wo_loss, "liquidated": (liq | liq2),
        "spot_fill": dqs, "perp_fill": dqp, "transfer": x - rel,
        "delta": qs3 * S1 + qp3 * M1, "turnover": (n_s + n_p) / _sv(V0),
    }
    return ns, observe(cfg, data, ns), reward, done, info


def step_autoreset(cfg: Config, data: CarryData, s: State, action, key, pairs):
    """step, then restart finished environments at a pair (asset, start) drawn from `pairs`."""
    s1, o1, r, d, info = step(cfg, data, s, action)
    i = jax.random.randint(key, (), 0, pairs.shape[0])
    s2, o2 = reset(cfg, data, pairs[i, 0], pairs[i, 1])
    pick = lambda x, y: jax.tree_util.tree_map(lambda u, v: jnp.where(d, v, u), x, y)
    return pick(s1, s2), pick(o1, o2), r, d, info
