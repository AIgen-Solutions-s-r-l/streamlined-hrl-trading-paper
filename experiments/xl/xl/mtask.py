"""The HRL search's mandate task on the XL simulator (docs/hrl-search.md, sections 4.3-4.6).

One episode is 168 hours of `envs_xl` preset m with 5-minute execution, base condition, default
parameters, started in cash. Every arm and control trades the same tape of parent orders in an
execution account of its own; this module is the account, the settlement, the shortfall and the
mandatory controls. The arms H and F are in `xl/marms.py`; both run through `run_episode` below,
so they and the controls share one accounting path.

Tape (`xl.mandate`). At hours 0, 24, ..., 144 directive k draws (w*, L, D). A cost-free reference
portfolio, valued at the fundamental P_f (the benchmark B: identical for every arm), holds exactly
w* after each directive; parent q = w* V_ref / B - u_ref. Nothing in the tape depends on an arm.
The secondary tape (`tape="equal_weight"`) has w* = 1/N over the eligible assets at L = 1 and the
primary tape's deadlines (see docs/decisions/XL.md, 2026-12-21: the programme does not fix them).

Execution account. envs_xl's account with `max_gross = 2` and ruin disabled; cash may go negative
(the funding line, no financing cost). Each hour inside a directive's window the arm sets the
hour's quantity (a share of the remaining parent; 1 in the deadline hour, for every arm and
control) and acts at every slice on it (market share, passive share), through envs_xl's own slice
transition. Fills never exceed or reverse the remainder: the hour's quantity is a share in [0, 1]
of it and envs_xl fills at most what remains of the hour's quantity. Outside windows nothing is
traded. The deadline override of H and F (`Policy.override`): in the deadline hour the market share
is at least 1 / (slices left in the hour).

Settlement at the end of the deadline hour's last slice, for every parent with a remainder r:
    P_settle = max(B, P_dl) for a buy, min(B, P_dl) for a sell (P_dl = P_f at that moment)
    one market order of |r| at P_settle (1 + d + sgn(r) hs + (khat + ehat) r), uncapped
    (no participation cap, no gross check), khat = kappa_perm / ADV, ehat = eta / E[slice volume]
    of that hour; fee = taker fee x |r| x that price; then d += khat r.
    C_settle = |r| P_settle (d sgn(r) + hs + (khat + ehat)|r|) + fee; cash -= r P_settle + C_settle.

Shortfall of parent j (asset a, directive k), signed like q_j (positive = cost):
    S_j = sum_f [sgn(q)(p_f - B)|x_f| + c_f] + sgn(q)(P_settle - B)|r| + C_settle,  N_j = |q| B
    timing_j = sum_f sgn(q)(P_f,f - B)|x_f| + sgn(q)(P_settle - B)|r|   (P_f,f: fundamental at the
               fill's slice, the price envs_xl's fill formula starts from)
    cost_j = S_j - timing_j: spread, temporary and permanent impact (carried d included), fees,
             C_settle.
Each fill's cost and timing are computed from envs_xl's execution-price identity term by term
(no difference of large balances), and tested against the account's cash.

Surcharge (the execution study's control environments, `xl/exec_env.py`; off by default): with
`surcharge` [H], a fraction of arrival notional per hour, every unit executed in hour h, by a market
order, a passive order or the settlement, adds surcharge[h] B to `state_j`, and S = cost + timing +
state. It is booked in the shortfall only: cash, weights and fills do not change. `signal` [H, d] is
what an executor is shown at each hour start (`MHour.signal`). With both off no number changes.
"""
from __future__ import annotations

import math
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import paths  # noqa: F401
from envs_xl.config import EnvParams  # noqa: E402
from envs_xl.env import Info, _gross_scale, _two_sum  # noqa: E402

from . import mandate as M  # noqa: E402
from .backend import SimBackend  # noqa: E402
from .config import WARMUP, M1Env, PPOConfig, RunCfg  # noqa: E402
from .market import MarketEp  # noqa: E402

F32 = jnp.float32
TINY = 1e-12
EPISODE_HOURS = M.DIRECTIVE_EVERY_H * M.DIRECTIVES_PER_EPISODE  # 168
MAX_GROSS = 2.0
RUIN_OFF = -1e30  # ruin_frac: value < -1e30 x v0 never happens
GROSS_TOL = 1e-4  # near the cap (a diagnostic, never a failure): gross / value >= max_gross (1 - GROSS_TOL)
TAPES = ("mandate", "equal_weight")
_INFO0 = Info(*([jnp.float32(0.0)] * len(Info._fields)))
CONTROLS = ("twap", "immediate", "hourly", "passive_first")
# Fixed-pace control family (docs/hrl-search.md, amendment A3; review 3, finding 5): constant
# market and passive shares of the whole remaining parent at every slice, with the learned arms'
# deadline override. Reported next to the mandatory controls; its best member is chosen on
# validation, never on the evaluation set. Per-slice shares as half-lives in slices: 48 (4 h),
# 24 (2 h, the review's 1 - 0.5^(1/24)) and 12 (1 h) for the market leg; none, 24 slices and one
# slice (0.5) for the passive leg.
FIXED_MARKET = (1.0 - 0.5 ** (1 / 48), 1.0 - 0.5 ** (1 / 24), 1.0 - 0.5 ** (1 / 12))
FIXED_PASSIVE = (0.0, 1.0 - 0.5 ** (1 / 24), 0.5)
FIXED_PACE = {f"fixed_m{i}_p{j}": (m, p) for i, m in enumerate(FIXED_MARKET)
              for j, p in enumerate(FIXED_PASSIVE)}


# ------------------------------------------------------------------------------------------------
# Run shape and parameters
# ------------------------------------------------------------------------------------------------
def task_rc(preset: str = "m", n_envs: int = 128, horizon: int = EPISODE_HOURS,
            ppo: PPOConfig | None = None, **kw) -> RunCfg:
    """The XL run shape of the mandate task: 5-minute execution, 168-hour episodes after XL's
    warm-up (217 bars), so the market inputs at the first decision are those of every XL run."""
    return RunCfg(preset=preset, execution=True, horizon=horizon, warmup=WARMUP, n_envs=n_envs,
                  m1env=M1Env(horizon=horizon, warmup=WARMUP), ppo=ppo or PPOConfig(), **kw)


def task_params(pe: EnvParams, max_gross: float = MAX_GROSS) -> EnvParams:
    """The execution account: funding line (envs_xl lets cash go negative), the gross cap (2; the
    execution study passes `exec_env.MAX_GROSS`), ruin disabled."""
    return pe._replace(max_gross=jnp.asarray(max_gross, F32), ruin_frac=jnp.asarray(RUIN_OFF, F32))


def cost_scale(pe: EnvParams, k: float) -> EnvParams:
    """Every cost component times k (the doubled-cost check uses k = 2): half spreads, temporary
    impact (eta), permanent impact (kappa_perm), taker and maker fees. Nothing else changes:
    volumes, depth, participation cap and prices are those of k = 1."""
    k = jnp.asarray(k, F32)
    return pe._replace(eta=pe.eta * k, kappa_perm=pe.kappa_perm * k,
                       half_spread=pe.half_spread * k, taker_fee=pe.taker_fee * k,
                       maker_fee=pe.maker_fee * k)


def n_directives(horizon: int) -> int:
    return int(math.ceil(horizon / M.DIRECTIVE_EVERY_H))


# ------------------------------------------------------------------------------------------------
# What a policy sees
# ------------------------------------------------------------------------------------------------
class MHour(NamedTuple):
    """Before hour h's trading: the environment state at the hour start and the market inputs of
    bar warmup + h (bars <= the decision moment only)."""

    h: jax.Array  # [] hour of the episode
    fresh: jax.Array  # [] bool, a directive was issued at this hour
    hours_left: jax.Array  # [] hours to the deadline, this hour included (0 outside a window)
    is_dl: jax.Array  # [] bool, this is the deadline hour
    active: jax.Array  # [N] bool, an active parent on the asset
    q: jax.Array  # [N] parent (units, signed)
    B: jax.Array  # [N] arrival benchmark (fundamental at issue)
    rem: jax.Array  # [N] remaining parent (units)
    v_ref: jax.Array  # [] reference value at issue
    pos: jax.Array  # [N]
    px: jax.Array  # [N] fundamental now
    mid: jax.Array  # [N] mid now (own permanent impact included)
    value: jax.Array  # []
    weights: jax.Array  # [N]
    cash_w: jax.Array  # []
    half_spread: jax.Array  # [N] last observed half spread
    close: jax.Array  # [N] bar close (= px)
    volume: jax.Array  # [N] bar notional volume
    sigma: jax.Array  # [N] trailing 24-bar volatility of hourly log returns
    ret: jax.Array  # [N] bar log return
    mkt: jax.Array  # [N, m] market inputs (M1's features, ELTRA outputs, or zeros)
    signal: jax.Array | None = None  # [d] the hour's global signal (execution study; None: off)


class MSlice(NamedTuple):
    """Before slice j of hour h (envs_xl's convention: at slice 0 the observation from before the
    hour, then the observation after each slice)."""

    j: jax.Array  # []
    hour: MHour  # the hour's inputs (held through the hour)
    rem: jax.Array  # [N] remaining parent before this slice
    qty_h: jax.Array  # [N] the hour's quantity
    rem_h: jax.Array  # [N] remaining of the hour's quantity
    pos: jax.Array
    px: jax.Array
    mid: jax.Array
    value: jax.Array
    sub_ret: jax.Array  # [N] last slice log return of the mid
    volume: jax.Array  # [N] last slice volume / regime-free baseline
    half_spread: jax.Array  # [N]


class Policy(NamedTuple):
    """An executor of the tape. `hour(pc, MHour, key) -> (share [N], pc, aux)`: the share of the
    remaining parent to work this hour; `slice(pc, MSlice, key) -> (aggr [N], passive [N], pc,
    aux)`. `override`: the deadline override of H and F (section 4.4)."""

    init: Callable
    hour: Callable
    slice: Callable
    override: bool = False
    cadences: tuple[int, ...] = ()  # hours per hour-level decision (decisions counted per day)
    slice_level: bool = False  # a decision per asset at every slice
    # remap(pc, src [N], new [N]) -> pc: per-asset state when assets change places (the replay's
    # slots at a month start; src[i] the slot that held slot i's asset, `new` an entrant). The
    # simulator's assets never move, so it never calls it.
    remap: Callable | None = None
    passive: bool = True  # False: every passive share is 0 (market orders only; amendment A3)
    queue_reset: bool = False  # True: a resting order loses its queue position whenever its quote
    #                            (the post-market mid it executes against) changed since the slice
    #                            at which it rested: a move of the fundamental or the displacement
    #                            of the current market leg (envs_xl has no tick grid, so the touch
    #                            reprices whenever these move; done here, envs_xl unchanged)


# ------------------------------------------------------------------------------------------------
# Controls (section 4.4), slice by slice. R: remaining parent; n: slices left to the deadline,
# this slice included; h: hours left, this hour included.
# ------------------------------------------------------------------------------------------------
def _ones_share(pc, mh: MHour, key):
    return jnp.ones_like(mh.rem), pc, None


def _hourly_share(pc, mh: MHour, key):  # the hour's quantity R / h
    return jnp.broadcast_to(1.0 / jnp.maximum(mh.hours_left, 1).astype(F32), mh.rem.shape), pc, None


def control(name: str, n_sub: int = 12, catch_up: int = 3) -> Policy:
    """TWAP to the deadline: a market order of R / n at every slice. Immediate: a market order of
    R at every slice (capped by participation). Hourly slice: at the hour's first slice a market
    order of R / h; what the cap leaves of it is re-sent at the hour's later slices. Passive-first:
    the hour's quantity R / h rests at the touch for the first 9 slices, and what remains of it
    goes as TWAP market orders over the last 3 (the deadline hour uses the whole remainder, as
    h = 1 there)."""
    L = n_sub
    z = lambda ms: jnp.zeros_like(ms.rem)  # noqa: E731

    if name == "twap":
        def sl(pc, ms: MSlice, key):
            n = (jnp.maximum(ms.hour.hours_left, 1) * L - ms.j).astype(F32)
            return jnp.broadcast_to(1.0 / n, ms.rem.shape), z(ms), pc, None
        return Policy(lambda n: (), _ones_share, sl)
    if name == "immediate":
        return Policy(lambda n: (), _ones_share,
                      lambda pc, ms, key: (jnp.ones_like(ms.rem), z(ms), pc, None))
    if name == "hourly":
        return Policy(lambda n: (), _hourly_share,
                      lambda pc, ms, key: (jnp.ones_like(ms.rem), z(ms), pc, None))
    if name == "passive_first":
        def sl(pc, ms: MSlice, key):
            late = ms.j >= L - catch_up
            a = jnp.where(late, 1.0 / (L - ms.j).astype(F32), 0.0)
            return (jnp.broadcast_to(a, ms.rem.shape),
                    jnp.broadcast_to(jnp.where(late, 0.0, 1.0), ms.rem.shape), pc, None)
        return Policy(lambda n: (), _hourly_share, sl)
    if name in FIXED_PACE:
        return fixed_pace(*FIXED_PACE[name])
    raise ValueError(f"unknown control {name!r}; one of {CONTROLS + tuple(FIXED_PACE)}")


def fixed_pace(m, p) -> Policy:
    """A member of the fixed-pace family: market share m and passive share p of the whole
    remaining parent at every slice, with the deadline override (m, p may be traced, so one
    compiled program serves every member)."""
    return Policy(lambda n: (), _ones_share,
                  lambda pc, ms, key: (jnp.full_like(ms.rem, m), jnp.full_like(ms.rem, p), pc, None),
                  override=True)


# ------------------------------------------------------------------------------------------------
# One episode
# ------------------------------------------------------------------------------------------------
class Parents(NamedTuple):
    """Per directive and asset [K, N] (and per directive [K]); filled at each settlement."""

    q: jax.Array
    B: jax.Array
    notional: jax.Array  # N_j = |q| B
    S: jax.Array  # shortfall (currency, positive = cost)
    cost: jax.Array
    timing: jax.Array
    fee: jax.Array  # fees inside S (fills and settlement)
    filled: jax.Array  # units filled before settlement (signed)
    settled: jax.Array  # units settled (signed remainder r)
    unfilled: jax.Array  # |r| B
    c_settle: jax.Array
    adv: jax.Array  # ADV at arrival (notional: ADV units x B)
    dev: jax.Array  # integrated |inventory - TWAP schedule| x B over the window's slices
    mkt_filled: jax.Array  # units filled by market orders (signed)
    pas_filled: jax.Array  # units filled by passive orders (signed)
    requeues: jax.Array  # slices at which a resting order went to the back of the queue
    t_settle: jax.Array  # the settlement's timing part (sgn(q) (P_settle - B) |r|)
    min_px: jax.Array  # lowest execution price of the parent's fills and settlement / B (1: none)
    rv_settle: jax.Array  # settled |r| / expected slice volume of the settlement's hour
    slices: jax.Array  # [K] slices in the window (12 D)
    v_ref: jax.Array  # [K]
    issue: jax.Array  # [K] issue hour
    deadline: jax.Array  # [K] deadline (hours)
    # the surcharge inside S and its three sources (None without a surcharge)
    state: jax.Array | None = None  # surcharge on every unit executed (currency)
    state_mkt: jax.Array | None = None  # ... by market orders
    state_pas: jax.Array | None = None  # ... by passive orders
    state_settle: jax.Array | None = None  # ... by the settlement


class Steps(NamedTuple):
    """Per hour [H] and per hour, slice and asset [H, L, N]: what the arms' rewards need."""

    cost: jax.Array  # [H, L, N] cost of the slice's fills; the settlement's C_settle at its slice
    timing: jax.Array  # [H, L, N] timing of the fills; the settlement's price part at its slice
    rem_frac: jax.Array  # [H, L, N] |remaining after the slice| / |q| (active parents)
    active: jax.Array  # [H, L, N] bool: active parent during the slice
    worked: jax.Array  # [H, L, N] bool: something of the hour's quantity left before the slice
    rem_pos: jax.Array  # [H, L, N] bool: something of the parent left before the slice
    done: jax.Array  # [H, L, N] bool: the parent ends at this slice (its deadline's last slice)
    is_dl: jax.Array  # [H] bool
    active_h: jax.Array  # [H] bool: inside a directive's window
    v_ref: jax.Array  # [H]
    # the simulator's per-leg fills (the replay's task, `mtask_real`, has no legs: None there)
    mkt: jax.Array | None = None  # [H, L, N] units filled by the market leg (signed)
    pas: jax.Array | None = None  # [H, L, N] units filled by the passive leg (signed)
    state: jax.Array | None = None  # [H, L, N] surcharge of the fills; the settlement's at its slice


class EpOut(NamedTuple):
    parents: Parents
    steps: Steps
    gross_bound: jax.Array  # [] bool: envs_xl's gross check scaled a leg at some slice, or a
    #                          settlement left gross / value at the cap (`settle_cap`)
    bad: jax.Array  # [] bool: a non-finite action (raw or squashed), value or shortfall
    decisions: jax.Array  # [] policy evaluations (hour-level + slice-level per asset)
    value_end: jax.Array  # [] account value at the end
    cash_end: jax.Array  # [] account cash at the end
    pos_end: jax.Array  # [N]
    u_ref_end: jax.Array  # [N]
    max_gross: jax.Array  # [] largest gross / value seen (slices and settlements)
    # the simulator's evidence of review 3 (defaults for the replay's task, `mtask_real`, which
    # has neither a gross check nor passive legs)
    px_bad: jax.Array = jnp.bool_(False)  # [] bool: a fill or a settlement at a non-positive (or
    #                                         non-finite) price
    gross_legs: jax.Array = jnp.float32(0.0)  # [] legs (slice x asset x leg) scaled by the gross check
    near_cap: jax.Array = jnp.bool_(False)  # [] bool: an ordinary slice ended at gross / value
    #                                           >= max_gross (1 - GROSS_TOL) without a scaled leg
    #                                           (diagnostic, never a failure)
    decisions_active: jax.Array = jnp.float32(0.0)  # [] decisions in a window on an asset with
    #                                                 something left
    settle_cap: jax.Array = jnp.bool_(False)  # [] bool: a settlement (uncapped, no gross check)
    #                                           left gross / value at max_gross (1 - GROSS_TOL) or
    #                                           above: a failure, as before review 3


class HX(NamedTuple):
    h: jax.Array
    hkey: jax.Array
    close: jax.Array
    volume: jax.Array
    sigma: jax.Array
    ret: jax.Array
    mkt: jax.Array
    elig: jax.Array


def hours_of(ep: MarketEp, backend: SimBackend, mkt: jax.Array) -> HX:
    rc = backend.rc
    keys = backend.hour_keys(ep)[rc.warmup: rc.warmup + rc.horizon]
    return HX(jnp.arange(rc.horizon), keys, ep.close, ep.volume, ep.sigma, ep.ret, mkt, ep.elig)


def _sgn(x):
    return jnp.sign(x).astype(F32)


def _same_side(x, q):
    """x clipped to the side of q (0 if it crossed): a remainder never reverses its parent."""
    sg = _sgn(q)
    return sg * jnp.maximum(sg * x, 0.0)


def gross_legs(s, aggr, passive, info, pf, v_before, pe: EnvParams):
    """envs_xl's two gross-exposure decisions of this slice, per leg and asset: (market scaled [N],
    passive scaled [N]). Each is envs_xl's own `_gross_scale` applied to the very inputs `_slice`
    gives it (the market request after the participation cap; the passive request from the queue,
    the side flow and the room the market fill left, with the market fill envs_xl made), with the
    state before the slice and its pre-trade value. A leg is scaled when its factor is below 1:
    no tolerance and no proximity test (review 3, finding 4), so an unreachable cap flags nothing
    and a reduction of any size is flagged. Being near the cap is reported apart (`near_cap`)."""
    j = s.sub
    vol, fb = s.vol[j], s.flow_bid[j]
    cap = pe.participation * vol
    pos_tot = s.pos + s.pos_lo
    passive = jnp.clip(jnp.asarray(passive, F32), 0.0, 1.0)
    R = s.remaining
    mkt0, a_m = market_leg(s, aggr, pf, v_before, pe)
    mk = info.mkt_fill
    p_target = passive * (R - mk)
    requeue = jnp.abs(p_target) > jnp.abs(s.resting) * (1.0 + 1e-6)
    queue0 = jnp.where(requeue, s.depth, s.queue)
    side_flow = vol * jnp.where(p_target > 0, fb, 1.0 - fb)
    avail = jnp.maximum(side_flow - queue0, 0.0)
    room = jnp.maximum(cap - jnp.abs(mk), 0.0)
    pas0 = jnp.sign(p_target) * jnp.minimum(jnp.minimum(jnp.abs(p_target), avail), room)
    a_p = _gross_scale(pos_tot + mk, pas0, pf, v_before, pe.max_gross)
    # a requeue sends an existing resting order to the back (a first placement is not one)
    return ((a_m < 1.0) & (mkt0 != 0), (a_p < 1.0) & (pas0 != 0),
            requeue & (p_target != 0) & (jnp.abs(s.resting) > 0))


def market_leg(s, aggr, pf, v_before, pe: EnvParams):
    """envs_xl's market request of this slice after the participation cap, and its gross-check
    factor (`_slice`'s own formulas on its own inputs): the fill is their product."""
    vol = s.vol[s.sub]
    cap = pe.participation * vol
    aggr = jnp.clip(jnp.asarray(aggr, F32), 0.0, 1.0)
    mkt_req = aggr * s.remaining
    mkt0 = jnp.sign(mkt_req) * jnp.minimum(jnp.abs(mkt_req), cap)
    return mkt0, _gross_scale(s.pos + s.pos_lo, mkt0, pf, v_before, pe.max_gross)


def gross_scaled(s, aggr, passive, info, pe: EnvParams):
    """Did envs_xl's gross check scale a leg of this slice (any asset)? See `gross_legs`."""
    v, pf = _value_of(s, pe)
    m, p, _ = gross_legs(s, aggr, passive, info, pf, v, pe)
    return jnp.any(m) | jnp.any(p)


def _value_of(s, pe: EnvParams):
    """envs_xl's `XLEnv._value` (it uses no attribute of the environment)."""
    pf = pe.p0 * jnp.exp(s.x)
    return s.cash + (jnp.sum(s.pos * pf) + (s.cash_lo + jnp.sum(s.pos_lo * pf))), pf


def positive_prices(x, px) -> jax.Array:
    """True unless a leg with a nonzero quantity x executed at a non-positive or non-finite price
    px (the positive-price domain check of amendment A3; review 3, finding 9)."""
    return ~jnp.any((x != 0) & ~(jnp.isfinite(px) & (px > 0)))


def settle(env, s, r, B, side, pe: EnvParams):
    """Settlement of remainders r [N] (signed like their parents, side = sgn(q)) at the current
    moment: one uncapped market order of |r| per asset at the worst-of price, from envs_xl's
    execution-price identity with P_settle in place of the fundamental. Returns the new state and
    the parts {p_settle, px_exec, c_settle, timing, fee, cash_out, rv} per asset (rv: |r| over the
    hour's expected slice volume)."""
    _, pf = env._value(s, pe)
    khat = pe.kappa_perm / pe.adv
    ehat = s.eta_eff / s.ev
    hs, d = s.hs, s.d
    p_set = jnp.where(side > 0, jnp.maximum(B, pf), jnp.minimum(B, pf))
    sr = _sgn(r)
    px_exec = p_set * (1.0 + d + sr * hs + (khat + ehat) * r)
    fee = pe.taker_fee * jnp.abs(r) * px_exec
    c_set = jnp.abs(r) * p_set * (d * sr + hs + (khat + ehat) * jnp.abs(r)) + fee
    timing = side * (p_set - B) * jnp.abs(r)
    cash_out = r * p_set + c_set
    cash, cash_lo = _two_sum(s.cash, s.cash_lo, -jnp.sum(cash_out))
    pos, pos_lo = _two_sum(s.pos, s.pos_lo, r)
    d2 = d + khat * r
    s = s._replace(cash=cash, cash_lo=cash_lo, pos=pos, pos_lo=pos_lo, d=d2,
                   last_sub_ret=s.last_sub_ret + jnp.log((1.0 + d2) / (1.0 + d)))
    return s, dict(p_settle=p_set, px_exec=px_exec, c_settle=c_set, timing=timing, fee=fee,
                   cash_out=cash_out, rv=jnp.abs(r) / jnp.maximum(s.ev, TINY))


def run_episode(pol: Policy, ep: MarketEp, key, backend: SimBackend, pe: EnvParams,
                mkt: jax.Array | None = None, tape: str = "mandate", hx: HX | None = None, *,
                surcharge: jax.Array | None = None, signal: jax.Array | None = None):
    """One episode of the mandate task for one executor. `pe` must come from `task_params` (and
    `cost_scale` for the doubled-cost check). `mkt` [H, N, m] are the market inputs the policy
    sees (zeros if None). `surcharge` [H] (fractions of arrival notional) and `signal` ([H] or
    [H, d], shown to the policy) are the execution study's, off if None. Returns (EpOut, policy aux per
    hour [H, ...], policy aux per slice [H, L, ...])."""
    if tape not in TAPES:
        raise ValueError(f"tape must be one of {TAPES}")
    rc, env, L = backend.rc, backend.env, backend.L
    if not backend.cfg.execution or L < 2:
        raise ValueError("the mandate task needs 5-minute execution (RunCfg.execution=True)")
    H, N = rc.horizon, backend.n
    if H % M.DIRECTIVE_EVERY_H:
        raise ValueError(f"the episode ({H} h) must be a whole number of {M.DIRECTIVE_EVERY_H}-hour "
                         "directives, so that every directive settles inside it")
    Kd = n_directives(H)
    pe = backend.params(ep, pe)
    if mkt is None:
        mkt = jnp.zeros((H, N, 1), F32)
    hx = hours_of(ep, backend, mkt) if hx is None else hx
    booked = surcharge is not None
    if booked:
        surcharge = jnp.asarray(surcharge, F32)
        if surcharge.shape != (H,):
            raise ValueError(f"surcharge has shape {surcharge.shape}, not ({H},)")
    if signal is not None:
        signal = jnp.asarray(signal, F32)
        signal = signal[:, None] if signal.ndim == 1 else signal
        if signal.ndim != 2 or signal.shape[0] != H:
            raise ValueError(f"signal has shape {signal.shape}, not ({H},) or ({H}, d)")
    s0 = backend.start(ep, pe)
    dkey = M.directive_key_sim(ep.key)
    khat = pe.kappa_perm / pe.adv
    zN = jnp.zeros(N, F32)
    zK = jnp.zeros((Kd, N), F32)
    parents0 = Parents(**{f: zK for f in Parents._fields
                          if f not in PER_DIRECTIVE and (booked or f not in STATE_FIELDS)},
                       slices=jnp.zeros(Kd, F32), v_ref=jnp.zeros(Kd, F32),
                       issue=jnp.zeros(Kd, F32), deadline=jnp.zeros(Kd, F32))
    pc0 = pol.init(N)
    inf = jnp.full(N, jnp.inf, F32)

    # directive state: k, q, B, rem, issue hour, deadline end hour, v_ref, D
    dir0 = (jnp.int32(-1), zN, jnp.ones(N, F32), zN, jnp.int32(-1), jnp.int32(-1), jnp.float32(0.0),
            jnp.int32(0))
    # cost, timing, fee, filled, dev, market, passive, requeues, lowest price / B of the parents
    acc0 = (zN, zN, zN, zN, zN, zN, zN, zN, inf)
    state0 = (zN, zN, zN) if booked else None  # surcharge: total, market, passive
    ref0 = (zN, jnp.asarray(pe.v0, F32), jnp.float32(0.0))  # u_ref, cash_ref (hi, lo)
    # gross_bound, bad, max gross, decisions, px_bad, scaled legs, near cap, active decisions,
    # settlement at the cap
    flags0 = (jnp.bool_(False), jnp.bool_(False), jnp.float32(0.0), jnp.float32(0.0),
              jnp.bool_(False), jnp.float32(0.0), jnp.bool_(False), jnp.float32(0.0),
              jnp.bool_(False))

    def hour(carry, xs):
        x, sur_h, sig_h = xs  # (HX, [] surcharge or None, [d] signal or None)
        s, pc, ref, drv, acc, st_acc, par, flags, key = carry
        gross_bound, bad, gmax, ndec, px_bad, n_legs, near, nact, scap = flags
        h = x.h
        v0_, pf0 = env._value(s, pe)
        # ---- directive issue (hours 0, 24, ...): the tape, from the reference portfolio
        issue_now = (h % M.DIRECTIVE_EVERY_H) == 0
        k_new = h // M.DIRECTIVE_EVERY_H
        elig = x.elig > 0
        w, _, Dk = M.draw_directive(dkey, k_new, elig)
        if tape == "equal_weight":
            w = elig.astype(F32) / jnp.maximum(jnp.sum(elig), 1)
        u_ref, c_hi, c_lo = ref
        v_ref_new = c_hi + (jnp.sum(u_ref * pf0) + c_lo)
        q_new = M.parent_units(w, v_ref_new, pf0, u_ref)
        c_hi2, c_lo2 = _two_sum(c_hi, c_lo, -jnp.sum(q_new * pf0))
        ref = jax.tree_util.tree_map(lambda a, b: jnp.where(issue_now, a, b),
                                     (u_ref + q_new, c_hi2, c_lo2), ref)
        k, q, B, rem, iss, dl_end, v_ref, D = drv
        drv = jax.tree_util.tree_map(
            lambda a, b: jnp.where(issue_now, a, b),
            (k_new.astype(jnp.int32), q_new, pf0, q_new, h.astype(jnp.int32),
             (h + Dk - 1).astype(jnp.int32), v_ref_new, Dk.astype(jnp.int32)), drv)
        acc = tuple(jnp.where(issue_now, jnp.full_like(a, a0), a) for a, a0 in
                    zip(acc, (0.0,) * 8 + (jnp.inf,)))
        if booked:
            st_acc = tuple(jnp.where(issue_now, 0.0, a) for a in st_acc)
        k, q, B, rem, iss, dl_end, v_ref, D = drv
        in_win = (h >= iss) & (h <= dl_end)
        act = in_win & (q != 0)
        is_dl = in_win & (h == dl_end)
        hours_left = jnp.where(in_win, dl_end - h + 1, 0)
        sg = _sgn(q)
        # ---- the hour's quantity
        obs_pre = env._obs(s, pe)
        pos0 = backend.pos(s)
        mh = MHour(h=h, fresh=issue_now, hours_left=hours_left, is_dl=is_dl, active=act, q=q, B=B, rem=rem,
                   v_ref=v_ref, pos=pos0, px=pf0, mid=pf0 * (1.0 + s.d), value=v0_,
                   weights=obs_pre.weights, cash_w=obs_pre.cash_w, half_spread=obs_pre.half_spread,
                   close=x.close, volume=x.volume, sigma=x.sigma, ret=x.ret, mkt=x.mkt,
                   signal=sig_h)
        key, k_h, k_s = jax.random.split(key, 3)
        live = jnp.any(act & (jnp.abs(rem) > 0))  # something left to work at the hour's start
        share, pc, aux_h = pol.hour(pc, mh, k_h)
        bad = bad | ~jnp.all(jnp.isfinite(share))
        share = jnp.where(is_dl, 1.0, jnp.clip(jnp.nan_to_num(share), 0.0, 1.0))
        qty_h = jnp.where(act, share * rem, 0.0)
        # ---- the hour in envs_xl: market plan, then the parent set to the hour's quantity
        s = env._plan_hour(s, x.hkey, pe)
        _, pfh = env._value(s, pe)
        s = s._replace(parent=qty_h, remaining=qty_h, resting=zN, queue=zN,
                       arrival=pfh * (1.0 + s.d), filled=zN, paid=zN, w_target=zN)
        ehat = s.eta_eff / s.ev
        hs = s.hs

        def sl(c, j):
            s, pc, key, bad, gb, gm, filled_h, dev, mk_h, ps_h, rq_h, mpx, pxb, nlg, nr, na, qprev = c
            o = env._obs(s, pe)
            o = jax.tree_util.tree_map(lambda a, b: jnp.where(j == 0, a, b), obs_pre, o)
            vv, pf = env._value(s, pe)
            # the parent's remainder: what was not given to this hour, plus envs_xl's own remainder
            # of the hour's quantity (which never crosses zero), so it never reverses
            rem_now = _same_side(rem - qty_h + s.remaining, q)
            ms = MSlice(j=j, hour=mh, rem=rem_now, qty_h=qty_h, rem_h=s.remaining,
                        pos=backend.pos(s), px=pf, mid=pf * (1.0 + s.d), value=vv,
                        sub_ret=o.sub_ret, volume=o.volume, half_spread=o.half_spread)
            key, kk = jax.random.split(key)
            aggr, passive, pc, aux = pol.slice(pc, ms, kk)
            bad = bad | ~jnp.all(jnp.isfinite(aggr)) | ~jnp.all(jnp.isfinite(passive))
            aggr = jnp.clip(jnp.nan_to_num(aggr), 0.0, 1.0)
            passive = jnp.clip(jnp.nan_to_num(passive), 0.0, 1.0)
            if not pol.passive:
                passive = jnp.zeros_like(passive)
            if pol.override:
                aggr = jnp.where(is_dl, jnp.maximum(aggr, 1.0 / (L - j).astype(F32)), aggr)
            aggr = jnp.where(act, aggr, 0.0)
            passive = jnp.where(act, passive, 0.0)
            worked = act & (jnp.abs(s.remaining) > 0)
            na = na + jnp.sum((act & (jnp.abs(rem_now) > 0)).astype(F32)) if pol.slice_level else na
            forced = jnp.zeros(N, bool)
            if pol.queue_reset:  # the quote moved: the resting order loses its place in the queue
                m0, a_m = market_leg(s, aggr, pf, vv, pe)
                quote = pf * (1.0 + s.d + khat * (m0 * a_m))
                forced = (jnp.abs(s.resting) > 0) & (quote != qprev)
                s = s._replace(queue=jnp.where(forced, s.depth, s.queue))
            d0 = s.d
            s_pre = s
            s, _, info = env._slice(s, aggr, passive, pe)
            g_m, g_p, rq = gross_legs(s_pre, aggr, passive, info, pf, vv, pe)
            gb = gb | jnp.any(g_m) | jnp.any(g_p)
            nlg = nlg + jnp.sum(g_m.astype(F32)) + jnp.sum(g_p.astype(F32))
            nr = nr | (info.gross >= pe.max_gross * (1.0 - GROSS_TOL))
            s = s._replace(sub=jnp.minimum(s.sub + 1, L - 1))
            mk, ps = info.mkt_fill, info.pas_fill
            d1 = d0 + khat * mk
            # envs_xl's execution prices, term by term: market pf (1 + d0 + sgn hs + (khat+ehat) x),
            # passive pf (1 + d1 - sgn hs + khat x); fees on the execution price
            pm = pf * (1.0 + d0 + _sgn(mk) * hs + (khat + ehat) * mk)
            pp = pf * (1.0 + d1 - _sgn(ps) * hs + khat * ps)
            pxb = pxb | ~positive_prices(mk, pm) | ~positive_prices(ps, pp)
            mpx = jnp.minimum(mpx, jnp.minimum(jnp.where(mk != 0, pm, jnp.inf),
                                               jnp.where(ps != 0, pp, jnp.inf)) / B)
            qprev = pf * (1.0 + d1)  # the quote this slice's passive order rested against
            fee = pe.taker_fee * jnp.abs(mk) * pm + pe.maker_fee * jnp.abs(ps) * pp
            cost = (mk * pf * (d0 + _sgn(mk) * hs + (khat + ehat) * mk)
                    + ps * pf * (d1 - _sgn(ps) * hs + khat * ps) + fee)
            fill = mk + ps
            timing = fill * (pf - B)
            filled_h = filled_h + fill
            mk_h, ps_h = mk_h + mk, ps_h + ps
            rq_h = rq_h + (rq | (forced & (passive * (s_pre.remaining - mk) != 0))).astype(F32)
            rem_after = _same_side(rem - qty_h + s.remaining, q)
            gm = jnp.maximum(gm, info.gross)
            # inventory against the TWAP schedule at the end of this slice
            e = ((h - iss) * L + j + 1).astype(F32)
            n_tot = (D * L).astype(F32)
            dev = dev + jnp.where(act, jnp.abs(rem_after - q * (1.0 - e / n_tot)) * B, 0.0)
            rf = jnp.where(act, jnp.abs(rem_after) / jnp.maximum(jnp.abs(q), TINY), 0.0)
            out = (cost, timing, fee, rf, act, worked, act & (jnp.abs(rem_now) > 0), mk, ps)
            return (s, pc, key, bad, gb, gm, filled_h, dev, mk_h, ps_h, rq_h, mpx, pxb, nlg, nr,
                    na, qprev), (out, aux)

        c0 = (s, pc, k_s, bad, gross_bound, gmax, zN, acc[4], zN, zN, zN, acc[8], px_bad, n_legs,
              near, nact, zN)
        (s, pc, _, bad, gross_bound, gmax, filled_h, dev, mk_h, ps_h, rq_h, mpx, px_bad, n_legs,
         near, nact, _), (outs, aux_s) = jax.lax.scan(sl, c0, jnp.arange(L), unroll=rc.unroll)
        cost_s, tim_s, fee_s, rf_s, act_s, worked_s, rpos_s, mk_s, ps_s = outs
        # ---- settlement at the end of the deadline hour's last slice
        rem_end = _same_side(rem - qty_h + s.remaining, q)
        r = jnp.where(act & is_dl, rem_end, 0.0)
        s, st = settle(env, s, r, B, sg, pe)
        c_set, tim_set, fee_set = st["c_settle"], st["timing"], st["fee"]
        px_bad = px_bad | ~positive_prices(r, st["px_exec"])
        mpx = jnp.minimum(mpx, jnp.where(r != 0, st["px_exec"], jnp.inf) / B)
        v_set, pf_set = env._value(s, pe)
        g_set = jnp.sum(jnp.abs(backend.pos(s)) * pf_set) / jnp.maximum(v_set, TINY)
        gmax = jnp.maximum(gmax, jnp.where(is_dl, g_set, 0.0))
        scap = scap | (is_dl & (g_set >= pe.max_gross * (1.0 - GROSS_TOL)))
        last = (jnp.arange(L) == L - 1)[:, None]
        cost_s = cost_s + jnp.where(last, c_set, 0.0)
        tim_s = tim_s + jnp.where(last, tim_set, 0.0)
        fee_s = fee_s + jnp.where(last, fee_set, 0.0)
        done_s = act_s & is_dl & last
        # ---- the hour's end in envs_xl (clock, observed returns)
        s, _, _ = env._end_hour(s, _INFO0, pe)  # _end_hour only writes two fields of the Info
        # ---- per-parent accumulators and the record of the settled directive
        c_acc, t_acc, f_acc, fl_acc, _, m_acc, p_acc, q_acc, _ = acc
        c_acc = c_acc + cost_s.sum(0)
        t_acc = t_acc + tim_s.sum(0)
        f_acc = f_acc + fee_s.sum(0)
        fl_acc = fl_acc + filled_h
        acc = (c_acc, t_acc, f_acc, fl_acc, dev, m_acc + mk_h, p_acc + ps_h, q_acc + rq_h, mpx)
        S = c_acc + t_acc
        if booked:  # every unit executed in the hour, at its arrival price
            rate = sur_h * B
            st_s = rate * (jnp.abs(mk_s) + jnp.abs(ps_s)) + jnp.where(last, rate * jnp.abs(r), 0.0)
            st_acc = (st_acc[0] + st_s.sum(0), st_acc[1] + rate * jnp.abs(mk_h),
                      st_acc[2] + rate * jnp.abs(ps_h))
            S = S + st_acc[0]
        vals = Parents(q=q, B=B, notional=jnp.abs(q) * B, S=S, cost=c_acc, timing=t_acc, fee=f_acc,
                       filled=fl_acc, settled=r, unfilled=jnp.abs(r) * B, c_settle=c_set,
                       adv=pe.adv * B, dev=dev, mkt_filled=acc[5], pas_filled=acc[6],
                       requeues=acc[7], t_settle=tim_set,
                       min_px=jnp.where(jnp.isinf(mpx), 1.0, mpx), rv_settle=st["rv"],
                       slices=(D * L).astype(F32), v_ref=v_ref, issue=iss.astype(F32),
                       deadline=D.astype(F32))
        if booked:
            vals = vals._replace(state=st_acc[0], state_mkt=st_acc[1], state_pas=st_acc[2],
                                 state_settle=rate * jnp.abs(r))
        kk = jnp.clip(k, 0, Kd - 1)
        par = jax.tree_util.tree_map(lambda P, v: P.at[kk].set(jnp.where(is_dl, v, P[kk])), par, vals)
        rem = jnp.where(is_dl | ~act, 0.0, rem_end)
        drv = (k, q, B, rem, iss, dl_end, v_ref, D)
        bad = bad | ~jnp.isfinite(v_set) | ~jnp.all(jnp.isfinite(S))
        ndec = ndec + sum(((h % c) == 0).astype(F32) for c in pol.cadences) \
            + (L * N if pol.slice_level else 0.0)
        nact = nact + sum((((h % c) == 0) & live).astype(F32) for c in pol.cadences)
        step = (cost_s, tim_s, rf_s, act_s, worked_s, rpos_s, done_s, is_dl, in_win, v_ref, mk_s,
                ps_s) + ((st_s,) if booked else ())
        return (s, pc, ref, drv, acc, st_acc, par, (gross_bound, bad, gmax, ndec, px_bad, n_legs, near,
                                                    nact, scap), key), (step, aux_h, aux_s)

    carry0 = (s0, pc0, ref0, dir0, acc0, state0, parents0, flags0, key)
    (s, _, ref, _, _, _, par, flags, _), (steps, aux_h, aux_s) = jax.lax.scan(
        hour, carry0, (hx, surcharge, signal))
    gross_bound, bad, gmax, ndec, px_bad, n_legs, near, nact, scap = flags
    gross_bound = gross_bound | scap
    bad = bad | jnp.any(par.slices == 0)  # a directive that never settled
    v_end, _ = env._value(s, pe)
    out = EpOut(parents=par, steps=Steps(*steps), gross_bound=gross_bound, bad=bad,
                decisions=ndec, value_end=v_end, cash_end=s.cash + s.cash_lo,
                pos_end=backend.pos(s), u_ref_end=ref[0], max_gross=gmax, px_bad=px_bad,
                gross_legs=n_legs, near_cap=near, decisions_active=nact, settle_cap=scap)
    return out, aux_h, aux_s


# ------------------------------------------------------------------------------------------------
# Measures (numpy, on the host): section 4.3 and 5.5
# ------------------------------------------------------------------------------------------------
def parents_np(out) -> dict:
    """Per-parent arrays of a batch of episodes, float64, flattened over (episode, directive,
    asset), with the scoring mask (q != 0) and directive / episode indices. The denominator
    `notional` is recomputed as |q| B in float64 from the tape's own q and B (review 3, finding 2):
    a stored denominator never enters a measure; it is kept as `notional_stored` for the checks."""
    p = out.parents if hasattr(out, "parents") else out
    g = p.get if isinstance(p, dict) else (lambda f: getattr(p, f, None))
    q = np.asarray(g("q"), np.float64)
    E, K, N = q.shape
    d = {f: np.asarray(g(f), np.float64).reshape(-1) for f in PER_PARENT if g(f) is not None}
    d["notional_stored"] = d["notional"]
    d["notional"] = np.abs(d["q"]) * d["B"]
    d["slices"] = np.repeat(np.asarray(g("slices"), np.float64).reshape(E, K, 1), N, 2).reshape(-1)
    d["episode"] = np.repeat(np.arange(E), K * N)
    d["directive"] = np.repeat(np.arange(E * K), N)
    d["asset"] = np.tile(np.arange(N), E * K)
    d["scored"] = d["q"] != 0
    return d


PER_DIRECTIVE = ("slices", "v_ref", "issue", "deadline")
PER_PARENT = tuple(f for f in Parents._fields if f not in PER_DIRECTIVE)
STATE_FIELDS = ("state", "state_mkt", "state_pas", "state_settle")  # only with a surcharge


def pooled_is(d: dict, mask=None, ex_fee: bool = False, part: str = "S") -> float:
    """IS(P) = 1e4 sum S_j / sum N_j over the scored parents (bp of arrival notional). `part`: a field
    of S; "state" is 0 without a surcharge."""
    m = d["scored"] if mask is None else (d["scored"] & mask)
    if part in STATE_FIELDS and part not in d:
        return 0.0 if d["notional"][m].sum() > 0 else float("nan")
    num = d[part][m].sum() - (d["fee"][m].sum() if ex_fee else 0.0)
    den = d["notional"][m].sum()
    return float(1e4 * num / den) if den > 0 else float("nan")


def directive_is(d: dict) -> np.ndarray:
    """IS of each directive over its scored parents; directives without a scored parent are left
    out (section 5.5, N4)."""
    m = d["scored"]
    idx = d["directive"][m]
    n = int(d["directive"].max()) + 1 if d["directive"].size else 0
    num = np.bincount(idx, d["S"][m], n)
    den = np.bincount(idx, d["notional"][m], n)
    keep = den > 0
    return 1e4 * num[keep] / den[keep]


def cvar95(x: np.ndarray, beta: float = 0.95) -> float:
    """Rockafellar-Uryasev CVaR of the empirical distribution (item C; m1.execution.cvar_ru)."""
    x = np.sort(np.asarray(x, np.float64))
    n = x.size
    if n == 0:
        return float("nan")
    k = math.ceil(beta * n - 1e-9)
    return float(((k - beta * n) * x[k - 1] + x[k:].sum()) / ((1.0 - beta) * n))


def unfilled_frac(d: dict, mask=None) -> float:
    m = d["scored"] if mask is None else (d["scored"] & mask)
    den = d["notional"][m].sum()
    return float(d["unfilled"][m].sum() / den) if den > 0 else float("nan")


def adv_terciles(d: dict) -> np.ndarray:
    """Tercile (0, 1, 2) of each scored parent by its asset's ADV at arrival, formed once over all
    scored parents, ties by asset index (section 5.5, N1); -1 for unscored parents."""
    m = d["scored"]
    idx = np.flatnonzero(m)
    order = np.lexsort((d["asset"][idx], d["adv"][idx]))
    t = np.full(d["q"].shape, -1, np.int64)
    n = idx.size
    t[idx[order]] = np.minimum((np.arange(n) * 3) // max(n, 1), 2)
    return t


def summary(d: dict) -> dict:
    """Every measure of one executor on one set (descriptive)."""
    m = d["scored"]
    di = directive_is(d)
    extra = dict(is_state_bp=pooled_is(d, part="state")) if "state" in d else {}
    return dict(is_bp=pooled_is(d), is_ex_fee_bp=pooled_is(d, ex_fee=True),
                is_cost_bp=pooled_is(d, part="cost"), is_timing_bp=pooled_is(d, part="timing"),
                fee_bp=pooled_is(d, part="fee"), unfilled_frac=unfilled_frac(d),
                cvar95_directive_bp=cvar95(di), n_parents=int(m.sum()), n_directives=int(di.size),
                inventory_dev=float(d["dev"][m].sum() / max((d["notional"][m] * d["slices"][m]).sum(),
                                                             TINY)), **extra)


def mre(is_ex_fee_twap_bp: float, floor: float = 1.0) -> float:
    """MRE = max(1 bp, 0.10 x IS_ex-fee(TWAP)) (section 4.5). A non-finite TWAP IS raises."""
    if not math.isfinite(is_ex_fee_twap_bp):
        raise ValueError("IS_ex-fee(TWAP) is not finite: no MRE")
    return float(max(floor, 0.10 * is_ex_fee_twap_bp))


__all__ = ["EPISODE_HOURS", "MAX_GROSS", "PER_DIRECTIVE", "PER_PARENT", "STATE_FIELDS", "TAPES", "CONTROLS", "FIXED_PACE", "task_rc", "task_params",
           "cost_scale", "n_directives", "MHour", "MSlice", "Policy", "control", "Parents", "Steps",
           "EpOut", "HX", "hours_of", "settle", "fixed_pace", "gross_legs", "gross_scaled", "positive_prices", "run_episode", "parents_np", "pooled_is", "directive_is",
           "cvar95", "unfilled_frac", "adv_terciles", "summary", "mre"]
