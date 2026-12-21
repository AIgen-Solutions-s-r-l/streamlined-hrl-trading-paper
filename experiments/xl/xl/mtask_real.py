"""The HRL search's mandate task on the real-data replay (docs/hrl-search.md, sections 4.3-4.6).

The simulator's task is `xl/mtask.py`; this module is its replay counterpart and shares with it
everything whose definition is the same on both venues: the directive generator and the
reference portfolio (`xl.mandate`), what a policy sees (`mtask.MHour`, `mtask.MSlice`,
`mtask.Policy`), the controls' slice-by-slice rules (`mtask.control`), the record of an episode
(`mtask.Steps`, `mtask.EpOut`, the fields of `mtask.Parents`) and every measure (`mtask.pooled_is`,
`directive_is`, `cvar95`, `unfilled_frac`, `adv_terciles`, `summary`, `mre`). The arms H and F of
`xl/marms.py` run unchanged through `run_episode` below. What differs is forced by the venue.

Episode. 168 hours of the replay (`xl.real.RealBackend`, 20 point-in-time slots) from a start h0
whose first decision is at 00:00 UTC (the close of bar h0), started in cash. Decision hour
h = h0 + t is executed in the twelve 5-minute bars of hour h + 1 (envs_real's clock). Directives
at t = 0, 24, ..., 144: `mandate.draw_directive` with the key `PRNGKey(20261221)` folded with h0
(`mandate.directive_key_real`), over the slots tradable at the issue hour; w* in slot order. The
monthly top 20 changes at the decision hour whose bar closes at a month start, i.e. at an issue
hour, so a window (at most 24 hours from midnight) never crosses one.

Tape. The cost-free reference portfolio holds units per replay column (asset identity). At issue
its value V_ref is marked at the decision mark B (`mark5` at the decision, the benchmark), and the
parent of column c is q_c = w*_c V_ref / B_c - u_ref,c (`mandate.parent_units`), w*_c being the
weight of c's slot (0 for a column outside the slots: a held column that left the top 20 gets a
sale parent of its whole holding). Nothing in the tape depends on an executor.

Execution account. Every executor trades the tape in its own account: cash may go negative (the
funding line, no financing cost), the gross cap is 2 (envs_real's buy scaling against it, with
`max_gross = 2`), and the account never ends early (ruin off). Each hour inside a window the
executor sets the hour's quantity of each slot's parent (a share in [0, 1] of the remainder; 1 in
the deadline hour, for every executor) and, at every bar, the market share of what remains of it.
The replay has no passive orders: passive shares are ignored, for every executor. A bar's fill is
envs_real's (`env._desired_one`: at most the participation cap of the bar's quote volume at its
VWAP, nothing without a trade, never more than held), then envs_real's gross-cap scaling of buys.
Fills never exceed or reverse the remainder. Columns outside the slots with a parent (sales of
assets that left the top 20) are worked by envs_real's compulsory-exit pace only (at least TWAP
over the hour's remaining bars, of the whole remainder), the same for every executor.

Costs. A fill x at the bar's VWAP p pays fee + half spread + metaorder impact on its notional
|x| p, every component times `cost_scale` (envs_real's item B costs). The impact of a parent uses
sigma and ADV frozen at the directive's arrival (envs_real's as-of values at the issue hour) and
the absolute quote notional Q carried across the parent's hours: I(Q) = min(c sigma (Q/ADV)^gamma,
impact_cap) Q (`envs_real.env._impact_total`), each fill charged I(Q_after) - I(Q_before). Hence
splitting a parent across hours does not lower its impact (envs_real resets Q every hour).

Settlement at the end of the deadline hour's last bar, for every open parent with remainder r:
    P_dl = the mark then; P_settle = max(B, P_dl) for a buy, min(B, P_dl) for a sell;
    C_settle = |r| P_dl (fee + hs) + I(Q + |r| P_dl) - I(Q)   (times cost_scale; no cap);
    units += r; cash -= r P_settle + C_settle.
So the settlement is an uncapped market order of r at P_dl plus the worst-of adjustment
r (P_settle - P_dl), and a remainder never gains from a price move.

Exclusion by market data (the same for every executor). A parent is excluded from the endpoint if
its column has no trade in any bar of its window, or its listing episode ends inside the window
(envs_real's `exit5` at a bar of the window). It is still settled, at the last valid mark and
without cost: at the deadline (no trade: the gap-held mark) or at the exit bar (the mark before
it). At an exit bar every account, and the reference portfolio, writes its holding of the column
off at that mark (envs_real's write-off, haircut 0), so holdings stay on the tape.

Shortfall of parent j (signed like q_j; positive = cost), as in section 4.3:
    S_j = sum_f [sgn(q)(p_f - B)|x_f| + c_f] + sgn(q)(P_settle - B)|r| + C_settle,  N_j = |q| B
    timing_j = sum_f sgn(q)(p_f - B)|x_f| + sgn(q)(P_settle - B)|r|  (the whole price move)
    cost_j = sum_f c_f + C_settle  (fee, spread and frozen impact only; a better VWAP is timing)
"""
from __future__ import annotations

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import paths  # noqa: F401
from envs_real import data as D  # noqa: E402
from envs_real.env import SUBS, Config as RealConfig, _desired_one, _impact_total  # noqa: E402
from envs_xl.env import _two_sum  # noqa: E402

from . import mandate as M  # noqa: E402
from . import mtask as T  # noqa: E402
from .config import WARMUP  # noqa: E402
from .market import MarketEp  # noqa: E402

F32 = jnp.float32
TINY = 1e-12
EPISODE_HOURS = T.EPISODE_HOURS  # 168
MAX_GROSS = T.MAX_GROSS  # 2
GROSS_TOL = T.GROSS_TOL
TAPES = T.TAPES
CONTROLS = ("twap", "immediate", "hourly")  # passive-first needs passive orders: simulator only


# ------------------------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------------------------
def task_cfg(**kw) -> RealConfig:
    """The execution account on the replay: envs_real's item B costs and participation cap,
    `max_gross = 2`, the write-off at a listing episode's end with haircut 0 (settlement at the
    last valid mark). Ruin is off by construction: `run_episode` never ends an episode early."""
    cfg = RealConfig(episode_hours=EPISODE_HOURS, lookback=WARMUP + 1, max_gross=MAX_GROSS, **kw)
    if cfg.delist_haircut != 0.0 or cfg.exec_delay_5m != 0:
        raise ValueError("the mandate task settles at the last valid mark without delay")
    return cfg


def cost_scale(cfg: RealConfig, k: float) -> RealConfig:
    """Every cost component times k (the doubled-cost check uses k = 2): fee, half spread and
    impact, through envs_real's `cost_scale`. Volumes, the participation cap and prices are those
    of k = 1."""
    return dataclasses.replace(cfg, cost_scale=cfg.cost_scale * float(k))


def task_rc(n_envs: int = 128, horizon: int = EPISODE_HOURS, **kw):
    """The run shape (5-minute execution, 20 slots): `xl.real.RealBackend` sets warm-up 0."""
    return T.task_rc("m", n_envs=n_envs, horizon=horizon, **kw)


def directive_key(h0) -> jax.Array:
    """`mandate.directive_key_real(h0)` for a traced start hour (equal, tested)."""
    return jax.random.fold_in(jax.random.PRNGKey(M.REAL_ROOT), jnp.asarray(h0).astype(jnp.uint32))


# ------------------------------------------------------------------------------------------------
# Episode starts: 168-hour episodes whose first decision is at 00:00 UTC
# ------------------------------------------------------------------------------------------------
def test_starts(src, fold: int, horizon: int = EPISODE_HOURS) -> np.ndarray:
    """Consecutive, non-overlapping episodes tiling fold `fold`'s test block from its first hour
    (the block starts at 00:00 UTC), as long as a whole episode fits (the last days are dropped,
    as for 2026-H2 in section 5.3). Validated by `xl.real.validate_starts` (the fold's test block,
    a source ending at its end)."""
    from . import real as R  # noqa: PLC0415
    st = tile_test_block(fold, horizon)
    R.validate_starts(st, src, horizon, fold)
    return st


def tile_test_block(fold: int, horizon: int = EPISODE_HOURS) -> np.ndarray:
    """The planned evaluation starts of fold `fold` from the split alone (no data): consecutive
    `horizon`-hour episodes from the block's first hour, while a whole episode fits."""
    lo, hi = D.segment_bounds("test", fold)
    h0 = (lo - D.T0_MS) // D.HOUR_MS - 1  # the first decision closes at the block's start
    if (h0 + 1) % 24:
        raise ValueError("a test block that does not start at 00:00 UTC")
    st = []
    while D.T0_MS + (h0 + horizon + 1) * D.HOUR_MS <= hi:
        st.append(h0)
        h0 += horizon
    return np.asarray(st, np.int32)


def block_starts(src, block: str, fold: int, horizon: int = EPISODE_HOURS) -> np.ndarray:
    """Midnight starts of a training block (`xl.real_sampler.train_starts(..., midnight=True)`:
    inside the block, no slot changing asset). For `block="validation"` the selection set: the
    admissible starts taken greedily without overlap, in time order."""
    from . import real_sampler as S  # noqa: PLC0415
    if block not in ("train", "validation"):
        raise PermissionError(f"block {block!r}: the walk-forward campaign trains on `train` and "
                              "selects on `validation`; `test` is evaluation only and the "
                              "confirmation fit's range is not exploration data")
    st = S.train_starts(src, horizon, block, fold, midnight=True)
    if block == "train":
        return st
    out, nxt = [], -1
    for h in st.tolist():
        if h >= nxt:
            out.append(h)
            nxt = h + horizon
    return np.asarray(out, np.int32)


# ------------------------------------------------------------------------------------------------
# The record of one episode: mtask's fields per directive and replay column, plus the exclusion
# ------------------------------------------------------------------------------------------------
class Parents(NamedTuple):
    """`mtask.Parents`' fields per directive and column [K, C] (and per directive [K]), plus the
    replay's: `excluded` (by market data, section 4.3), `compulsory` (a sale of a column outside
    the slots, worked by envs_real's compulsory-exit pace), `orphan` (an open parent whose column
    left its slot without a listing end: never expected, reported)."""

    q: jax.Array
    B: jax.Array
    notional: jax.Array
    S: jax.Array
    cost: jax.Array
    timing: jax.Array
    fee: jax.Array
    filled: jax.Array
    settled: jax.Array
    unfilled: jax.Array
    c_settle: jax.Array
    adv: jax.Array  # ADV at arrival (quote notional per day, envs_real's as-of adv_30d)
    dev: jax.Array
    slices: jax.Array  # [K]
    v_ref: jax.Array  # [K]
    issue: jax.Array  # [K]
    deadline: jax.Array  # [K]
    excluded: jax.Array  # [K, C] bool
    compulsory: jax.Array  # [K, C] bool
    orphan: jax.Array  # [K, C] bool
    sigma: jax.Array  # [K, C] sigma at arrival (frozen for the parent's impact)
    traded: jax.Array  # [K, C] quote notional of the parent's fills and settlement (impact's Q)


PER_COL = ("q", "B", "notional", "S", "cost", "timing", "fee", "filled", "settled", "unfilled",
           "c_settle", "adv", "dev", "excluded", "compulsory", "orphan", "sigma", "traded")


class RX(NamedTuple):
    """Inputs of episode hour t (decision hour h0 + t), slot view, bars <= the decision only."""
    t: jax.Array
    close: jax.Array
    volume: jax.Array
    sigma: jax.Array
    ret: jax.Array
    mkt: jax.Array
    elig: jax.Array
    slot: jax.Array


def hours_of(ep: MarketEp, mkt: jax.Array) -> RX:
    H = ep.close.shape[0]
    return RX(jnp.arange(H), ep.close, ep.volume, ep.sigma, ep.ret, mkt, ep.elig, ep.slot)


def _sgn(x):
    return jnp.sign(x).astype(F32)


def _same_side(x, q):
    sg = _sgn(q)
    return sg * jnp.maximum(sg * x, 0.0)


def csum(x):
    """Sum over the last axis (the replay's columns) in column order, one addition after another.
    A column holding exact zeros (a pair that is a member only later in the source) leaves every
    partial sum unchanged, so no number depends on later membership (a tree reduction regroups
    the other terms when the number of columns changes)."""
    acc = x[..., 0]
    for i in range(1, x.shape[-1]):
        acc = acc + x[..., i]
    return acc


def impact(cfg: RealConfig, Q, adv0, sig0):
    """Total metaorder impact of quote notional Q, with sigma and ADV frozen at arrival."""
    return _impact_total(cfg, Q, adv0, sig0) * cfg.cost_scale


def fill_costs(cfg: RealConfig, fill, p, Q, adv0, sig0, hs):
    """(fee, spread, impact, notional) of fills `fill` at prices p, the parents' notional so far
    Q: envs_real's `_costs_one` with sigma and ADV frozen and Q carried across hours."""
    n = jnp.abs(fill) * p
    imp = impact(cfg, Q + n, adv0, sig0) - impact(cfg, Q, adv0, sig0)
    fee = cfg.fee_bps * 1e-4 * n * cfg.cost_scale
    spr = hs * n * cfg.cost_scale
    return fee, spr, imp, n


def settle(cfg: RealConfig, r, B, p_dl, Q, adv0, sig0, hs, side):
    """Settlement of remainders r (signed like their parents, side = sgn(q)) at the deadline mark
    p_dl: worst-of price, and the cost of one uncapped market order of |r| at p_dl."""
    p_set = jnp.where(side > 0, jnp.maximum(B, p_dl), jnp.minimum(B, p_dl))
    fee, spr, imp, n = fill_costs(cfg, r, p_dl, Q, adv0, sig0, hs)
    c_set = fee + spr + imp
    return dict(p_settle=p_set, c_settle=c_set, fee=fee, notional=n,
                timing=side * (p_set - B) * jnp.abs(r), cash_out=r * p_set + c_set)


# ------------------------------------------------------------------------------------------------
# The tape: the reference portfolio, in a pass of its own (no executor enters it)
# ------------------------------------------------------------------------------------------------
class RefTape(NamedTuple):
    """Per directive k [K] and column [K, C]: the parents, their benchmark, the reference value
    and deadline, and which parents are compulsory sales (a column outside the slots)."""

    q: jax.Array
    B: jax.Array
    v_ref: jax.Array
    D: jax.Array
    comp: jax.Array
    u_tgt: jax.Array  # [K, C] the reference's units after directive k (what every account settles to)
    u_ref_end: jax.Array  # [C] the reference's units at the episode's end
    bad: jax.Array  # [] a held column without a mark at an issue


def reference_tape(ep: MarketEp, backend, cfg: RealConfig, tape: str = "mandate") -> RefTape:
    """The cost-free reference portfolio of one episode (section 4.3): at issue hour 24 k it holds
    exactly w*_k, marked at the decision mark; at a listing end its holding of the column is
    written off at the mark before it (as every account's). One pass over the directives, so the
    tape is the same computation, bit for bit, whatever executor follows (tested)."""
    if tape not in TAPES:
        raise ValueError(f"tape must be one of {TAPES}")
    d = backend.src.data
    C = int(d.mark5.shape[1])
    H = backend.rc.horizon
    Kd = T.n_directives(H)
    h0 = ep.key[0].astype(jnp.int32)
    dkey = directive_key(ep.key[0])
    W = SUBS * M.DIRECTIVE_EVERY_H

    def one(carry, k):
        u_ref, c_hi, c_lo, bad = carry
        t = k * M.DIRECTIVE_EVERY_H
        h = h0 + t
        slots = ep.slot[t]
        ok = slots >= 0
        ci = jnp.where(ok, slots, 0)
        in_slot = jnp.zeros(C, jnp.int32).at[ci].add(ok.astype(jnp.int32)) > 0
        elig = ep.elig[t] > 0
        w, _, Dk = M.draw_directive(dkey, k, elig)
        if tape == "equal_weight":
            w = elig.astype(F32) / jnp.maximum(jnp.sum(elig), 1)
        mark_d = d.mark5[SUBS * (h + 1) - 1]
        live = mark_d > 0
        Bn = jnp.where(live, mark_d, 1.0)
        v_ref = c_hi + (csum(jnp.where(u_ref != 0, u_ref * Bn, 0.0)) + c_lo)
        w_col = jnp.where(live, jnp.zeros(C, F32).at[ci].add(jnp.where(ok, w, 0.0)), 0.0)
        q = M.parent_units(w_col, v_ref, Bn, u_ref)
        bad = bad | jnp.any((u_ref != 0) & ~live)
        c_hi, c_lo = _two_sum(c_hi, c_lo, -csum(q * Bn))
        u_ref = u_ref + q
        u_tgt = u_ref
        # write-offs at a listing end during the directive's day (every bar of hours t .. t + 23)
        j0 = SUBS * (h + 1)
        ex = jax.lax.dynamic_slice(d.exit5, (j0, 0), (W, C))
        mp = jax.lax.dynamic_slice(d.mark5, (j0 - 1, 0), (W, C))
        first = jnp.argmax(ex, 0)
        wo = ex.any(0) & (u_ref != 0)
        c_hi, c_lo = _two_sum(c_hi, c_lo, csum(jnp.where(wo, u_ref * mp[first, jnp.arange(C)], 0.0)))
        u_ref = jnp.where(wo, 0.0, u_ref)
        return (u_ref, c_hi, c_lo, bad), (q, Bn, v_ref, Dk.astype(jnp.int32), (q != 0) & ~in_slot, u_tgt)

    v0 = jnp.asarray(cfg.initial_value, F32)
    (u_ref, _, _, bad), (q, B, v_ref, D_, comp, u_tgt) = jax.lax.scan(
        one, (jnp.zeros(C, F32), v0, jnp.float32(0.0), jnp.bool_(False)), jnp.arange(Kd))
    return RefTape(q, B, v_ref, D_, comp, u_tgt, u_ref, bad)


# ------------------------------------------------------------------------------------------------
# One episode
# ------------------------------------------------------------------------------------------------
def run_episode(pol: T.Policy, ep: MarketEp, key, backend, cfg: RealConfig,
                mkt: jax.Array | None = None, tape: str = "mandate", hx: RX | None = None,
                ref: RefTape | None = None):
    """One episode of the mandate task on the replay for one executor (`backend`: an
    `xl.real.RealBackend` with 5-minute execution; `cfg`: `task_cfg()`, or `cost_scale` of it).
    `mkt` [H, N, m]: the market inputs the policy sees (zeros if None). Returns (EpOut, policy aux
    per hour, policy aux per slice), as `mtask.run_episode`: `parents` per directive and replay
    column, `steps` in the slot view (what the arms' rewards need; excluded parents are masked out
    of them after the episode, so no decision sees the exclusion). `ref`: the episode's tape
    (`reference_tape`; computed here if None).

    Numerics: fills are accumulated per parent and per hour with compensated sums and every
    remainder is the parent (or hour quantity) minus them, so small fills on a large parent are
    never lost and the settlement completes the parent exactly; sums over columns run in column
    order (`csum`), so a pair that becomes a member only later in the source (zeros until then)
    changes no earlier number."""
    if tape not in TAPES:
        raise ValueError(f"tape must be one of {TAPES}")
    if cfg.max_gross != MAX_GROSS or cfg.delist_haircut != 0.0 or cfg.exec_delay_5m != 0:
        raise ValueError("cfg must come from mtask_real.task_cfg (and cost_scale)")
    rc, L, N = backend.rc, backend.L, backend.n
    if L != SUBS:
        raise ValueError("the mandate task needs 5-minute execution (RunCfg.execution=True)")
    H = rc.horizon
    if H % M.DIRECTIVE_EVERY_H:
        raise ValueError(f"the episode ({H} h) must be a whole number of {M.DIRECTIVE_EVERY_H}-hour "
                         "directives")
    d = backend.src.data
    C = int(d.mark5.shape[1])
    Kd = T.n_directives(H)
    h0 = ep.key[0].astype(jnp.int32)
    if mkt is None:
        mkt = jnp.zeros((H, N, 1), F32)
    hx = hours_of(ep, mkt) if hx is None else hx
    ref = reference_tape(ep, backend, cfg, tape) if ref is None else ref
    hs_c = d.half_spread  # [C]
    G = cfg.max_gross
    k_i = cfg.cost_scale * (cfg.fee_bps * 1e-4 + hs_c + (1.0 + cfg.impact_exp) * cfg.impact_cap)
    zC = jnp.zeros(C, F32)
    fC = jnp.zeros(C, bool)
    zK = jnp.zeros((Kd, C), F32)
    bK = jnp.zeros((Kd, C), bool)
    par0 = Parents(*([zK] * 13), slices=jnp.zeros(Kd, F32), v_ref=jnp.zeros(Kd, F32),
                   issue=jnp.zeros(Kd, F32), deadline=jnp.zeros(Kd, F32), excluded=bK,
                   compulsory=bK, orphan=bK, sigma=zK, traded=zK)
    v0 = jnp.asarray(cfg.initial_value, F32)
    acct0 = (zC, zC, v0, jnp.float32(0.0))  # units (hi, lo), cash (hi, lo)
    # directive: k, q, B, issue (t), deadline end (t), v_ref, D, adv0, sig0, comp, open, traded,
    # exited, orphan, Q (notional so far, hi, lo), the reference's units after the directive
    drv0 = (jnp.int32(-1), zC, jnp.ones(C, F32), jnp.int32(-1), jnp.int32(-1), jnp.float32(0.0),
            jnp.int32(0), zC, zC, fC, fC, fC, fC, fC, zC, zC, zC)
    # per parent (compensated): fee, spread, timing, filled (hi, lo each); impact charged
    # (telescoped: I of the notional so far); dev
    acc0 = (zC,) * 10
    pc0 = pol.init(N)
    hs_obs = hs_c * cfg.cost_scale  # the effective half spread (doubled with the costs, as in envs_xl)
    rate = cfg.fee_bps * 1e-4 * cfg.cost_scale

    def value(acct, j):
        u, ulo, c, clo = acct
        return c + (csum(jnp.where(u != 0, u * d.mark5[j], 0.0)) + clo)

    def remaining(q, f_hi, f_lo):
        return _same_side((q - f_hi) - f_lo, q)

    def cost_of(acc):
        fe, fel, sp, spl, _, _, _, _, imp, _ = acc
        return (fe + fel) + (sp + spl) + imp

    def write_rec(par, k, sel, vals):
        kk = jnp.clip(k, 0, Kd - 1)
        return par._replace(**{f: getattr(par, f).at[kk].set(jnp.where(sel, vals[f], getattr(par, f)[kk]))
                               for f in vals})

    def record(acc, q, B, r, c_set, adv0, sig0, comp, orph, excl, Q):
        fe, fel, _, _, ti, til, fl, fll, _, dev = acc
        cost, tim = cost_of(acc), ti + til
        return dict(q=q, B=B, notional=jnp.abs(q) * B, S=cost + tim, cost=cost, timing=tim,
                    fee=fe + fel, filled=fl + fll, settled=r, unfilled=jnp.abs(r) * B, c_settle=c_set,
                    adv=adv0, dev=dev, excluded=excl, compulsory=comp, orphan=orph, sigma=sig0, traded=Q)

    def hour(carry, x: RX):
        acct, drv, acc, par, pc, flags, key, prev = carry
        gross_bound, bad, gmax, ndec = flags
        t = x.t
        h = h0 + t
        jd = SUBS * (h + 1) - 1  # the decision mark's bar
        mark_d = d.mark5[jd]
        v_dec = value(acct, jd)
        slots = x.slot
        ok = slots >= 0
        ci = jnp.where(ok, slots, 0)
        in_slot = jnp.zeros(C, jnp.int32).at[ci].add(ok.astype(jnp.int32)) > 0
        g = lambda a, fill=0.0: jnp.where(ok, a[ci], fill)  # noqa: E731  column -> slot
        to_col = lambda a: jnp.zeros(C, F32).at[ci].add(jnp.where(ok, a, 0.0))  # noqa: E731
        # ---- slots that changed asset (month starts): per-asset states follow the asset
        if pol.remap is not None:
            match = (slots[:, None] == prev[None, :]) & ok[:, None]
            src, new = jnp.argmax(match, 1), ~match.any(1)
            pc = jax.tree_util.tree_map(lambda a, b: jnp.where(jnp.any(slots != prev), a, b),
                                        pol.remap(pc, src, new), pc)
        # ---- directive issue (t = 0, 24, ...): the tape (the reference portfolio's pass)
        issue_now = (t % M.DIRECTIVE_EVERY_H) == 0
        k_new = t // M.DIRECTIVE_EVERY_H
        kc = jnp.clip(k_new, 0, Kd - 1)
        q_new, Dk = ref.q[kc], ref.D[kc]
        new_d = (k_new.astype(jnp.int32), q_new, ref.B[kc], t.astype(jnp.int32),
                 (t + Dk - 1).astype(jnp.int32), ref.v_ref[kc], Dk.astype(jnp.int32), d.adv[h],
                 d.sigma[h], ref.comp[kc], q_new != 0, fC, fC, fC, zC, zC, ref.u_tgt[kc])
        drv = jax.tree_util.tree_map(lambda a, b: jnp.where(issue_now, a, b), new_d, drv)
        acc = jax.tree_util.tree_map(lambda a: jnp.where(issue_now, jnp.zeros_like(a), a), acc)
        (k, q, B, iss, dl_end, v_ref, Dd, adv0, sig0, comp, opn, traded, exited, orph, Q_hi, Q_lo,
         u_tgt) = drv
        in_win = (t >= iss) & (t <= dl_end)
        is_dl = in_win & (t == dl_end)
        hours_left = jnp.where(in_win, dl_end - t + 1, 0)
        sg = _sgn(q)
        act_c = in_win & opn & (q != 0)
        orph = orph | (act_c & ~comp & ~in_slot)  # an open parent whose column has no slot
        act_s = g(act_c, False) & ok
        rem = jnp.where(opn, remaining(q, acc[6], acc[7]), 0.0)
        # ---- the hour's quantity, from the policy (slot view)
        u, _, cash, _ = acct
        v_s = jnp.where(v_dec > 0, v_dec, 1.0)
        px_s = jnp.where(ok & (mark_d[ci] > 0), mark_d[ci], 1.0)
        pos_s = g(u)
        mh = T.MHour(h=t, fresh=issue_now, hours_left=hours_left, is_dl=is_dl, active=act_s,
                     q=g(q), B=g(B, 1.0), rem=g(rem), v_ref=v_ref, pos=pos_s, px=px_s, mid=px_s,
                     value=v_dec, weights=pos_s * px_s / v_s, cash_w=cash / v_s,
                     half_spread=g(hs_obs), close=x.close, volume=x.volume, sigma=x.sigma,
                     ret=x.ret, mkt=x.mkt)
        key, k_h, k_s = jax.random.split(key, 3)
        share, pc, aux_h = pol.hour(pc, mh, k_h)
        bad = bad | ~jnp.all(jnp.isfinite(share))
        share = jnp.where(is_dl, 1.0, jnp.clip(jnp.nan_to_num(share), 0.0, 1.0))
        qty_s = jnp.where(act_s, share * g(rem), 0.0)
        # columns: the slots' hour quantities; a compulsory sale works its whole remainder
        qh = jnp.where(comp, rem, to_col(qty_s))
        qh = jnp.where(act_c, _same_side(qh, q), 0.0)
        adv_h = d.adv[h]

        def bar(c, jj):
            (acct, fh, opn, traded, exited, Q, acc, par, pc, key, bad, gb, gm) = c
            u, ulo, cash, clo = acct
            fe, fel, sp, spl, ti, til, fl_hi, fl_lo, imp_c, dev = acc
            jb = SUBS * (h + 1) + jj
            m1_, m0_ = d.mark5[jb - 1], d.mark5[jb - 2]
            vv = value(acct, jb - 1)
            pxx = jnp.where(ok & (m1_[ci] > 0), m1_[ci], 1.0)
            good = ok & (m1_[ci] > 0) & (m0_[ci] > 0)
            act_now = act_c & opn
            act_ss = g(act_now, False) & ok
            rem0 = jnp.where(opn, remaining(q, fl_hi, fl_lo), 0.0)
            rh0 = jnp.where(act_now, _same_side((qh - fh[0]) - fh[1], q), 0.0)
            rem_s, rh_s = g(rem0), g(rh0)
            ms = T.MSlice(j=jj, hour=mh, rem=rem_s, qty_h=qty_s, rem_h=rh_s, pos=g(u), px=pxx,
                          mid=pxx, value=vv,
                          sub_ret=jnp.where(good, jnp.log(jnp.where(good, m1_[ci] / jnp.where(good, m0_[ci], 1.0), 1.0)), 0.0),
                          volume=jnp.where(ok & (adv_h[ci] > 0),
                                           d.qv5[jb - 1][ci] / jnp.where(adv_h[ci] > 0, adv_h[ci] / 288.0, 1.0), 0.0),
                          half_spread=g(hs_obs))
            key, kk = jax.random.split(key)
            aggr, passive, pc, aux = pol.slice(pc, ms, kk)
            bad = bad | ~jnp.all(jnp.isfinite(aggr)) | ~jnp.all(jnp.isfinite(passive))
            aggr = jnp.clip(jnp.nan_to_num(aggr), 0.0, 1.0)  # passive orders: none on the replay
            if pol.override:
                aggr = jnp.where(is_dl, jnp.maximum(aggr, 1.0 / (L - jj).astype(F32)), aggr)
            aggr = jnp.where(act_ss, aggr, 0.0)
            frac = to_col(aggr)
            frac = jnp.where(comp, jnp.maximum(frac, 1.0 / (SUBS - jj).astype(F32)), frac)
            # ---- market data of the bar
            ex = d.exit5[jb]
            vw, qv = d.vwap5[jb], d.qv5[jb]
            trade = jnp.isfinite(vw) & (vw > 0) & (qv > 0)
            traded = traded | (in_win & trade)
            exited = exited | (in_win & ex)
            p = jnp.where(jnp.isfinite(vw), vw, 0.0)
            price = jnp.where(p > 0, p, m1_)
            # ---- fills: envs_real's per-bar rule, then its gross-cap scaling of buys; never more
            #      than the parent's remainder
            want = jax.vmap(_desired_one, in_axes=(None, None, 0, 0, 0, 0, 0))(
                cfg, jnp.bool_(True), frac, u, rh0, vw, qv)
            want = jnp.where(act_now & ~ex, _sgn(want) * jnp.minimum(jnp.abs(want), jnp.abs(rem0)), 0.0)
            sells, buys = jnp.minimum(want, 0.0), jnp.maximum(want, 0.0)
            fs, ss, is_, _ = fill_costs(cfg, sells, p, Q[0] + Q[1], adv0, sig0, hs_c)
            wo = ex & (u != 0)  # write-off at a listing end (envs_real), at the last mark
            cash_s = cash + csum(-sells * p - fs - ss - is_) + csum(jnp.where(wo, u * m1_, 0.0))
            q_s = jnp.where(wo, 0.0, u + sells)
            g_s = csum(jnp.where(q_s != 0, q_s * price, 0.0))
            v_bar = cash_s + g_s
            need = csum(buys * p * (1.0 + G * k_i))
            room = jnp.maximum(G * v_bar - g_s, 0.0)
            scale = jnp.where(need > room, room / jnp.maximum(need, 1e-12), 1.0)
            gb = gb | (scale < 1.0)
            fill = sells + buys * scale
            # costs on the fill's notional; impact telescoped on the compensated notional
            nt = jnp.abs(fill) * p
            Q = _two_sum(Q[0], Q[1], nt)
            imp_n = impact(cfg, Q[0] + Q[1], adv0, sig0)
            filled_now = nt > 0
            f_fee, f_spr = rate * nt, hs_c * cfg.cost_scale * nt
            f_imp = jnp.where(filled_now, imp_n - imp_c, 0.0)
            cf = f_fee + f_spr + f_imp
            tim = fill * (p - B)
            cash, clo = _two_sum(cash, clo, -csum(fill * p + cf))
            u, ulo = _two_sum(u, ulo, fill)
            fl_hi, fl_lo = _two_sum(fl_hi, fl_lo, fill)
            fh = _two_sum(fh[0], fh[1], fill)
            fe, fel = _two_sum(fe, fel, f_fee)
            sp, spl = _two_sum(sp, spl, f_spr)
            imp_c = jnp.where(filled_now, imp_n, imp_c)
            rem_a = remaining(q, fl_hi, fl_lo)
            # ---- a listing episode ends: the open parent is settled at the last mark (excluded),
            #      with the settlement's cost identity; then the column is written off
            xs = act_now & ex
            r_x = jnp.where(xs, rem_a, 0.0)
            nx = jnp.abs(r_x) * m1_
            Qx = _two_sum(Q[0], Q[1], nx)
            ix = jnp.where(xs, impact(cfg, Qx[0] + Qx[1], adv0, sig0) - imp_c, 0.0)
            x_fee, x_spr = rate * nx, hs_c * cfg.cost_scale * nx
            cx = jnp.where(xs, x_fee + x_spr + ix, 0.0)
            cash, clo = _two_sum(cash, clo, -csum(r_x * m1_ + cx))
            u, ulo = _two_sum(u, ulo, r_x)
            tx = jnp.where(xs, r_x * (m1_ - B), 0.0)
            fe, fel = _two_sum(fe, fel, jnp.where(xs, x_fee, 0.0))
            sp, spl = _two_sum(sp, spl, jnp.where(xs, x_spr, 0.0))
            imp_c = imp_c + ix
            ti, til = _two_sum(ti, til, tim + tx)
            e_ = ((t - iss) * L + jj + 1).astype(F32)
            dev = dev + jnp.where(act_now, jnp.abs(rem_a - q * (1.0 - e_ / (Dd * L).astype(F32))) * B, 0.0)
            acc = (fe, fel, sp, spl, ti, til, fl_hi, fl_lo, imp_c, dev)
            par = write_rec(par, k, xs, record(acc, q, B, r_x, cx, adv0, sig0, comp, orph, xs,
                                               jnp.where(xs, Qx[0] + Qx[1], Q[0] + Q[1])))
            rem_a = jnp.where(xs, 0.0, rem_a)
            opn = opn & ~xs
            # ---- write-offs of every holding of an ended listing (as the reference's)
            wo = ex & (u != 0)
            cash, clo = _two_sum(cash, clo, csum(jnp.where(wo, u * m1_, 0.0)))
            u = jnp.where(wo, 0.0, u)
            ulo = jnp.where(wo, 0.0, ulo)
            acct = (u, ulo, cash, clo)
            vj = value(acct, jb)
            gj = csum(jnp.abs(u) * d.mark5[jb]) / jnp.where(vj > 0, vj, 1.0)
            gm = jnp.maximum(gm, gj)
            gb = gb | (gj >= G * (1.0 - GROSS_TOL))  # the cap reached at this bar's marks
            bad = bad | (vj <= 0)
            rf = jnp.where(act_ss, jnp.abs(g(rem_a)) / jnp.maximum(jnp.abs(g(q)), TINY), 0.0)
            out = (g(cf + cx), g(tim + tx), rf, act_ss, act_ss & (jnp.abs(rh_s) > 0),
                   act_ss & (jnp.abs(rem_s) > 0), g(xs, False) & ok)
            return (acct, fh, opn, traded, exited, Q, acc, par, pc, key, bad, gb, gm), (out, aux)

        c0 = (acct, (zC, zC), opn, traded, exited, (Q_hi, Q_lo), acc, par, pc, k_s, bad, gross_bound,
              gmax)
        (acct, _, opn, traded, exited, Q, acc, par, pc, _, bad, gross_bound, gmax), \
            (outs, aux_s) = jax.lax.scan(bar, c0, jnp.arange(L), unroll=rc.unroll)
        cost_s, tim_s, rf_s, act_s2, worked_s, rpos_s, done_x = outs
        fe, fel, sp, spl, ti, til, fl_hi, fl_lo, imp_c, dev = acc
        # ---- settlement at the end of the deadline hour's last bar: every account ends on the
        #      reference's units exactly (the remainder is the target minus the holdings)
        jl = SUBS * (h + 2) - 1
        p_dl = d.mark5[jl]
        p_last = jnp.where(p_dl > 0, p_dl, B)
        due = act_c & opn & is_dl
        excl = due & (~traded | exited)  # by market data: no trade in the window (exits settled)
        u, ulo, cash, clo = acct
        r = jnp.where(due, (u_tgt - u) - ulo, 0.0)
        bad = bad | jnp.any(due & (jnp.abs(r - remaining(q, fl_hi, fl_lo)) > 1e-5 * jnp.abs(q)
                                   + 1e-6 * jnp.abs(u_tgt)))  # the fills and the tape disagree
        p_set = jnp.where(sg > 0, jnp.maximum(B, p_last), jnp.minimum(B, p_last))
        p_use = jnp.where(excl, p_last, p_set)  # an excluded parent: the last valid mark
        ns = jnp.abs(r) * p_last
        Qs = _two_sum(Q[0], Q[1], ns)
        i_s = jnp.where(due, impact(cfg, Qs[0] + Qs[1], adv0, sig0) - imp_c, 0.0)
        s_fee = jnp.where(due, rate * ns, 0.0)
        s_spr = jnp.where(due, hs_c * cfg.cost_scale * ns, 0.0)
        c_set = s_fee + s_spr + i_s
        tim_set = jnp.where(due, r * (p_use - B), 0.0)
        cash, clo = _two_sum(cash, clo, -csum(jnp.where(due, r * p_use + c_set, 0.0)))
        u, ulo = jnp.where(due, u_tgt, u), jnp.where(due, 0.0, ulo)
        acct = (u, ulo, cash, clo)
        v_set = value(acct, jl)
        g_set = csum(jnp.abs(u) * p_dl) / jnp.where(v_set > 0, v_set, TINY)
        gmax = jnp.maximum(gmax, jnp.where(is_dl, g_set, 0.0))
        gross_bound = gross_bound | (is_dl & (g_set >= G * (1.0 - GROSS_TOL)))
        bad = bad | (is_dl & (v_set <= 0))
        last = (jnp.arange(L) == L - 1)[:, None]
        cost_s = cost_s + jnp.where(last, g(c_set), 0.0)
        tim_s = tim_s + jnp.where(last, g(tim_set), 0.0)
        done_s = done_x | (act_s2 & is_dl & last)
        fe, fel = _two_sum(fe, fel, s_fee)
        sp, spl = _two_sum(sp, spl, s_spr)
        ti, til = _two_sum(ti, til, tim_set)
        acc = (fe, fel, sp, spl, ti, til, fl_hi, fl_lo, imp_c + i_s, dev)
        par = write_rec(par, k, due, record(acc, q, B, r, c_set, adv0, sig0, comp, orph, excl,
                                            jnp.where(due, Qs[0] + Qs[1], Q[0] + Q[1])))
        kk = jnp.clip(k, 0, Kd - 1)
        par = par._replace(
            slices=par.slices.at[kk].set(jnp.where(is_dl, (Dd * L).astype(F32), par.slices[kk])),
            v_ref=par.v_ref.at[kk].set(jnp.where(is_dl, v_ref, par.v_ref[kk])),
            issue=par.issue.at[kk].set(jnp.where(is_dl, iss.astype(F32), par.issue[kk])),
            deadline=par.deadline.at[kk].set(jnp.where(is_dl, Dd.astype(F32), par.deadline[kk])))
        opn = opn & ~due
        Q = (jnp.where(due, Qs[0], Q[0]), jnp.where(due, Qs[1], Q[1]))  # the settled notional too
        drv = (k, q, B, iss, dl_end, v_ref, Dd, adv0, sig0, comp, opn, traded, exited, orph, Q[0],
               Q[1], u_tgt)
        bad = bad | ~jnp.isfinite(v_set) | ~jnp.all(jnp.isfinite(cost_of(acc) + ti + til))
        ndec = ndec + sum(((t % c) == 0).astype(F32) for c in pol.cadences) \
            + (L * N if pol.slice_level else 0.0)
        step = (cost_s, tim_s, rf_s, act_s2, worked_s, rpos_s, done_s, is_dl, in_win, v_ref)
        return (acct, drv, acc, par, pc, (gross_bound, bad, gmax, ndec), key, slots), (step, aux_h, aux_s)

    flags0 = (jnp.bool_(False), jnp.bool_(False), jnp.float32(0.0), jnp.float32(0.0))
    carry0 = (acct0, drv0, acc0, par0, pc0, flags0, key, hx.slot[0])
    (acct, drv, _, par, _, flags, _, _), (steps, aux_h, aux_s) = jax.lax.scan(hour, carry0, hx)
    gross_bound, bad, gmax, ndec = flags
    bad = bad | ref.bad
    bad = bad | jnp.any(par.slices == 0) | jnp.any(drv[10])  # a directive or parent never settled
    v_end = value(acct, SUBS * (h0 + H + 1) - 1)
    u, ulo, cash, clo = acct
    out = T.EpOut(parents=par, steps=mask_excluded(T.Steps(*steps), par, hx.slot),
                  gross_bound=gross_bound, bad=bad, decisions=ndec, value_end=v_end,
                  cash_end=cash + clo, pos_end=u + ulo, u_ref_end=ref.u_ref_end, max_gross=gmax)
    return out, aux_h, aux_s


def mask_excluded(st: T.Steps, par: Parents, slot) -> T.Steps:
    """The learning signals without the parents excluded by market data (decided only after their
    window; nothing a decision saw changes): their slices are inactive, their costs and timing 0."""
    H = st.cost.shape[0]
    k = jnp.arange(H) // M.DIRECTIVE_EVERY_H
    ok = slot >= 0
    ex = par.excluded[k[:, None], jnp.where(ok, slot, 0)] & ok  # [H, N]
    m = ex[:, None, :] & st.active
    z = lambda a: jnp.where(m, jnp.zeros_like(a), a)  # noqa: E731
    active = st.active & ~m
    # the upper levels learn only from hours with a parent left to score (review cycle 2, N12)
    return st._replace(cost=z(st.cost), timing=z(st.timing), rem_frac=z(st.rem_frac),
                       active=active, worked=st.worked & ~m, rem_pos=st.rem_pos & ~m,
                       active_h=st.active_h & active.any((1, 2)))


# ------------------------------------------------------------------------------------------------
# Training on the replay: the only update the campaign uses checks every batch first
# ------------------------------------------------------------------------------------------------
def check_batch(ep, src, block: str, fold: int | None, horizon: int) -> None:
    """Host-side, before a compiled update (as `real_train.make_update`): the batch's starts are
    admissible for the training block and its slots are the source's at those hours."""
    from . import real_sampler as S  # noqa: PLC0415
    if block not in S.TRAIN_BLOCKS:
        raise PermissionError(f"no training on block {block!r}: one of {S.TRAIN_BLOCKS}")
    st = np.asarray(ep.key[:, 0]).astype(np.int64)
    S.validate_train_starts(st, src, horizon, block, fold)
    slots = np.asarray(src.slots)
    if not np.array_equal(np.asarray(ep.slot), slots[st[:, None] + np.arange(horizon)[None]]):
        raise PermissionError("the batch's slots are not the source's at its starts")


def make_update(arm, backend, cfg: RealConfig, block: str, fold: int | None,
                tape: str = "mandate"):
    """update(params, opt, ep [E], policy_key, u, lr): one PPO iteration of an arm of
    `xl.marms` on a batch of replay episodes of a development fold's `train` block (the only
    block it accepts), through `run_episode`. Each
    batch is validated on the host first (`check_batch`), so a test-block batch is refused before
    the compiled update. `update.inner` is the compiled program (batches built by
    `xl.real.make_market(block=...)`, which validates them too)."""
    from . import marms as MA  # noqa: PLC0415
    if block != "train" or type(fold) is not int or not 0 <= fold < 9:
        raise PermissionError(f"the replay's mandate update trains on a development fold's train "
                              f"block only, not {block!r} of fold {fold!r}")
    inner = jax.jit(MA._make_update(arm, backend, cfg, tape, run_episode))
    H = backend.rc.horizon

    def update(params, opt_states, ep, policy_key, u, lr):
        check_batch(ep, backend.src, block, fold, H)
        return inner(params, opt_states, ep, policy_key, u, lr)

    update.inner = inner
    return update


# ------------------------------------------------------------------------------------------------
# Measures: mtask's, with the replay's exclusion
# ------------------------------------------------------------------------------------------------
def parents_np(out) -> dict:
    """`mtask.parents_np` (per parent, float64, flattened over episode, directive and column) with
    the replay's scoring mask: q != 0 and not excluded by market data. `asset` is the replay
    column (ties of the ADV terciles by it)."""
    p = out.parents if hasattr(out, "parents") else out
    gt = (lambda f: p[f]) if isinstance(p, dict) else (lambda f: getattr(p, f))  # noqa: E731
    d = T.parents_np(p)
    for f in ("excluded", "compulsory", "orphan"):
        d[f] = np.asarray(gt(f), bool).reshape(-1)
    for f in ("sigma", "traded"):
        d[f] = np.asarray(gt(f), np.float64).reshape(-1)
    d["scored"] = (d["q"] != 0) & ~d["excluded"]
    return d


def disposition(d: dict) -> dict:
    """Counts of the tape's parents (q != 0): excluded (and why), compulsory, orphan."""
    allp = d["q"] != 0
    return dict(parents=int(allp.sum()), scored=int(d["scored"].sum()),
                excluded=int((allp & d["excluded"]).sum()),
                excluded_share=float((allp & d["excluded"]).sum() / max(allp.sum(), 1)),
                excluded_notional_share=float(d["notional"][allp & d["excluded"]].sum()
                                              / max(d["notional"][allp].sum(), TINY)),
                compulsory=int((allp & d["compulsory"]).sum()),
                orphan=int((allp & d["orphan"]).sum()))


def summary(d: dict) -> dict:
    return dict(T.summary(d), **disposition(d))


__all__ = ["EPISODE_HOURS", "MAX_GROSS", "TAPES", "CONTROLS", "task_cfg", "cost_scale", "task_rc",
           "directive_key", "test_starts", "tile_test_block", "block_starts", "Parents", "PER_COL", "RX", "hours_of",
           "RefTape", "reference_tape", "csum", "mask_excluded", "check_batch", "make_update",
           "impact", "fill_costs", "settle", "run_episode", "parents_np", "disposition", "summary"]
