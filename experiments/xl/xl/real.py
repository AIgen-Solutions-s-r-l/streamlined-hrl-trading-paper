"""The real-data replay (experiments/envs_real) as N = 20 slots for the multi-asset agents.

XL-3c evaluates simulator-trained policies (preset m: 20 assets) on the Binance replay. A policy
has 20 asset slots; the replay has 165 columns (every pair ever in a monthly point-in-time top 20,
item B), at most 20 of them eligible at a time. Slot k at hour h holds the column whose
point-in-time rank (`pit_rank`, causal: the last month start, valid only in the listing episode
that held it) is k + 1; a slot without a ranked column is empty and not tradable. Slots change at
month starts: a directive on a slot whose asset changed is cancelled (`MarketEp.slot`), and the
replay itself forces the sale of a held asset that left the top 20 (envs_real's compulsory exit).

Market data per slot: M1's 50 features of the column, computed on its hourly bars as
`envs_real.m1_episodes` replays them (gaps hold the last close, observable volume 0, a write-off
haircut after a listing episode ends). A slot is tradable only if the column is eligible (envs_real:
listed, ADV, sigma and price known, in the monthly top 20) and its listing life covers the
`WARMUP` bars before the decision, so no feature or ELTRA window reaches into a previous token.

Execution: envs_real's `decide` / `execute` (12 five-minute bars, VWAP fills, participation 1 % of
each bar's quote volume, square-root metaorder impact, item B's fees and spreads) and
`finish_hour`. Hourly cadence: the parent is sent at the fastest pace the participation cap allows
(fraction 1 of the remaining parent at every bar), the analogue of the simulator's single hourly
slice. With a 5-minute executor, its market share is the bar's fraction (passive orders do not
exist in the replay and are ignored).

Evaluation uses only development walk-forward out-of-sample blocks (the folds' `test` blocks;
`make_market(..., block="test")`, the default). Training episodes come from the folds' `train` and
`validation` blocks or the confirmation fit's range (`xl.real_sampler`, `block=` those names).
The panel is read only before 2026-07-01 (envs_real.data.open_panel: the development cut at the
disk read); the final test period is refused by envs_real (`episode_starts`, `check_start`) and
is not in the panel.
"""
from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import json

import jax
import jax.numpy as jnp
import numpy as np

from . import paths  # noqa: F401
from envs_real import data as D  # noqa: E402
from envs_real.env import (Config as RealConfig, SUBS, _COSTS, _reset, _value, check_start,  # noqa: E402
                           decide, execute, finish_hour)
from envs_real.m1_episodes import _replay_arrays  # noqa: E402
from m1.config import EltraConfig  # noqa: E402
from m1.eltra import EltraState, skb_outputs  # noqa: E402
from m1.features import compute_features, realized_vol  # noqa: E402
from m1.market import Normalizer, _rule_inputs  # noqa: E402

from .backend import HourOut, SliceObs, feasible_target  # noqa: E402
from .config import N_FEATURES, T_MAX, WARMUP, RunCfg  # noqa: E402
from .market import MarketEp, Need  # noqa: E402

F32 = jnp.float32


class RealSource(NamedTuple):
    data: D.ReplayData  # envs_real device arrays (165 columns)
    slots: jax.Array  # [T, N] column of rank k + 1 at hour h, -1 if none
    tradable: jax.Array  # [T, N] eligible and life covers the warm-up
    raw: jax.Array  # [T, C, 50] M1 features per column
    close: jax.Array  # [T, C] replay close (gap-held)
    volume: jax.Array  # [T, C] observable quote volume (0 in gaps)
    sigma: jax.Array  # [T, C]
    ret: jax.Array  # [T, C]
    rules: jax.Array  # [T, C, 6]
    has_raw: jax.Array  # [T, C] raw and sigma computed (the column is in a slot within T_MAX h)


def _backfill(x: np.ndarray) -> np.ndarray:
    """Fill the bars before a column's first value with that value (never inside an admissible
    window: tradable slots need WARMUP bars of the same listing life)."""
    out = x.copy()
    for a in range(x.shape[1]):
        f = np.nonzero(np.isfinite(x[:, a]))[0]
        if f.size:
            out[: f[0], a] = x[f[0], a]
        else:
            out[:, a] = 1.0
    return out


# Features per row on a window of its own (docs/decisions/XL.md, 2026-12-21). M1's features have a
# finite look-back (FEATURE_LOOKBACK = 50 bars), but XLA's trailing-window sums
# (m1.features._roll, windows >= 47 bars) round differently depending on the array's length and
# on bars after the position (measured: up to 3e-5 in absolute terms, 1.5 % in relative terms for
# some 48-hour statistics of one pair), so features computed over the whole panel at once are not
# exactly causal in floating point. Here the row of hour h is compute_features on the
# FEATURE_WINDOW bars h - FEATURE_WINDOW + 1 .. h only (the first bars of the panel repeat bar 0),
# so it cannot depend on a later bar or on where the panel ends. Rows are computed for the
# (hour, column) pairs an agent can read: the column is ranked (in a slot) at that hour or within
# the next T_MAX - 1 hours (ELTRA windows reach T_MAX hours back); other rows are 0 and flagged
# by RealSource.has_raw.
FEATURE_WINDOW = 64


def window_rows(fn, series, pairs, W: int = FEATURE_WINDOW, batch: int = 8192):
    """fn([W] arrays...) -> [W, ...]; returns fn's last row for the window of W bars ending at
    hour h of column c, for every (h, c) in pairs [P, 2]. series: [C, T] arrays."""
    padded = [jnp.concatenate([jnp.repeat(a[:, :1], W - 1, 1), a], 1) for a in series]

    def run(pr, *arrs):
        def one(hc):
            win = [jax.lax.dynamic_slice(a, (hc[1], hc[0]), (1, W))[0] for a in arrs]
            return fn(*win)[-1]
        return jax.lax.map(one, pr, batch_size=min(batch, pr.shape[0]))

    return jax.jit(run)(pairs, *padded)


def readable_rows(slots: np.ndarray, n_cols: int, reach: int) -> np.ndarray:
    """[T, C]: column c is in a slot at some hour of [h, h + reach - 1]."""
    T = slots.shape[0]
    ranked = np.zeros((T, n_cols), bool)
    hh, kk = np.nonzero(slots >= 0)
    ranked[hh, slots[hh, kk]] = True
    c = np.vstack([np.zeros((1, n_cols), np.int64), np.cumsum(ranked, 0)])
    hi = np.minimum(np.arange(T) + reach, T)
    return (c[hi] - c[np.arange(T)]) > 0


def protected_hour() -> int:
    """First hour of the segments that are never sampled after the development period
    (`unused`, then `final_test`): the panel is read only before it (envs_real.data.dev_end_hour,
    the cut at the disk read), so no array of the replay reaches them."""
    return D.dev_end_hour()


def dev_n_hours(ddir=None) -> int:
    """Hours of the panel that development code reads (rows before the cut)."""
    return D.open_panel(ddir).meta["n_hours"]


def build_source(n_slots: int = 20, ddir=None, log=print, end_hour: int | None = None
                 ) -> tuple[RealSource, dict]:
    """The replay in the slot view. Every array is read from disk only up to the development cut
    (or `end_hour`, earlier): nothing at or after 2026-07-01 is read (envs_real.data.open_panel)."""
    host, meta = D.load_host(ddir, assets="pit20_dev", eligibility="pit20", pit_k=n_slots,
                             end_hour=end_hour)
    T_cut = meta["n_hours"]
    P = D.open_panel(ddir, end_hour)
    ld = lambda name: np.asarray(D.read_rows(P, name, meta["columns"]), np.float64)  # noqa: E731
    close, high, low, qv = ld("h_close"), ld("h_high"), ld("h_low"), ld("h_quote_volume")
    ep = D.read_rows(P, "h_episode", meta["columns"]).astype(np.int64)
    c, h, lo, v, _, life, _, _ = _replay_arrays(close, high, low, qv, ep, 0.0)
    c, h, lo = _backfill(c), _backfill(h), _backfill(lo)
    v = np.nan_to_num(v, nan=0.0)
    T, C = c.shape
    rank = host["feat"][:, :, meta["features"].index("pit_rank")]
    slots = np.full((T, n_slots), -1, np.int32)
    for k in range(n_slots):
        hit = rank == k + 1
        if (hit.sum(1) > 1).any():
            raise ValueError(f"two columns share rank {k + 1}")
        has = hit.any(1)
        slots[has, k] = hit[has].argmax(1)
    life_ok = np.zeros((T, C), bool)
    life_ok[WARMUP:] = (life[WARMUP:] >= 0) & (life[WARMUP:] == life[:-WARMUP])
    ci = np.maximum(slots, 0)
    tr = (slots >= 0) & np.take_along_axis(host["eligible"], ci, 1) \
        & np.take_along_axis(life_ok, ci, 1)
    log(f"real source: {T} hours x {C} columns, {n_slots} slots; computing M1 features")
    f32 = lambda a: jnp.asarray(np.asarray(a, np.float32))  # noqa: E731
    cj, hj, lj, vj = f32(c.T), f32(h.T), f32(lo.T), f32(v.T)
    has = readable_rows(slots, C, T_MAX)
    pr = np.argwhere(has).astype(np.int32)  # (hour, column)
    raw = np.zeros((T, C, N_FEATURES), np.float32)
    sig = np.zeros((T, C), np.float32)
    raw[pr[:, 0], pr[:, 1]] = np.asarray(window_rows(compute_features, (cj, hj, lj, vj),
                                                     jnp.asarray(pr)))
    sig[pr[:, 0], pr[:, 1]] = np.asarray(window_rows(realized_vol, (cj,), jnp.asarray(pr)))
    lr = jnp.concatenate([jnp.zeros((C, 1)), jnp.log(cj[:, 1:] / cj[:, :-1])], 1)
    rules = jax.jit(jax.vmap(_rule_inputs))(cj)
    src = RealSource(data=D.to_device(host), slots=jnp.asarray(slots), tradable=jnp.asarray(tr),
                     raw=jnp.asarray(raw), close=cj.T, volume=vj.T, sigma=jnp.asarray(sig),
                     ret=lr.T, rules=jnp.swapaxes(rules, 0, 1), has_raw=jnp.asarray(has))
    info = dict(hours=T, cut_at_hour=T_cut, dev_source=meta["dev_source"], columns=C, slots=n_slots,
                symbols=meta["columns"],
                tradable_slot_hours=int(tr.sum()), ranked_slot_hours=int((slots >= 0).sum()))
    return src, info


def validate_starts(starts, src: RealSource, horizon: int, fold: int | None = None) -> None:
    """Host-side: every start has its history and whole episode inside the cut source and in no
    forbidden segment (envs_real.check_start), inside a walk-forward test block: fold `fold`'s
    if given (and then the source ends at that block's end), any fold's otherwise."""
    cfg = RealConfig(episode_hours=horizon, lookback=WARMUP + 1)
    if fold is None:
        folds = json.loads(D.SPLITS.read_text())["folds"]
        blocks = [D.segment_bounds("test", f["fold"]) for f in folds]
    else:
        from .real_sampler import check_source_bound  # noqa: PLC0415
        check_source_bound(src, "test", fold)
        blocks = [D.segment_bounds("test", fold)]
    st = np.asarray(starts)
    if st.dtype.kind not in "iu":
        raise ValueError("starts must be integers")
    for h0 in st.ravel().tolist():
        check_start(cfg, src.data, int(h0))
        if int(h0) + horizon + 1 > src.data.feat.shape[0]:
            raise PermissionError(f"start {h0}: episode beyond the cut source")
        a = D.T0_MS + (int(h0) + 1) * D.HOUR_MS
        b = D.T0_MS + (int(h0) + horizon + 1) * D.HOUR_MS
        if not any(lo <= a and b <= hi for lo, hi in blocks):
            raise PermissionError(f"start {h0}: episode not inside a walk-forward test block"
                                  + ("" if fold is None else f" of fold {fold}"))


def eval_starts(horizon: int, folds=range(9), segment: str = "test", max_per_fold: int | None = None,
                n_hours: int | None = None) -> list[tuple[int, int]]:
    """Non-overlapping episode starts (fold, h0) tiling each fold's `segment` block from its first
    admissible start (envs_real.episode_starts: the whole episode inside the block; forbidden
    segments raise)."""
    if n_hours is None:
        n_hours = dev_n_hours()
    out = []
    for f in folds:
        st = D.episode_starts(n_hours, horizon, WARMUP + 1, segment, f)
        if st.size == 0:
            continue
        ok = set(st.tolist())
        h = int(st[0])
        k = 0
        while h in ok and (max_per_fold is None or k < max_per_fold):
            out.append((f, h))
            h += horizon
            k += 1
    return out


def make_market(starts, src: RealSource, horizon: int, need: Need, eltra: EltraState | None = None,
                ecfg: EltraConfig | None = None, norm: Normalizer | None = None,
                block: str = "test", fold: int | None = None, skb_table=None) -> MarketEp:
    """MarketEp [E] for decision hours h0 .. h0 + H - 1 of each start (slots of each hour). The
    starts are validated on the host: evaluation (`block="test"`, the default) only inside a
    fold's test block (`validate_starts`); training (`block` "train" / "validation" with `fold`,
    or "confirm_fit") inside that block with no slot changing asset (`xl.real_sampler`).
    `skb_table` (`xl.real_inputs.SkbTable`, the cache of ELTRA outputs per hour and slot)
    replaces the in-place ELTRA pass. Inputs fitted on real data (`real_inputs.FoldNormalizer`,
    `SkbTable`) must come from the same fold's train block (or the confirmation fit's range for
    `block="confirm_fit"`), and the table must belong to this source and cover the episodes'
    hours (`real_inputs.check_inputs`). Inputs fitted in the simulator are plain types."""
    from . import real_inputs as RI  # noqa: PLC0415
    if block == "test":
        validate_starts(starts, src, horizon, fold)
    else:
        from .real_sampler import validate_train_starts  # noqa: PLC0415
        validate_train_starts(starts, src, horizon, block, fold)
    RI.check_inputs(src, starts, horizon, block, fold, norm if need.feats else None,
                    skb_table if need.skb else None)
    if need.skb and skb_table is None:
        # in-place pass: an ELTRA fitted on real data (six classes) comes as a FoldEltra and is
        # checked like the cached outputs; a simulator-trained state (five classes) passes
        if isinstance(eltra, RI.FoldEltra):
            RI.check_eltra(eltra, block, fold)
            eltra, ecfg = eltra.state, eltra.ecfg
        elif ecfg is None or ecfg.n_regimes == RI.REAL_REGIMES:
            raise PermissionError("an ELTRA with the real-data classes must be a FoldEltra "
                                  "(real_inputs.train_eltra_fold)")
        if not 1 <= ecfg.window <= T_MAX:
            raise ValueError(f"ELTRA window {ecfg.window} outside [1, {T_MAX}]")
    starts = jnp.asarray(starts, jnp.int32)
    E, H = starts.shape[0], horizon
    hrs = starts[:, None] + jnp.arange(H)[None]  # [E, H]
    sl = src.slots[hrs]  # [E, H, N]
    ok = sl >= 0
    ci = jnp.where(ok, sl, 0)
    g = lambda a: a[hrs[..., None], ci]  # noqa: E731
    N = sl.shape[-1]
    if need.skb and skb_table is not None:
        skb = jnp.where(ok[..., None], jnp.asarray(skb_table.values)[hrs], 0.0)
    elif need.skb:
        T = ecfg.window

        def one(hc):
            w = jax.lax.dynamic_slice(src.raw, (hc[0] - T + 1, hc[1], 0), (T, 1, src.raw.shape[-1]))
            return skb_outputs(eltra, w[:, 0], ecfg.n_regimes)
        pairs = jnp.stack([jnp.broadcast_to(hrs[..., None], sl.shape), ci], -1).reshape(-1, 2)
        skb = jax.lax.map(one, pairs, batch_size=min(4096, pairs.shape[0])).reshape(E, H, N, -1)
        skb = jnp.where(ok[..., None], skb, 0.0)
    else:
        skb = jnp.zeros((E, H, N, 1), F32)
    if need.feats:
        feats = jnp.where(ok[..., None], jnp.clip((g(src.raw) - norm.mu) / norm.sd, -10, 10), 0.0)
    else:
        feats = jnp.zeros((E, H, N, 1), F32)
    rules = jnp.where(ok[..., None], g(src.rules), 0.0) if need.rules else jnp.zeros((E, H, N, 1), F32)
    z = jnp.zeros((E, N), F32)
    return MarketEp(
        key=jnp.stack([starts.astype(jnp.uint32), jnp.zeros(E, jnp.uint32)], -1),
        switches=jnp.zeros((E, 4), F32), x_prev=z, reg_prev=jnp.zeros(E, jnp.int32), ret_prev=z,
        close=jnp.where(ok, g(src.close), 1.0), volume=jnp.where(ok, g(src.volume), 0.0),
        sigma=jnp.where(ok, g(src.sigma), 0.0), ret=jnp.where(ok, g(src.ret), 0.0), skb=skb,
        feats=feats, rules=rules, filt=jnp.zeros((E, H, 1), F32),
        regime=jnp.full((E, H), -1, jnp.int32),
        elig=(src.tradable[hrs] & ok).astype(F32), slot=sl)


class RealBackend:
    """envs_real behind backend.SimBackend's interface, in the slot view. `rc.warmup` is 0: the
    features are computed on the whole replay, not per episode."""

    def __init__(self, rc: RunCfg, src: RealSource, cfg: RealConfig | None = None):
        self.rc = replace(rc, warmup=0)
        self.src = src
        self.cfg = cfg or RealConfig(episode_hours=rc.horizon)
        self.n = src.slots.shape[1]
        self.n_ids = int(src.raw.shape[1])  # asset identities = replay columns
        self.L = SUBS if rc.execution else 1

    def hour_keys(self, ep: MarketEp):
        return ep.key[0].astype(jnp.int32) + jnp.arange(self.rc.horizon, dtype=jnp.int32)

    def params(self, ep, params_env):
        return params_env

    def start(self, ep: MarketEp, params_env):
        s, _ = _reset(self.cfg, self.src.data, ep.key[0].astype(jnp.int32))
        return s

    def _cols(self, s):
        c = self.src.slots[s.h]
        ok = c >= 0
        return jnp.where(ok, c, 0), ok

    def marks(self, s, params_env):
        d = self.src.data
        j = SUBS * (s.h + 1) - 1
        ci, ok = self._cols(s)
        m = d.mark5[j][ci]
        px = jnp.where(ok & (m > 0), m, 1.0)
        return px, px, _value(d, s.cash, s.q, j)

    def pos(self, s):
        ci, ok = self._cols(s)
        return jnp.where(ok, s.q[ci], 0.0)

    def cash_w(self, s, params_env):
        v = self.marks(s, params_env)[2]
        return s.cash / jnp.where(v > 0, v, 1.0)

    def feasible(self, s, target_units, params_env):
        px, _, v = self.marks(s, params_env)
        return feasible_target(self.pos(s), target_units, px, v, self.cfg.max_gross)

    def hour(self, s, target_units, key, params_env, executor=None, exc=None):
        cfg, d = self.cfg, self.src.data
        C = d.mark5.shape[1]
        ci, ok = self._cols(s)
        px, _, v = self.marks(s, params_env)
        target_units = feasible_target(self.pos(s), target_units, px, v, cfg.max_gross)
        w_slot = jnp.where(ok, target_units * px / jnp.where(v > 0, v, 1.0), 0.0)
        w_col = jnp.zeros(C, F32).at[ci].add(jnp.where(ok, w_slot, 0.0))
        s = decide(cfg, d, s, w_col)
        h = s.h
        # parent = target - holdings exactly for tradable slot assets: envs_real's proportional
        # projection of the weights (when holdings alone exceed the cap) would reverse pending
        # orders; compulsory exits and ineligible assets keep envs_real's rule
        tq = jnp.zeros(C, F32).at[ci].add(jnp.where(ok, target_units, 0.0))
        in_slot0 = jnp.zeros(C, jnp.int32).at[ci].add(ok.astype(jnp.int32)) > 0
        exact = in_slot0 & d.eligible[h] & ~s.must_exit & (d.mark5[SUBS * (h + 1) - 1] > 0)
        s = s._replace(parent=jnp.where(exact, tq - s.q, s.parent).astype(F32))
        in_slot = jnp.zeros(C, jnp.int32).at[ci].add(ok.astype(jnp.int32)) > 0
        arrival = s.arrival
        adv, sigma, hs = d.adv[h], d.sigma[h], d.half_spread

        def bar(carry, jj):
            s, exc, v_prev = carry
            jb = SUBS * (h + 1) + jj
            aux = None
            if executor is None:
                frac = jnp.ones(C, F32)
            else:
                mk = d.mark5[jb - 1]
                vv = _value(d, s.cash, s.q, jb - 1)
                vs = jnp.where(vv > 0, vv, 1.0)
                m1_, m0_ = mk[ci], d.mark5[jb - 2][ci]
                good = ok & (m1_ > 0) & (m0_ > 0)
                pxx = jnp.where(ok & (m1_ > 0), m1_, 1.0)
                qs = jnp.where(ok, s.q[ci], 0.0)
                so = SliceObs(rem=jnp.where(ok, s.parent[ci], 0.0), pos=qs, px=pxx, mid=pxx,
                              value=vv, weights=qs * pxx / vs, cash_w=s.cash / vs,
                              sub_ret=jnp.where(good, jnp.log(jnp.where(good, m1_ / m0_, 1.0)), 0.0),
                              volume=jnp.where(ok & (adv[ci] > 0),
                                               d.qv5[jb - 1][ci] / jnp.where(adv[ci] > 0, adv[ci] / 288.0, 1.0), 0.0),
                              half_spread=hs[ci])
                aggr, _, new_rem, exc, aux = executor(so, jj, exc)
                if new_rem is not None:
                    raise NotImplementedError("per-slice retargeting is not wired for the replay")
                frac = jnp.zeros(C, F32).at[ci].add(jnp.where(ok, aggr, 0.0))
            notional0 = s.exec_notional
            s2, info = execute(cfg, d, s, frac)
            fill = info["fill"]
            vw = d.vwap5[jb]
            p = jnp.where(jnp.isfinite(vw), vw, 0.0)
            costs, _ = _COSTS(cfg, fill, p, notional0, adv, sigma, hs)
            paid = fill * p + costs[:, 0] + costs[:, 1] + costs[:, 2]
            vj = _value(d, s2.cash, s2.q, jb)
            lr = jnp.log(jnp.maximum(vj, 1e-6) / jnp.maximum(v_prev, 1e-6))
            # fills outside the slots (compulsory exits of assets that left the top 20)
            xis = jnp.sum(jnp.where(~in_slot & (fill != 0), paid - fill * arrival, 0.0))
            return (s2, exc, vj), (jnp.where(ok, fill[ci], 0.0), jnp.where(ok, paid[ci], 0.0), lr,
                                   xis, aux)

        (s, exc, _), (fill, paid, slr, xis, aux) = jax.lax.scan(bar, (s, exc, s.v_decision),
                                                                jnp.arange(SUBS))
        s, reward, done, info = finish_hour(cfg, d, s)
        L = self.L
        if L == 1:  # hourly cadence: one decision; fills summed over the 12 bars
            fill, paid, slr = fill.sum(0)[None], paid.sum(0)[None], slr.sum()[None]
        vv = info["value"]
        jm = SUBS * (s.h + 1) - 1
        gross = jnp.sum(jnp.where(s.q != 0, s.q * d.mark5[jm], 0.0)) / jnp.where(vv > 0, vv, 1.0)
        mk = d.mark5[jm][ci]
        # after finish_hour the clock is at the next decision, whose slots may hold other assets:
        # report the hour's end in the layout of its own decision (columns ci)
        out = HourOut(value=vv, logret=reward, slice_logret=slr, fill=fill, paid=paid,
                      notional=info["traded_notional"], spread=info["spread"],
                      impact=info["impact"], fee=info["fee"], opp=info["shortfall_opportunity"],
                      gross=gross, ruined=info["bankrupt"], rem_end=jnp.where(ok, s.parent[ci], 0.0),
                      mid_end=jnp.where(ok & (mk > 0), mk, 1.0), extra_is=jnp.sum(xis),
                      pos_end=jnp.where(ok, s.q[ci], 0.0), px_end=jnp.where(ok & (mk > 0), mk, 1.0))
        return s, out, exc, aux
