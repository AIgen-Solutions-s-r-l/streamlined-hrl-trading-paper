"""Initial pace of the mandate arms (docs/hrl-search.md, amendments A3 and A5; review 3, finding 5).

Untrained H and untrained F start at different execution paces: with zero logits H's hour level
works about half of the remainder in an hour and its slice level half of that at each slice,
while F works half of the whole remainder at each slice. A pace difference alone moved the
initialised shortfall by about 3 bp, the size of the minimum relevant effect. Matched initial pace
removes that head start: H's actor biases get offsets, calibrated on the key stream `pace_calib`
(used for nothing else) so that, in expectation over the policies' exploration noise, untrained H
realises the same market and passive fills as untrained F in each directive's first hour, by
deadline and by ADV tercile. F keeps zero offsets: the handicap of any residual mismatch and of a
saturated hour level falls on H, never on F.

That control (`init_pace = "matched"`) saturates H's hour level: the calibrated offset is the
bound +8, where the hour share's exploration barely moves anything. Amendment A5 specified a
common reference pace (`init_pace = "common"`) to replace it: both arms get actor-bias offsets so
that, untrained, each realises the first-hour market and passive fills of one fixed rule, the
central member of the fixed-pace family (`REFERENCE`), by deadline and ADV tercile; H's upper
levels stay at zero offset (expected hour share one half) unless the acceptance needs a rung of
`UPPER_RUNGS`; and no action head of either arm may start degenerate (`spread`, `ND_THRESHOLD`).
Its predeclared acceptance failed in every configuration (`checks/hrl_pace_common.out`), so it is
built and measured here, refused by the runner, and not the default.

This module measures; `checks/hrl_pace_calibration.py` (A3) and `checks/hrl_pace_common.py` (A5)
calibrate and write `xl/pace_calibration.json` and `xl/pace_common.json`;
`checks/hrl_pace_probe.py` checks the results on `pace_calib`, on the second unused stream
`pace_check` and on the review's weeks. Untrained policies and fixed rules only: nothing here
trains an arm or compares trained arms.
"""
from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import campaign as C
from . import marms as MA
from . import mtask as T
from .market import Need

DEADLINES = (2, 6, 12, 24)
STREAMS = ("pace_calib", "pace_check")
# Initialisations (the runner's policy keys of these seeds, fold 4242, s): the calibration's and
# its check's, apart from each other and from every assessment seed (0-4) and the tuning seed (900)
INIT_SEEDS = (800, 801, 802, 803)
CHECK_SEEDS = (804, 805, 806, 807)
# The check's acceptance, fixed before it ran: on `pace_check`, H - F per leg (market, passive),
# pooled within 0.25 pp and in every (deadline, ADV tercile) cell within 1 pp; no failed episode
ACCEPT_POOLED, ACCEPT_CELL = 0.0025, 0.01

# ---- amendment A5: the common reference pace, fixed before any calibration against it ran
# The central member of the fixed-pace family: market and passive shares both 1 - 0.5^(1/24) of
# the remainder at every slice, with the learned arms' deadline floor. Chosen as the grid's centre,
# without any arm's or control's outcome; it is not the family's best member on validation.
REFERENCE_NAME = "fixed_m1_p1"
REFERENCE = T.FIXED_PACE[REFERENCE_NAME]
# H's upper-level offset: 0 (expected hour share one half); only if the acceptance cannot be met
# there, the smallest rung of this ladder (logit units) at which it is; never more
UPPER_RUNGS = MA.UPPER_RUNGS
assert tuple(REFERENCE) == MA.REFERENCE, "pace.REFERENCE and marms.REFERENCE must agree"
# The residual at initialisation: |IS(F) - IS(H)| of the untrained stochastic policies on
# `pace_check` (the check's episodes, initialisations and noise) at most a quarter of MRE_dev, the
# minimum relevant effect of the development set (section 4.5, from the committed TWAP control of
# cycle mandate-review3: results/hrl-search/cpu-controls-review3-rebased-2026-12-21/controls.json)
MRE_DEV_BP = 3.7279112955249625
ACCEPT_RESIDUAL_BP = MRE_DEV_BP / 4
# Non-degeneracy, the same for every action head of every level of both arms: with every other
# head (of its own and of the other levels) held at its mean, a head's own exploration noise must
# move the realised first-hour fill (market plus passive, over |q|) of a parent between its 16th
# and 84th percentile over ND_REPLICATES noise draws by at least ND_THRESHOLD, notional-weighted
# over the scored parents of ND_EPISODES episodes of `pace_check` (initialisations CHECK_SEEDS).
# 1 pp is the per-cell tolerance within which the calibration calls two paces equal: a head whose
# noise moves the fills by less starts below the precision at which the control equates the arms.
ND_THRESHOLD = 0.01
ND_REPLICATES = 16
ND_EPISODES = 32
ND_QUANTILES = (0.16, 0.84)
LOG_STD_OFF = -30.0  # a head "held at its mean": its log-std at -30 (std 1e-13; finite log-probability)
# The calibration's production sizes and protocol: a record made with other sizes is a diagnostic
# (written elsewhere by checks/hrl_pace_common.py) and never a calibration the runner uses
PROTOCOL = "A5-v1"
PRODUCTION = dict(episodes=128, nd_replicates=ND_REPLICATES, nd_episodes=ND_EPISODES)
CELL_NAMES = tuple(f"D{d}_t{t}" for d in DEADLINES for t in range(3))


def policy_key(seed: int):
    """The runner's policy key of a seed (run_mandate.fit)."""
    return jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), 4242), seed)


def episodes(rc, pe, stream: str, n: int, norm, chunk: int | None = None,
             need: Need = Need(feats=True), eref=None):
    """n episodes of a pace stream (base condition), with the runner's market inputs: M1's
    features by default; `need` and `eref` as the runner's for ELTRA inputs (computed in place)."""
    if stream not in STREAMS:
        raise ValueError(f"stream must be one of {STREAMS}")
    ds = C.DataSet(stream, stream, None, "base", n, chunk or n)
    keys, sw = ds.block(0)
    return C.market(dataclasses.replace(rc, n_envs=n), pe, keys, sw, need, eref, norm)


def first_hour(out) -> dict:
    """Per episode, directive and asset [E, K, N]: |q|, B, the deadline and the units filled by
    the market and the passive legs in the directive's first hour (slices 0 .. L-1 of hours
    0, 24, ...), and in its first slice."""
    st = out.steps
    b = st.mkt.ndim - 3  # 0 for one episode, 1 for a batch
    take = (slice(None),) * b + (slice(None, None, 24),)
    mk = jnp.abs(st.mkt[take])  # [(E,) K, L, N]
    ps = jnp.abs(st.pas[take])
    j0 = (slice(None),) * (b + 1) + (0,)
    return dict(q=jnp.abs(out.parents.q), B=out.parents.B, deadline=out.parents.deadline,
                mkt=mk.sum(b + 1), pas=ps.sum(b + 1), mkt0=mk[j0], pas0=ps[j0])


def cells(fh: dict, adv: np.ndarray) -> dict:
    """Notional-weighted fill fractions by (deadline, ADV tercile) and overall:
    {cell: dict(w, mkt, pas, mkt0, pas0)} with w the cell's share of the first-hour notional. ADV
    terciles as N1's (amendment A3): ADV at arrival in currency (`adv` units x B), formed once over
    every scored parent, ties by asset index (`mtask.adv_terciles`)."""
    q = np.asarray(fh["q"], np.float64)
    B = np.asarray(fh["B"], np.float64)
    den = q * B
    D = np.broadcast_to(np.asarray(fh["deadline"], np.float64)[..., None], q.shape)
    N = q.shape[-1]
    flat = dict(scored=(q > 0).reshape(-1), adv=(np.asarray(adv, np.float64) * B).reshape(-1),
                asset=np.broadcast_to(np.arange(N), q.shape).reshape(-1), q=q.reshape(-1))
    T3 = T.adv_terciles(flat).reshape(q.shape)
    tot = den.sum()
    out = {}

    def one(m):
        d = den[m].sum()
        r = {k: float((np.asarray(fh[k], np.float64) * B)[m].sum() / d) if d > 0 else float("nan")
             for k in ("mkt", "pas", "mkt0", "pas0")}
        return dict(w=float(d / tot), **r)
    for dl in DEADLINES:
        for t in range(3):
            out[f"D{dl}_t{t}"] = one((D == dl) & (T3 == t) & (q > 0))
    out["all"] = one(q > 0)
    return out


def accepted(g: dict) -> bool:
    """The predeclared acceptance of a calibration's check (`ACCEPT_*`), on every
    (deadline, tercile) cell: a missing cell or a non-finite gap fails."""
    legs = [v.get(k) for v in g["cells"].values() for k in ("mkt", "pas")]
    if set(g["cells"]) != set(CELL_NAMES) or not all(
            _num(x) for x in legs + [g[k] for k in ("all_mkt", "all_pas", "max_abs_mkt", "max_abs_pas")]):
        return False
    return (abs(g["all_mkt"]) <= ACCEPT_POOLED and abs(g["all_pas"]) <= ACCEPT_POOLED
            and g["max_abs_mkt"] <= ACCEPT_CELL and g["max_abs_pas"] <= ACCEPT_CELL)


def gap(ch: dict, cf: dict) -> dict:
    """H minus F per cell (fill fractions), and the calibration's objective: the cell-weighted
    sum of squared market and passive gaps (weights: F's cell shares)."""
    g = {c: dict(mkt=ch[c]["mkt"] - cf[c]["mkt"], pas=ch[c]["pas"] - cf[c]["pas"])
         for c in cf if c != "all" and cf[c]["w"] > 0}
    obj = sum(cf[c]["w"] * (v["mkt"] ** 2 + v["pas"] ** 2) for c, v in g.items())
    return dict(cells=g, objective=float(obj),
                max_abs_mkt=max(abs(v["mkt"]) for v in g.values()),
                max_abs_pas=max(abs(v["pas"]) for v in g.values()),
                all_mkt=ch["all"]["mkt"] - cf["all"]["mkt"], all_pas=ch["all"]["pas"] - cf["all"]["pas"])


def _extras(out) -> dict:
    p = out.parents
    return dict(S=p.S, cost=p.cost, notional=jnp.abs(p.q) * p.B,
                rem0=out.steps.rem_frac[::24, 0], rem11=out.steps.rem_frac[::24, -1],
                # the remaining fraction after each of a directive's first six hours [K, 6, N]
                rem_hours=out.steps.rem_frac.reshape((-1, 24) + out.steps.rem_frac.shape[1:])[:, :6, -1],
                bad=out.bad, gross=out.gross_bound, px=out.px_bad)


def profile(fh: dict, ex: dict, deadline: int) -> list[float]:
    """Notional-weighted share of the parents of directives with this deadline still unfilled
    after each of their first six hours (a disclosure of the pace beyond the first hour)."""
    q = np.asarray(fh["q"], np.float64)
    B = np.asarray(fh["B"], np.float64)
    D = np.broadcast_to(np.asarray(fh["deadline"], np.float64)[..., None], q.shape)
    m = (q > 0) & (D == deadline)
    w = q * B
    r = np.asarray(ex["rem_hours"], np.float64)  # [..., K, 6, N]
    return [float((r[..., j, :] * w)[m].sum() / w[m].sum()) for j in range(r.shape[-2])]


def rollout_fn(arm: MA.Arm, rc, be, pe, det: bool):
    """jit(params [P, ...], ep [P, E], keys [P, E]) -> first-hour fills [P, E, ...] and the
    episodes' pooled shortfall parts: P parameter sets (initialisations x offsets), each on its
    own episodes."""
    cfg = arm.cfg

    def one(params, e, k):
        out = T.run_episode(arm.policy(params, rc.horizon, be.L, det), e, k, be, pe,
                            MA.market_inputs(e, cfg))[0]
        return first_hour(out), _extras(out)
    return jax.jit(jax.vmap(jax.vmap(one, in_axes=(None, 0, 0))))


def reference_fn(rc, be, pe, passive: bool = True, queue_reset: bool = False):
    """jit(ep [E], keys [E]) -> the reference rule's first-hour fills and shortfall parts [E, ...]
    (A5's `REFERENCE`, with the configuration's passive and queue settings, as both arms have)."""
    m, p = REFERENCE
    pol = T.fixed_pace(m, p)._replace(passive=passive, queue_reset=queue_reset)

    def one(e, k):
        out = T.run_episode(pol, e, k, be, pe)[0]
        return first_hour(out), _extras(out)
    return jax.jit(jax.vmap(one))


def pooled_is(ex) -> float:
    """Pooled IS (bp of arrival notional) of a batch of episodes' shortfall parts."""
    S, den = (np.asarray(ex[k], np.float64) for k in ("S", "notional"))
    return float(1e4 * S.sum() / den.sum())


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def head_names(n_upper: int, passive: bool) -> set[str]:
    """The non-degeneracy measure's head names for both arms of a configuration."""
    out = {f"H:up{i}.share" for i in range(n_upper)} | {"H:lo.market", "F:f.market"}
    return out | ({"H:lo.passive", "F:f.passive"} if passive else set())


def check_matched_record(r: dict, n_upper: int) -> list[str]:
    """Why a matched-pace record (A3) is not a passing calibration (empty: it is one), recomputed
    from its numbers with this module's constants, never from its pass flag alone: production
    sizes, streams and initialisations; no failed episode; the predeclared acceptance over the
    twelve cells, with the maxima those of the cells; one offset common to H's upper levels."""
    why = []
    chk = r.get("check") or {}
    if r.get("episodes") != PRODUCTION["episodes"] or r.get("stream") != "pace_calib" \
            or tuple(r.get("init_seeds") or ()) != INIT_SEEDS or r.get("policies") != "stochastic":
        why.append("the calibration is not 128 stochastic episodes of pace_calib with its initialisations")
    if chk.get("episodes") != PRODUCTION["episodes"] or chk.get("stream") != "pace_check" \
            or tuple(chk.get("init_seeds") or ()) != CHECK_SEEDS:
        why.append("the check is not 128 episodes of pace_check with the check's initialisations")
    if (chk.get("accept_pooled"), chk.get("accept_cell")) != (ACCEPT_POOLED, ACCEPT_CELL):
        why.append("the check's acceptance is not the predeclared one")
    if chk.get("failed_episodes") != 0:
        why.append(f"failed episodes: {chk.get('failed_episodes')!r}")
    g = dict(chk, cells=chk.get("cells") or {})
    if any(k not in g for k in ("all_mkt", "all_pas", "max_abs_mkt", "max_abs_pas")) or not accepted(g):
        why.append("its numbers do not meet the acceptance on every cell")
    elif any(g[f"max_abs_{k}"] != max(abs(v[k]) for v in g["cells"].values()) for k in ("mkt", "pas")):
        why.append("its largest cell gaps are not its cells'")
    if chk.get("passed") is not True:
        why.append("it did not pass")
    off = r.get("h_offsets") or {}
    if len({tuple(off.get(f"up{i}") or ()) for i in range(n_upper)}) != 1:
        why.append("H's upper levels do not share one offset")
    return why


def check_common_record(r: dict, n_upper: int, passive: bool) -> list[str]:
    """Why a common-pace record is not a passing calibration (empty: it is one), recomputed from
    its numbers with this module's constants, never from its pass flags alone (review of A5,
    finding 9): the protocol and production sizes; the three fill checks with every
    (deadline, tercile) cell present, finite and within `ACCEPT_CELL`, pooled within
    `ACCEPT_POOLED`; the residual within `ACCEPT_RESIDUAL_BP`; every head of both arms at or above
    `ND_THRESHOLD`; the rung the first of `UPPER_RUNGS` whose attempt passed, every earlier one
    failed, and the offsets those of the checked attempt."""
    why = []
    if r.get("protocol") != PROTOCOL:
        why.append(f"protocol {r.get('protocol')!r}, not {PROTOCOL!r}")
    if r.get("episodes") != PRODUCTION["episodes"]:
        why.append(f"calibration episodes {r.get('episodes')!r}")
    chk = r.get("check") or {}
    if chk.get("episodes") != PRODUCTION["episodes"] or tuple(chk.get("init_seeds") or ()) != CHECK_SEEDS \
            or chk.get("stream") != "pace_check":
        why.append("the check is not 128 episodes of pace_check with the check's initialisations")
    if chk.get("accept_pooled") != ACCEPT_POOLED or chk.get("accept_cell") != ACCEPT_CELL:
        why.append("the check's acceptance is not the predeclared one")
    if chk.get("f_offsets") != r.get("f_offsets") or chk.get("h_offsets") != r.get("h_offsets"):
        why.append("the offsets are not those the check measured")
    for g in ("f_vs_reference", "h_vs_reference", "h_vs_f"):
        v = chk.get(g) or {}
        cells = v.get("cells") or {}
        if set(cells) != set(CELL_NAMES):
            why.append(f"{g}: cells {sorted(cells)} are not the twelve (deadline, tercile) cells")
            continue
        legs = [c.get(k) for c in cells.values() for k in ("mkt", "pas")]
        if not all(_num(x) for x in legs) or max(abs(x) for x in legs) > ACCEPT_CELL:
            why.append(f"{g}: a cell gap is missing, non-finite or above {ACCEPT_CELL}")
        pooled = [v.get("all_mkt"), v.get("all_pas")]
        if not all(_num(x) for x in pooled) or max(abs(x) for x in pooled) > ACCEPT_POOLED:
            why.append(f"{g}: a pooled gap is missing, non-finite or above {ACCEPT_POOLED}")
    res = r.get("residual") or {}
    x = res.get("check_stochastic_bp")
    if res.get("accept_bp") != ACCEPT_RESIDUAL_BP or not _num(x) or abs(x) > ACCEPT_RESIDUAL_BP:
        why.append(f"the residual {x!r} is missing, non-finite or above {ACCEPT_RESIDUAL_BP}")
    nd = r.get("nondegenerate") or {}
    hv = (nd.get("heads") or {}).get("common") or {}
    if nd.get("threshold") != ND_THRESHOLD or nd.get("replicates") != PRODUCTION["nd_replicates"] \
            or nd.get("episodes") != PRODUCTION["nd_episodes"]:
        why.append("the non-degeneracy measure is not the predeclared one")
    if set(hv) != head_names(n_upper, passive) or not all(_num(v) and v >= ND_THRESHOLD for v in hv.values()):
        why.append(f"a head is missing, non-finite or below {ND_THRESHOLD}: {hv}")
    tried = r.get("tried") or []
    rungs = [t.get("rung") for t in tried]
    ok = [bool(t.get("accepted")) and all(t["accepted"].values()) for t in tried]
    if not (rungs == list(UPPER_RUNGS[:len(rungs)]) and ok and ok[-1] and not any(ok[:-1])
            and rungs[-1] == r.get("rung") and tried[-1].get("h_offsets") == r.get("h_offsets")):
        why.append("the rung is not the first that passed, or its offsets are not the attempt's")
    return why


def heads(arm: MA.Arm) -> list[tuple[str, int | None]]:
    """The action heads of an arm, (level, index): an upper level's share head (one output per
    asset: index None), the slice level's (H) or F's market (0) and passive (1) heads. With
    passive orders off the passive head is fixed by construction (`MA.fix_passive`) and has no
    exploration to measure."""
    out: list[tuple[str, int | None]] = [(lv, None) for lv in arm.levels() if lv.startswith("up")]
    exe = "f" if arm.name == "F" else "lo"
    out.append((exe, 0))
    if arm.cfg.shared.passive:
        out.append((exe, 1))
    return out


def head_name(h: tuple[str, int | None]) -> str:
    lv, i = h
    return f"{lv}.share" if i is None else f"{lv}.{('market', 'passive')[i]}"


def isolate(params: dict, head: tuple[str, int | None]) -> dict:
    """Every head but `head` held at its mean (log-std `LOG_STD_OFF`); `head` keeps its own."""
    out = dict(params)
    lv0, i0 = head
    for lv, p in params.items():
        ls = p["log_std"]
        keep = jnp.zeros(ls.shape, bool)
        if lv == lv0:
            keep = jnp.ones(ls.shape, bool) if i0 is None else keep.at[i0].set(True)
        out[lv] = dict(p, log_std=jnp.where(keep, ls, LOG_STD_OFF))
    return out


def spread(fh: dict) -> float:
    """The non-degeneracy measure of one head: first-hour fills of R noise draws on the same
    episodes and initialisations, fh's arrays [R, ..., K, N]; per scored parent the 16th-84th
    percentile range over the draws of (market + passive filled in the first hour) / |q|; the
    notional-weighted mean over scored parents (weights |q| B)."""
    q = np.asarray(fh["q"], np.float64)
    B = np.asarray(fh["B"], np.float64)
    x = (np.asarray(fh["mkt"], np.float64) + np.asarray(fh["pas"], np.float64)) / np.maximum(q, 1e-30)
    lo, hi = np.quantile(x, ND_QUANTILES, axis=0)
    w = (q * B)[0]
    m = q[0] > 0
    return float(((hi - lo) * w)[m].sum() / w[m].sum())


def stack(trees):
    return jax.tree_util.tree_map(lambda *x: jnp.stack(x), *trees)


def init_params(arm: MA.Arm, seeds=INIT_SEEDS, offsets: dict | None = None):
    """The runner's initial parameters of each seed (`make_init`: fold 0 of the policy key),
    without the calibration (`init_h`/`init_f`) and with `offsets` added to the arm's actor
    biases."""
    out = []
    for s in seeds:
        k = jax.random.fold_in(policy_key(s), 0)
        p = MA.init_h(k, arm.cfg, arm.n) if arm.name == "H" else MA.init_f(k, arm.cfg, arm.n,
                                                                            arm.f_hidden)
        out.append(MA.apply_offsets(p, offsets) if offsets else p)
    return out


def offsets_of(theta, n_upper: int = 1) -> dict:
    """(upper-level bias, slice-level market bias, slice-level passive bias) -> H's offsets. With
    several upper levels the first is common to all of them (as A5's rungs)."""
    b_u, b_m, b_p = (float(x) for x in theta)
    return {f"up{i}": [b_u] for i in range(n_upper)} | {"lo": [b_m, b_p]}


def f_offsets_of(theta) -> dict:
    """(market bias, passive bias) -> F's offsets (A5)."""
    b_m, b_p = (float(x) for x in theta)
    return {"f": [b_m, b_p]}


__all__ = ["DEADLINES", "STREAMS", "INIT_SEEDS", "CHECK_SEEDS", "ACCEPT_POOLED", "ACCEPT_CELL",
           "REFERENCE_NAME", "REFERENCE", "UPPER_RUNGS", "MRE_DEV_BP", "ACCEPT_RESIDUAL_BP",
           "ND_THRESHOLD", "ND_REPLICATES", "ND_EPISODES", "ND_QUANTILES", "LOG_STD_OFF",
           "PROTOCOL", "PRODUCTION", "CELL_NAMES", "check_common_record", "check_matched_record", "head_names",
           "policy_key", "episodes", "first_hour", "cells", "accepted", "gap", "rollout_fn",
           "reference_fn", "pooled_is", "profile", "heads", "head_name", "isolate", "spread", "stack",
           "init_params", "offsets_of", "f_offsets_of"]
