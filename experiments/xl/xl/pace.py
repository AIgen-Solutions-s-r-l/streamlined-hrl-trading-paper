"""Initial pace of the mandate arms (docs/hrl-search.md, amendment A3; review 3, finding 5).

Untrained H and untrained F start at different execution paces: with zero logits H's hour level
works about half of the remainder in an hour and its slice level half of that at each slice,
while F works half of the whole remainder at each slice. A pace difference alone moved the
initialised shortfall by about 3 bp, the size of the minimum relevant effect. Matched initial pace
removes that head start: H's actor biases get offsets, calibrated on the key stream `pace_calib`
(used for nothing else) so that, in expectation over the policies' exploration noise, untrained H
realises the same market and passive fills as untrained F in each directive's first hour, by
deadline and by ADV tercile. F keeps zero offsets: the handicap of any residual mismatch and of a
saturated hour level falls on H, never on F.

This module measures; `checks/hrl_pace_calibration.py` calibrates and writes
`xl/pace_calibration.json`; `checks/hrl_pace_probe.py` checks the result on `pace_calib` and on
the second unused stream `pace_check`. Untrained policies and fixed rules only: nothing here
trains an arm or compares trained arms.
"""
from __future__ import annotations

import dataclasses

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


def policy_key(seed: int):
    """The runner's policy key of a seed (run_mandate.fit)."""
    return jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), 4242), seed)


def episodes(rc, pe, stream: str, n: int, norm, chunk: int | None = None):
    """n episodes of a pace stream (base condition), with the runner's market inputs."""
    if stream not in STREAMS:
        raise ValueError(f"stream must be one of {STREAMS}")
    ds = C.DataSet(stream, stream, None, "base", n, chunk or n)
    keys, sw = ds.block(0)
    return C.market(dataclasses.replace(rc, n_envs=n), pe, keys, sw, Need(feats=True), None, norm)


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
    """The predeclared acceptance of a calibration's check (`ACCEPT_*`)."""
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


def rollout_fn(arm: MA.Arm, rc, be, pe, det: bool):
    """jit(params [P, ...], ep [P, E], keys [P, E]) -> first-hour fills [P, E, ...] and the
    episodes' pooled shortfall parts: P parameter sets (initialisations x offsets), each on its
    own episodes."""
    cfg = arm.cfg

    def one(params, e, k):
        out = T.run_episode(arm.policy(params, rc.horizon, be.L, det), e, k, be, pe,
                            MA.market_inputs(e, cfg))[0]
        p = out.parents
        return first_hour(out), dict(S=p.S, cost=p.cost, notional=jnp.abs(p.q) * p.B,
                                     rem0=out.steps.rem_frac[::24, 0], rem11=out.steps.rem_frac[::24, -1],
                                     bad=out.bad, gross=out.gross_bound, px=out.px_bad)
    return jax.jit(jax.vmap(jax.vmap(one, in_axes=(None, 0, 0))))


def stack(trees):
    return jax.tree_util.tree_map(lambda *x: jnp.stack(x), *trees)


def init_params(arm: MA.Arm, seeds=INIT_SEEDS, offsets: dict | None = None):
    """The runner's initial parameters of each seed (`make_init`: fold 0 of the policy key),
    without the calibration (`init_h`/`init_f`) and with `offsets` added to H's actor biases."""
    out = []
    for s in seeds:
        k = jax.random.fold_in(policy_key(s), 0)
        p = MA.init_h(k, arm.cfg, arm.n) if arm.name == "H" else MA.init_f(k, arm.cfg, arm.n,
                                                                            arm.f_hidden)
        out.append(MA.apply_offsets(p, offsets) if offsets else p)
    return out


def offsets_of(theta) -> dict:
    """(hour-level bias, slice-level market bias, slice-level passive bias) -> H's offsets."""
    b_u, b_m, b_p = (float(x) for x in theta)
    return {"up0": [b_u], "lo": [b_m, b_p]}


__all__ = ["DEADLINES", "STREAMS", "INIT_SEEDS", "CHECK_SEEDS", "ACCEPT_POOLED", "ACCEPT_CELL",
           "policy_key", "episodes", "first_hour", "cells", "accepted", "gap", "rollout_fn", "stack",
           "init_params", "offsets_of"]
