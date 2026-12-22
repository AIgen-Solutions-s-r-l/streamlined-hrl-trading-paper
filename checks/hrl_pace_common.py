#!/usr/bin/env python
"""Common reference pace of the HRL search's mandate arms: calibration, its checks and the
non-degeneracy measure (docs/hrl-search.md, amendment A5; GitHub issues #1, #8).

    cd experiments/xl && uv run python ../../checks/hrl_pace_common.py \
        > ../../checks/hrl_pace_common.out

The reference is one fixed rule, the central member of the fixed-pace family (`xl.pace.REFERENCE`:
market and passive shares both 1 - 0.5^(1/24) of the remainder at every slice, with the learned
arms' deadline floor), chosen without any arm's or control's outcome. For each configuration
below:

- F's actor-bias offsets (market, passive) are chosen so that untrained F realises, in
  expectation over its exploration noise, the reference's market and passive fills in each
  directive's first hour, by deadline and ADV tercile (A3's cells and objective, the reference in
  F's place): a coarse scan of one offset common to both legs, then a pattern search, offsets in
  [-8, 8], common random numbers.
- H's upper-level offset is held at a rung of `xl.pace.UPPER_RUNGS` (0 first) and its slice
  level's offsets (market, passive) are chosen in the same way against the same reference.
- The check, on another stream and other initialisations, with the acceptance fixed before it
  ran (A3's: per leg, pooled within 0.25 pp and within 1 pp in every cell, no failed episode):
  F against the reference, H against the reference and H against F; and the residual at
  initialisation, |IS(F) - IS(H)| of the untrained stochastic policies on the check, at most a
  quarter of MRE_dev. The rung is the smallest at which all of them hold; if none does, the
  configuration has no passing calibration and cannot run with "common".
- Non-degeneracy (`xl.pace.spread`, threshold `ND_THRESHOLD`) of every action head of every level
  of both arms, under the common calibration, under A3's matched calibration and with no offsets.

Calibration: the key stream `pace_calib` (index 171), 128 episodes, the initial parameters of
seeds 800-803 (32 episodes each), stochastic policies. Check: `pace_check` (index 172), 128
episodes, seeds 804-807. Residuals, deterministic and stochastic, are also given on `pace_calib`
and on the review's 16 weeks (`PRNGKey(31003)`), next to the reference rule's own IS.

Untrained policies and fixed rules only: nothing is trained and no trained arm is evaluated.
Writes `experiments/xl/xl/pace_common.json`.
"""
from __future__ import annotations

import concurrent.futures as cf
import contextlib
import io
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
XL = ROOT / "experiments" / "xl"
sys.path.insert(0, str(XL))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import run_mandate as R  # noqa: E402
from xl import campaign as C  # noqa: E402
from xl import marms as MA  # noqa: E402
from xl import pace as PC  # noqa: E402
from xl.market import Need  # noqa: E402

E_TOTAL = int(os.environ.get("PACE_EPISODES", 128))  # 128; smaller only to test the script
ND_R = int(os.environ.get("PACE_ND_REPLICATES", PC.ND_REPLICATES))
ND_E = int(os.environ.get("PACE_ND_EPISODES", PC.ND_EPISODES))
STREAM, CHECK = "pace_calib", "pace_check"
CONFIGS = {"default": {}, "passive_off": {"shared": {"passive": False}},
           "queue_reset": {"shared": {"queue_reset": True}},
           "split_f": {"f": {"embedding": "split"}}}
COARSE = tuple(np.arange(-6.0, 1.0 + 1e-9, 0.5))  # one offset common to the market and passive legs
STEP0, STEP_MIN = 0.25, 1 / 32
KEEP = ("cells", "all_mkt", "all_pas", "max_abs_mkt", "max_abs_pas")  # a check's recorded numbers
PRODUCTION_RUN = (E_TOTAL, ND_R, ND_E) == (PC.PRODUCTION["episodes"], PC.PRODUCTION["nd_replicates"],
                                           PC.PRODUCTION["nd_episodes"])
# a run at other sizes tests the script: it writes a diagnostic file the runner never reads
OUT_FILE = "pace_common.json" if PRODUCTION_RUN else "pace_common_diagnostic.json"
BOUND = MA.PACE_BOUND


def split(tree, S):
    return jax.tree_util.tree_map(lambda a: a.reshape((S, a.shape[0] // S) + a.shape[1:]), tree)


def flat(tree):
    return jax.tree_util.tree_map(lambda a: a.reshape((-1,) + a.shape[2:]), tree)


def failures(ex) -> int:
    return int(sum(np.asarray(ex[k]).sum() for k in ("bad", "gross", "px")))


def hour_share_quantiles(offset: float, n: int = 200_001) -> dict:
    """The distribution of an upper level's hour share sigmoid(offset + e), e ~ N(0, 1) (unit
    exploration noise in logit space): its 2.5 %, 16 %, 50 %, 84 % and 97.5 % points, mean and
    standard deviation, by quadrature on a fine grid."""
    from math import erf, sqrt
    z = np.linspace(-9, 9, n)
    pdf = np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)
    s = 1 / (1 + np.exp(-(offset + z)))
    w = pdf * (z[1] - z[0])
    mean = float((s * w).sum())
    sd = float(np.sqrt(((s - mean) ** 2 * w).sum()))
    phi_inv = {0.025: -1.959963984540054, 0.16: -0.994457883209753, 0.5: 0.0,
               0.84: 0.994457883209753, 0.975: 1.959963984540054}
    if not (abs(0.5 * (1 + erf(phi_inv[0.975] / sqrt(2))) - 0.975) < 1e-12):
        raise RuntimeError("internal consistency")
    q = {f"q{int(round(100 * p * 10)) / 10:g}": float(1 / (1 + np.exp(-(offset + v))))
         for p, v in phi_inv.items()}
    return dict(offset=offset, mean=mean, sd=sd, **q)


def nondegeneracy(arms: dict, fns: dict, ep_c, modes: dict, n_rep: int | None = None,
                  n_eps: int | None = None) -> dict:
    """`xl.pace.spread` of every head of both arms, for each {mode: {arm: offsets}}: the first
    n_eps / S episodes of each check initialisation (ep_c [S, E, ...]), n_rep noise draws each,
    every other head at its mean."""
    n_rep, n_eps = n_rep or ND_R, n_eps or ND_E
    S = len(PC.CHECK_SEEDS)
    E1 = n_eps // S
    ep_nd = jax.tree_util.tree_map(lambda x: jnp.repeat(x[:, :E1], n_rep, axis=0), ep_c)
    keys = jax.random.split(jax.random.PRNGKey(13), S * n_rep * E1).reshape(S * n_rep, E1, -1)
    nd = {}
    for mode, offs in modes.items():
        nd[mode] = {}
        for a in ("H", "F"):
            base = PC.init_params(arms[a], PC.CHECK_SEEDS, offs[a])
            for hd in PC.heads(arms[a]):
                ps = [PC.isolate(p, hd) for p in base for _ in range(n_rep)]
                fh, ex = fns[(a, False)](PC.stack(ps), ep_nd, keys)
                if not (failures(ex) == 0):
                    raise RuntimeError(f"{a} failed episodes in the non-degeneracy check")
                fh = jax.tree_util.tree_map(
                    lambda x: np.moveaxis(np.asarray(x).reshape((S, n_rep) + x.shape[1:]), 1, 0), fh)
                nd[mode][f"{a}:{PC.head_name(hd)}"] = PC.spread(fh)
    return nd


_SHARED: dict = {}


def shared() -> dict:
    """The task, the normaliser and the path sets (built once per process)."""
    if not _SHARED:
        sc = R.SCALES["full"]
        rc, pe, be = R.setup(sc)
        norm = R.fit_normalizer(sc, rc, pe)
        S = len(PC.INIT_SEEDS)
        per = E_TOTAL // S
        data = {st: (split(PC.episodes(rc, pe, st, E_TOTAL, norm), S),
                     jax.random.split(jax.random.PRNGKey(7), E_TOTAL).reshape(S, per, -1))
                for st in (STREAM, CHECK)}
        rev = C.market(rc, pe, jax.random.split(jax.random.PRNGKey(31003), 16), jnp.zeros((16, 4)),
                       Need(feats=True), None, norm)
        data["review16"] = (split(rev, S), jax.random.split(jax.random.PRNGKey(7), 16).reshape(S, 16 // S, -1))
        _SHARED.update(rc=rc, pe=pe, be=be, S=S, data=data, adv=np.asarray(pe.adv),
                       seeds_of={STREAM: PC.INIT_SEEDS, CHECK: PC.CHECK_SEEDS, "review16": PC.CHECK_SEEDS},
                       matched_file=json.loads(MA.PACE_FILE.read_text())["calibrations"])
    return _SHARED


def run_config(name: str) -> tuple[str, dict]:
    """Calibrate, check and measure one configuration; returns (its report, its record)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        row = _run_config(name)
    return buf.getvalue(), row


def _run_config(name: str) -> dict:
    over = CONFIGS[name]
    g = shared()
    rc, pe, be, S, data, adv = g["rc"], g["pe"], g["be"], g["S"], g["data"], g["adv"]
    seeds_of, matched_file = g["seeds_of"], g["matched_file"]
    t0 = time.perf_counter()
    cfg = MA.cfg_from_dict(dict(over, shared=dict(over.get("shared", {}), init_pace="default")))
    h, f, _ = MA.make_arms(cfg, be.n)
    arms = {"H": h, "F": f}
    key = MA.pace_key(cfg, be.n)
    passive = cfg.shared.passive
    fns = {(a, det): PC.rollout_fn(arm, rc, be, pe, det) for a, arm in arms.items()
           for det in (False, True)}
    ref_fn = PC.reference_fn(rc, be, pe, passive, cfg.shared.queue_reset)

    def reference(st):
        ep, keys = data[st]
        fh, ex = ref_fn(flat(ep), flat(keys))
        if not (failures(ex) == 0):
            raise RuntimeError(f"the reference failed episodes on {st}")
        return PC.cells(fh, adv), fh, ex

    refs = {st: reference(st) for st in data}

    def evaluate(a, offs, st, det=False):
        """[(cells, fh, ex)] per offsets candidate, on st's episodes with st's
        initialisations and common noise."""
        ep, keys = data[st]
        ps = [p for o in offs for p in PC.init_params(arms[a], seeds_of[st], o)]
        rep = lambda x: jnp.concatenate([x] * len(offs))  # noqa: E731
        fh, ex = fns[(a, det)](PC.stack(ps), jax.tree_util.tree_map(rep, ep), rep(keys))
        if not (failures(ex) == 0):
            raise RuntimeError(f"{a} failed episodes on {st}")
        out = []
        for i in range(len(offs)):
            sl = lambda x: x[i * S:(i + 1) * S]  # noqa: E731
            fi, xi = flat(jax.tree_util.tree_map(sl, fh)), flat(jax.tree_util.tree_map(sl, ex))
            out.append((PC.cells(fi, adv), fi, xi))
        return out

    def calibrate(a, to_off):
        """Coarse scan of one offset common to both legs, then a pattern search on (market,
        passive) (the passive leg fixed at 0 without passive orders), against the reference
        on the calibration stream."""
        c_ref = refs[STREAM][0]
        cand = [np.array([c, c if passive else 0.0]) for c in COARSE]
        res = evaluate(a, [to_off(t) for t in cand], STREAM)
        objs = [PC.gap(r[0], c_ref)["objective"] for r in res]
        i = int(np.argmin(objs))
        theta, best, n_eval = cand[i], (objs[i], res[i]), len(cand)
        coarse_line = ", ".join(f"{c:+.1f}: {o:.3e}" for c, o in zip(COARSE, objs))
        step = STEP0
        while step >= STEP_MIN:
            cand = []
            for d in range(2 if passive else 1):
                for sgn in (1, -1):
                    t = theta.copy()
                    t[d] += sgn * step
                    if abs(t[d]) <= BOUND:
                        cand.append(t)
            res = evaluate(a, [to_off(t) for t in cand], STREAM)
            n_eval += len(cand)
            objs = [PC.gap(r[0], c_ref)["objective"] for r in res]
            j = int(np.argmin(objs))
            if objs[j] < best[0]:
                theta, best = cand[j], (objs[j], res[j])
            else:
                step /= 2
        return theta, best, n_eval, coarse_line

    print(f"## {name}\n\nkey {json.dumps(key)}\n")
    # ---- F against the reference
    th_f, (obj_f, _), n_f, cl_f = calibrate("F", PC.f_offsets_of)
    off_f = PC.f_offsets_of(th_f)
    print(f"[{name}] F: coarse scan of the common offset: {cl_f}")
    print(f"[{name}] F: offsets {json.dumps(off_f)}; objective {obj_f:.3e} after {n_f} candidates")
    (cf_chk, fh_fchk, ex_fchk), = evaluate("F", [off_f], CHECK)
    g_f = PC.gap(cf_chk, refs[CHECK][0])
    ok_f = PC.accepted(g_f)
    # ---- H at each rung until every acceptance holds
    tried, attempts, chosen = [], [], None
    for rung in PC.UPPER_RUNGS:
        to_h = lambda t, r=rung: PC.offsets_of((r, t[0], t[1]))  # noqa: E731
        th_h, (obj_h, _), n_h, cl_h = calibrate("H", to_h)
        off_h = to_h(th_h)
        (ch_chk, fh_hchk, ex_hchk), = evaluate("H", [off_h], CHECK)
        g_h = PC.gap(ch_chk, refs[CHECK][0])
        g_hf = PC.gap(ch_chk, cf_chk)
        resid = PC.pooled_is(ex_fchk) - PC.pooled_is(ex_hchk)
        ok = dict(f_vs_reference=ok_f, h_vs_reference=PC.accepted(g_h), h_vs_f=PC.accepted(g_hf),
                  residual=abs(resid) <= PC.ACCEPT_RESIDUAL_BP)
        print(f"[{name}] H, upper offset {rung:+.0f}: coarse scan of the common slice offset: {cl_h}")
        print(f"[{name}] H, upper offset {rung:+.0f}: offsets {json.dumps(off_h)}; objective "
              f"{obj_h:.3e} after {n_h} candidates")
        print(f"[{name}] H, upper offset {rung:+.0f}, on {CHECK}: H - reference pooled "
              f"{100 * g_h['all_mkt']:+.3f}, {100 * g_h['all_pas']:+.3f} pp, largest cell "
              f"{100 * g_h['max_abs_mkt']:.3f}, {100 * g_h['max_abs_pas']:.3f} pp; H - F pooled "
              f"{100 * g_hf['all_mkt']:+.3f}, {100 * g_hf['all_pas']:+.3f} pp, largest cell "
              f"{100 * g_hf['max_abs_mkt']:.3f}, {100 * g_hf['max_abs_pas']:.3f} pp; residual "
              f"IS(F) - IS(H) {resid:+.4f} bp; {json.dumps(ok)}")
        tried.append(dict(rung=rung, h_offsets=off_h, objective=obj_h, candidates=n_h,
                          check=dict(h_vs_reference=g_h, h_vs_f=g_hf), residual_bp=resid,
                          accepted=ok))
        attempts.append(dict(rung=rung, off_h=off_h, obj_h=obj_h, ch=ch_chk, g_h=g_h, g_hf=g_hf,
                             resid=resid, fh_h=fh_hchk, ex_h=ex_hchk))
        if all(ok.values()):
            chosen = attempts[-1]
            break
        # F's own check does not depend on H's rung: if it fails no rung can pass, and the
        # remaining rungs are still calibrated and checked, for the record
    print(f"[{name}] F on {CHECK}: F - reference pooled {100 * g_f['all_mkt']:+.3f}, "
          f"{100 * g_f['all_pas']:+.3f} pp, largest cell {100 * g_f['max_abs_mkt']:.3f}, "
          f"{100 * g_f['max_abs_pas']:.3f} pp; {'PASSED' if ok_f else 'FAILED'}")
    passed_fill = chosen is not None
    if not passed_fill:
        print(f"[{name}] NO PASSING CALIBRATION at any rung of {PC.UPPER_RUNGS}"
              + ("" if ok_f else " (F's own check failed, whatever H's rung)")
              + ": this configuration cannot run with init_pace = 'common'. Reported below, "
              "for the record and labelled NOT PASSING: F's offsets and H's at upper offset 0.")
        chosen = attempts[0]
    off_h, rung = chosen["off_h"], chosen["rung"]
    if passed_fill:
        print(f"[{name}] rung used: upper offset {rung:+.0f}"
              + (" (zero: no rung needed)" if rung == 0 else
                 f" (the acceptance failed at {[t['rung'] for t in tried[:-1]]})"))
    c_ref = refs[CHECK][0]
    print("  cell (deadline h, ADV tercile) on pace_check: weight | reference market, passive "
          "| F - ref | H - ref | H - F (pp)")
    for c in chosen["g_h"]["cells"]:
        gf_, gh_, ghf_ = g_f["cells"][c], chosen["g_h"]["cells"][c], chosen["g_hf"]["cells"][c]
        print(f"    {c:7s} {c_ref[c]['w']:.3f} | {c_ref[c]['mkt']:.4f} {c_ref[c]['pas']:.4f} | "
              f"{100 * gf_['mkt']:+.3f} {100 * gf_['pas']:+.3f} | {100 * gh_['mkt']:+.3f} "
              f"{100 * gh_['pas']:+.3f} | {100 * ghf_['mkt']:+.3f} {100 * ghf_['pas']:+.3f}")
    a_ = lambda c: c["all"]  # noqa: E731
    print(f"  first slice / first hour, pooled, on {CHECK}: reference market {a_(c_ref)['mkt0']:.4f} / "
          f"{a_(c_ref)['mkt']:.4f}, passive {a_(c_ref)['pas0']:.4f} / {a_(c_ref)['pas']:.4f}; "
          f"F {a_(cf_chk)['mkt0']:.4f} / {a_(cf_chk)['mkt']:.4f}, {a_(cf_chk)['pas0']:.4f} / "
          f"{a_(cf_chk)['pas']:.4f}; H {a_(chosen['ch'])['mkt0']:.4f} / {a_(chosen['ch'])['mkt']:.4f}, "
          f"{a_(chosen['ch'])['pas0']:.4f} / {a_(chosen['ch'])['pas']:.4f}")
    prof = {}
    for lab, fh_, ex_ in (("reference", refs[CHECK][1], refs[CHECK][2]), ("F", fh_fchk, ex_fchk),
                          ("H", chosen["fh_h"], chosen["ex_h"])):
        prof[lab] = {f"D{d}": PC.profile(fh_, ex_, d) for d in (12, 24)}
    for d in (12, 24):
        print(f"  unfilled after hours 1-6 of a {d}-hour directive, on {CHECK}: "
              + "; ".join(f"{lab} " + " ".join(f"{x:.3f}" for x in prof[lab][f'D{d}'])
                          for lab in prof))
    # ---- residuals at initialisation, with sign
    resid = {}
    for st in (STREAM, CHECK, "review16"):
        for det in (False, True):
            (_, _, xf), = evaluate("F", [off_f], st, det)
            (_, _, xh), = evaluate("H", [off_h], st, det)
            lab = f"{st}/{'deterministic' if det else 'stochastic'}"
            resid[lab] = dict(is_f=PC.pooled_is(xf), is_h=PC.pooled_is(xh),
                              d=PC.pooled_is(xf) - PC.pooled_is(xh),
                              is_reference=PC.pooled_is(refs[st][2]))
    print("  residual at initialisation, IS(F) - IS(H) (bp), next to the reference rule's IS:")
    for lab, v in resid.items():
        print(f"    {lab:28s} F {v['is_f']:.3f}  H {v['is_h']:.3f}  F - H {v['d']:+.4f}  "
              f"reference {v['is_reference']:.3f}")
    r_acc = resid[f"{CHECK}/stochastic"]["d"]
    if not (abs(r_acc - chosen["resid"]) < 1e-9):
        raise RuntimeError("internal consistency")
    # ---- non-degeneracy of every head, under common, matched (A3) and no offsets
    mrow = [r for r in matched_file if r["key"] == key]
    off_m = mrow[0]["h_offsets"] if mrow else None
    modes = {"common": {"H": off_h, "F": off_f}}
    if off_m is not None:
        modes["matched"] = {"H": off_m, "F": None}
    modes["default"] = {"H": None, "F": None}
    nd = nondegeneracy(arms, fns, data[CHECK][0], modes)
    nd_ok = {mode: all(v >= PC.ND_THRESHOLD for v in vals.values()) for mode, vals in nd.items()}
    print(f"  non-degeneracy (pp; threshold {100 * PC.ND_THRESHOLD:.0f}):")
    for mode, vals in nd.items():
        print(f"    {mode:8s} " + ", ".join(f"{k} {100 * v:.3f}" for k, v in vals.items())
              + f"  -> {'PASSED' if nd_ok[mode] else 'FAILED'}")
    passed = bool(passed_fill and nd_ok["common"])
    verdict = ("PASSED" if passed else "FAILED (non-degeneracy)" if passed_fill else
               "FAILED (fills or residual on pace_check; no rung passes)")
    print(f"[{name}] {verdict}: rung {rung:+.0f}, F {json.dumps(off_f)}, H {json.dumps(off_h)}\n")
    print(f"[{name}] {time.perf_counter() - t0:.0f} s", file=sys.stderr, flush=True)
    row = dict(
        key=key, name=name, protocol=PC.PROTOCOL,
        reference=dict(name=PC.REFERENCE_NAME, shares=list(PC.REFERENCE)),
        f_offsets=off_f, h_offsets=off_h if passed else None, rung=rung if passed else None,
        passed=passed, reported_h_offsets=off_h, reported_rung=rung,
        stream=STREAM, episodes=E_TOTAL, init_seeds=list(PC.INIT_SEEDS), policies="stochastic",
        objective=dict(F=obj_f, H=chosen["obj_h"]),
        check=dict(stream=CHECK, init_seeds=list(PC.CHECK_SEEDS), episodes=E_TOTAL,
                   accept_pooled=PC.ACCEPT_POOLED, accept_cell=PC.ACCEPT_CELL,
                   f_offsets=off_f, h_offsets=off_h if passed else None,
                   f_vs_reference={k: g_f[k] for k in KEEP},
                   h_vs_reference={k: chosen["g_h"][k] for k in KEEP},
                   h_vs_f={k: chosen["g_hf"][k] for k in KEEP},
                   passed=bool(passed_fill)),
        residual=dict(accept_bp=PC.ACCEPT_RESIDUAL_BP, mre_dev_bp=PC.MRE_DEV_BP,
                      check_stochastic_bp=r_acc, passed=bool(abs(r_acc) <= PC.ACCEPT_RESIDUAL_BP),
                      table=resid),
        nondegenerate=dict(threshold=PC.ND_THRESHOLD, replicates=ND_R, episodes=ND_E,
                           quantiles=list(PC.ND_QUANTILES), stream=CHECK,
                           init_seeds=list(PC.CHECK_SEEDS), heads=nd, passed_by_mode=nd_ok,
                           passed=bool(nd_ok["common"])),
        profile_check=prof, tried=[dict(t, check={k: {kk: vv for kk, vv in v.items() if kk != "cells"}
                                                  for k, v in t["check"].items()}) for t in tried])
    return row


def main() -> int:
    S = len(PC.INIT_SEEDS)
    if E_TOTAL % S or ND_E % S:
        raise SystemExit(f"PACE_EPISODES and PACE_ND_EPISODES must be multiples of {S}")
    if not PRODUCTION_RUN:
        print(f"DIAGNOSTIC RUN (sizes {E_TOTAL}, {ND_R}, {ND_E}, not the production "
              f"{PC.PRODUCTION}): written to xl/{OUT_FILE}, which the runner never reads\n")
    print(__doc__.split("\n\n")[0])
    print(f"reference: {PC.REFERENCE_NAME}, market and passive shares {PC.REFERENCE[0]:.6f}, "
          f"{PC.REFERENCE[1]:.6f} of the remainder at every slice, deadline floor")
    print(f"calibration: {STREAM}, {E_TOTAL} episodes, initialisations {PC.INIT_SEEDS}; check: "
          f"{CHECK}, {E_TOTAL} episodes, initialisations {PC.CHECK_SEEDS}; stochastic policies")
    print(f"acceptance (fixed before the check): per leg, pooled {100 * PC.ACCEPT_POOLED:.2f} pp, "
          f"every cell {100 * PC.ACCEPT_CELL:.0f} pp; residual |IS(F) - IS(H)| stochastic on {CHECK} "
          f"<= MRE_dev / 4 = {PC.ACCEPT_RESIDUAL_BP:.4f} bp; upper rungs {PC.UPPER_RUNGS}")
    print(f"non-degeneracy: every head, the others at their means, {ND_R} noise draws on the first "
          f"{ND_E // S} episodes of each of {S} initialisations ({ND_E} episodes of {CHECK}); "
          f"16th-84th percentile range of the first-hour fill per parent, notional-weighted; "
          f"threshold {100 * PC.ND_THRESHOLD:.0f} pp\n")
    print("Hour share of an upper level, sigmoid(offset + e), e ~ N(0, 1):")
    hs = {}
    for o in (0.0, 1.0, 2.0, 3.0, 8.0):
        hs[o] = hour_share_quantiles(o)
        print(f"  offset {o:+.0f}: 2.5% {hs[o]['q2.5']:.5f}, 16% {hs[o]['q16']:.5f}, median "
              f"{hs[o]['q50']:.5f}, 84% {hs[o]['q84']:.5f}, 97.5% {hs[o]['q97.5']:.5f}; mean "
              f"{hs[o]['mean']:.5f}, sd {hs[o]['sd']:.5f}")
    print(flush=True)
    names = list(CONFIGS)
    # one process per configuration (each is independent and deterministic); reports in order
    with cf.ProcessPoolExecutor(max_workers=len(names), mp_context=mp.get_context("spawn")) as ex:
        results = list(ex.map(run_config, names))
    rows = []
    for text, row in results:
        print(text, end="")
        rows.append(row)
    out = dict(note="Common reference pace of the mandate arms (docs/hrl-search.md, amendment A5): "
                    "both arms' actor-bias offsets against one fixed reference rule. Written by "
                    "checks/hrl_pace_common.py.",
               hour_share=hs and {f"{k:+.0f}": v for k, v in hs.items()}, calibrations=rows)
    (XL / "xl" / OUT_FILE).write_text(json.dumps(out, indent=1) + "\n")
    print(f"written: experiments/xl/xl/{OUT_FILE} ({len(rows)} configurations, "
          f"{sum(bool(r['passed']) for r in rows)} passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
