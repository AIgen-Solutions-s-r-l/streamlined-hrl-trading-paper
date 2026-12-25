#!/usr/bin/env python
"""Pace calibrations of the execution study: the common moderate start and the search's match, each checked in
the three environments (docs/exec-study-protocol.md, section 4.3; docs/exec-study-plan.md, step 4). Untrained
policies and fixed rules only: nothing is trained and no shortfall is computed.

    cd experiments/xl && uv run python ../../checks/exec_pace_calibration.py > ../../checks/exec_pace_calibration.out
    ... --trial      # small sizes, keys of the test root, writes no record

The target, the searches, the acceptance and the condition are described in `xl/exec_pace.py` and were fixed
before the first run (docs/decisions/XL.md, 2026-12-25, step 4). Writes `xl/exec_pace_common.json` and
`xl/exec_pace.json` whatever they show. Exits with 1 only if neither calibration passes. The work is split over
processes; the split does not enter the numbers.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "xl"))
os.environ["JAX_PLATFORMS"] = "cpu"
CORES = 3  # per worker
if mp.current_process().name != "MainProcess":  # before JAX starts: it opens a thread per core it may use
    _all = sorted(os.sched_getaffinity(0))
    _i = CORES * (int(mp.current_process().name.rsplit("-", 1)[1]) - 1)  # "SpawnProcess-7"
    os.sched_setaffinity(0, {_all[(_i + j) % len(_all)] for j in range(CORES)})

import jax  # noqa: E402
import numpy as np  # noqa: E402
from xl import exec_pace as EP  # noqa: E402
from xl import pace as PC  # noqa: E402
from xl.exec_env import ENVS  # noqa: E402

LAB = None


def _init(sizes, test, cache):
    """`cache`: compiled programs, shared by the processes of this run."""
    global LAB
    jax.config.update("jax_compilation_cache_dir", cache)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
    LAB = EP.Lab(sizes, test)


def _run(task):
    return LAB.run(*task)


class Bench:
    """Batches of rollouts over a pool, put back in order."""

    def __init__(self, pool, sizes, adv):
        self.pool, self.sizes, self.adv = pool, sizes, adv

    def compile(self) -> None:
        """Every program once, each in one process, so that the others read it from the cache."""
        cal = [(a, EP.CALIBRATED_IN, EP.CALIB, 0) for a in (*EP.RULES, *EP.ARMS)]
        list(self.pool.map(_run, cal + [(a, e, EP.CHECK, 0) for e in ENVS if e != EP.CALIBRATED_IN for a in EP.ARMS]))

    def first_hours(self, jobs: list[tuple], blocks=None) -> list[dict]:
        """jobs: (arm or rule, environment, stream, offsets, head, draw)."""
        blocks = list(range(self.sizes.n_blocks)) if blocks is None else blocks
        res = self.pool.map(_run, [(n, e, s, b, *rest) for n, e, s, *rest in jobs for b in blocks])
        return [EP.join([next(res) for _ in blocks]) for _ in jobs]

    def cells(self, asks: list[tuple]) -> list[dict]:
        """The searches' evaluation: (arm, theta) in the calibration's environment and on its stream."""
        fhs = self.first_hours([(a, EP.CALIBRATED_IN, EP.CALIB, EP.as_offsets(a, t), None, 0) for a, t in asks])
        if any(f["failed"].any() for f in fhs):
            raise RuntimeError("failed episodes in the calibration")
        return [PC.cells(f, self.adv) for f in fhs]

    def spreads(self, sets: list[tuple]) -> list[dict]:
        """sets: (environment, stream, {arm: offsets}) -> {head: A5's non-degeneracy measure}."""
        arms = {a: LAB.arm(a) for a in EP.ARMS}
        R = range(1, self.sizes.nd_draws + 1)  # draw 0 is the calibration's and the check's
        jobs = [(a, e, s, off, h, r) for e, s, offs in sets for a, off in offs.items()
                for h in EP.heads(arms[a]) for r in R]
        fhs = iter(self.first_hours(jobs, self.sizes.nd_blocks()))
        out = []
        for _, _, offs in sets:
            d = {}
            for a in offs:
                for name in EP.head_names(a):
                    reps = [next(fhs) for _ in R]
                    d[name] = PC.spread({k: np.stack([x[k] for x in reps]) for k in ("q", "B", "mkt", "pas")})
            out.append(d)
        return out


def share_quantiles(fh: dict) -> dict:
    """The shares H's upper level hands down in a directive's first hour, over parents (unweighted)."""
    x = fh["share"][fh["q"] > 0]
    return {f"q{100 * p:g}": float(np.quantile(x, p)) for p in (0.025, 0.16, 0.5, 0.84, 0.975)} | {"sd": float(x.std())}


def check(bench: Bench, offsets: dict) -> dict:
    """The check of a start in the three environments, on the check's stream, initialisations and noise."""
    out = {}
    fhs = iter(bench.first_hours([(a, e, EP.CHECK, offsets[a], None, 0) for e in ENVS for a in EP.ARMS]))
    nds = iter(bench.spreads([(e, EP.CHECK, offsets) for e in ENVS]))
    for e in ENVS:
        fh = {a: next(fhs) for a in EP.ARMS}
        out[e] = dict(cells={a: PC.cells(f, bench.adv) for a, f in fh.items()},
                      failed_episodes={a: int(f["failed"].sum()) for a, f in fh.items()}, spread=next(nds),
                      hour_share={a: share_quantiles(fh[a]) for a in ("H", "H-fixed")})
    return out


def fit_fixed(bench, offsets_f):
    """H-fixed's own upper offset against F at `offsets_f`, on the sum of the legs."""
    (cf,) = bench.cells([("F", offsets_f["f"])])
    ref = EP.total(cf)
    (th, obj, n), = EP.drive([EP.scan_and_refine("H-fixed", EP.COARSE_FIXED, 1,
                                                 lambda c: PC.gap(EP.total(c), ref)["objective"])], bench.cells)
    return EP.as_offsets("H-fixed", th), dict(objective=obj, candidates=n)


def common(bench: Bench) -> dict:
    fhs = bench.first_hours([(r, EP.CALIBRATED_IN, EP.CALIB, None, None, 0) for r in EP.RULES])
    rules = {r: {k: PC.cells(f, bench.adv)["all"][k] for k in EP.LEGS} for r, f in zip(EP.RULES, fhs)}
    target = dict(EP.midpoint(rules), rules=rules)
    fits = EP.drive([EP.fit_common(u, target) for u in EP.UPPER], bench.cells)
    offs = [{"H": EP.as_offsets("H", f[0]), "F": EP.as_offsets("F", f[1])} for f in fits]
    nds = bench.spreads([(EP.CALIBRATED_IN, EP.CALIB, o) for o in offs])
    tried = []
    for u, (_, _, ch, cf, n), o, nd in zip(EP.UPPER, fits, offs, nds):
        x = EP.ratio(PC.gap(ch, cf))
        tried.append(dict(u=u, offsets=o, steps=n, gap_ratio=x, spread=nd, load=EP.load(x, nd),
                          pooled={a: {k: c["all"][k] for k in EP.LEGS} for a, c in (("H", ch), ("F", cf))}))
    best = tried[EP.UPPER.index(EP.choose({t["u"]: t["load"] for t in tried}))]
    fixed, info = fit_fixed(bench, best["offsets"]["F"])
    offsets = dict(best["offsets"], **{"H-fixed": fixed})
    return EP.seal("common", offsets, check(bench, offsets), dict(tried=tried, h_fixed=info), target)


def match(bench: Bench) -> dict:
    zero = EP.EA.NO_OFFSETS["F"]
    (cf,) = bench.cells([("F", zero["f"])])
    (th, obj, n), = EP.drive([EP.scan_and_refine("H", EP.COARSE_H, 3, lambda c: PC.gap(c, cf)["objective"])], bench.cells)
    fixed, info = fit_fixed(bench, zero)
    offsets = {"H": EP.as_offsets("H", th), "F": dict(zero), "H-fixed": fixed}
    return EP.seal("match", offsets, check(bench, offsets),
                   dict(objective=obj, candidates=n, h_fixed=info), None)


def pp(x: float) -> str:
    return f"{100 * x:+.3f}"


def report(r: dict) -> None:
    kind = r["kind"]
    print(f"\n## {kind}: " + {"common": "a common moderate start", "match": "the search's match (A3)"}[kind])
    if kind == "common":
        t = r["target"]
        print("\nFirst-hour fills on pace_calib, % of arrival notional (market, passive): " + "; ".join(
            f"{n} {100 * v['mkt']:.3f}, {100 * v['pas']:.3f}" for n, v in [*t["rules"].items(), ("TARGET", t)]))
        print("\n u    H slices          F                 H fills         F fills         gap/tol  lowest spread (pp)     load")
        for x in r["search"]["tried"]:
            low = min(x["spread"], key=x["spread"].get)
            print(f"{x['u']:3.1f}  " + "  ".join(f"{v[0]:+7.4f} {v[1]:+7.4f} " for v in (
                x["offsets"]["H"]["lo"], x["offsets"]["F"]["f"])) + "  " + "  ".join(
                f"{100 * x['pooled'][a]['mkt']:6.3f} {100 * x['pooled'][a]['pas']:6.3f} " for a in "HF")
                + f" {x['gap_ratio']:7.3f}  {100 * x['spread'][low]:6.3f} {low:14s} {x['load']:7.3f}")
        print(f"taken: u = {r['offsets']['H']['up0'][0]} (the smallest with load <= {EP.ROOM}, else the smallest load)")
    else:
        print(f"\nobjective {r['search']['objective']:.3e} after {r['search']['candidates']} candidates")
    print(f"calibrated offsets: {json.dumps(r['offsets'])}")
    for e, c in r["check"].items():
        v, x = r["verdict"][e], r["verdict"][e]["h_fixed"]
        yes = lambda b: "PASSED" if b else "FAILED"  # noqa: E731
        print(f"\n[{kind}, {e}] check on {EP.CHECK}")
        for a in EP.ARMS:
            f = c["cells"][a]["all"]
            print(f"  {a:8s} first hour: market {100 * f['mkt']:.3f} %, passive {100 * f['pas']:.3f} %; first slice "
                  f"{100 * f['mkt0']:.3f}, {100 * f['pas0']:.3f}; failed episodes {c['failed_episodes'][a]}")
        print(f"  H - F, pp (market, passive): pooled {pp(v['pooled']['mkt'])}, {pp(v['pooled']['pas'])}; largest cell "
              f"{100 * v['largest_cell']['mkt']:.3f}, {100 * v['largest_cell']['pas']:.3f}: {yes(v['accepted'])}")
        print("  spread by head, pp: " + ", ".join(f"{h} {100 * s:.3f}" for h, s in c["spread"].items()))
        print(f"  non-degeneracy of H and F (1 pp): {yes(v['nondegenerate'])}"
              + ("" if kind == "common" else " (reported, no condition for the match)"))
        g = PC.gap(c["cells"]["H-fixed"], c["cells"]["F"])
        print(f"  H-fixed - F, both legs together: pooled {pp(x['pooled'])}, largest cell {100 * x['largest_cell']:.3f}: "
              f"{yes(x['accepted'])}; non-degeneracy {yes(x['nondegenerate'])}; by leg (no condition), pooled "
              f"{pp(g['all_mkt'])}, {pp(g['all_pas'])}")
        for a, q in c["hour_share"].items():
            print(f"  hourly share handed down by untrained {a}: " + ", ".join(f"{k} {y:.4f}" for k, y in q.items()))
    print(f"\n[{kind}] {'PASSED' if r['passed'] else 'FAILED'} in the three environments together; H-fixed's own offset "
          + ("passed" if r["h_fixed_passed"] else "FAILED: H-fixed starts with no offset under this start"))
    print(f"start: {json.dumps(r['start'])}")


def main() -> int:
    global LAB
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) // CORES))
    a = ap.parse_args()
    sizes = EP.Sizes(horizon=48, episodes=32, nd_draws=4, nd_episodes=16) if a.trial else EP.PRODUCTION
    t0 = time.perf_counter()
    LAB = EP.Lab(sizes, a.trial)
    with tempfile.TemporaryDirectory() as cache, \
            ProcessPoolExecutor(min(a.workers, os.cpu_count() or 1), mp_context=mp.get_context("spawn"),
                                initializer=_init, initargs=(sizes, a.trial, cache)) as pool:
        bench = Bench(pool, sizes, LAB.adv)
        bench.compile()
        print(f"compiled: {time.perf_counter() - t0:.0f} s", file=sys.stderr, flush=True)
        records = {"common": common(bench), "match": match(bench)}
    print("EXECUTION STUDY, pace calibrations. Untrained policies and fixed rules: NOT A RESULT on any arm")
    print(f"calibration: {EP.CALIB}, {sizes.episodes} episodes, initialisations {EP.INIT_SEEDS[EP.CALIB]}, positive control\n"
          f"check: {EP.CHECK}, {sizes.episodes} episodes, initialisations {EP.INIT_SEEDS[EP.CHECK]}, each environment\n"
          f"acceptance: per leg, pooled {100 * PC.ACCEPT_POOLED} pp, every cell {100 * PC.ACCEPT_CELL:g} pp; "
          f"non-degeneracy: {sizes.nd_draws} draws on {sizes.nd_episodes} episodes, every head at least "
          f"{100 * PC.ND_THRESHOLD:g} pp")
    if a.trial:
        print("TRIAL: small sizes, keys of the test root. No record is written")
    for r in records.values():
        report(r)
    s = EP.start_that_applies(records)
    print(f"\n## Section 4.3, item 3\n\napplies: {s['applies']}\nstart: {json.dumps(s['start'])}")
    for k, w in s["why"].items():
        print(f"{k}: " + ("passes" if not w else "; ".join(w)))
    print(f"{time.perf_counter() - t0:.0f} s", file=sys.stderr)
    if not a.trial:
        for k, r in records.items():
            (REPO / EP.RECORDS[k]).write_text(json.dumps(r, indent=1, allow_nan=False) + "\n")
    return int(s["applies"] is None)


if __name__ == "__main__":
    sys.exit(main())
