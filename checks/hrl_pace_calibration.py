#!/usr/bin/env python
"""Matched initial pace of the HRL search's mandate arms: calibration and its check
(docs/hrl-search.md, amendment A3; docs/hrl-search-review-impl-3.md, finding 5).

    cd experiments/xl && uv run python ../../checks/hrl_pace_calibration.py --xl1 <XL-1 run> \
        > ../../checks/hrl_pace_calibration.out

For each configuration below, H's actor-bias offsets (hour level; slice level market and
passive) are chosen so that untrained H realises, in expectation over its exploration noise, the
same market and passive fills as untrained F (zero offsets) in each directive's first hour, by
deadline and ADV tercile (ADV at arrival in currency, terciles as N1's): the minimum over the
offsets of the cell-weighted sum of squared gaps, by a coarse scan of the hour-level offset and a
pattern search, with common random numbers, offsets bounded to [-8, 8].

Calibration: the key stream `pace_calib` (index 171; used for nothing else), 128 episodes of 168
hours of preset m, base condition, the runner's full-scale normaliser; the initial parameters of
seeds 800-803 (no assessment or tuning seed), 32 episodes each; stochastic policies (training's
exploration). Check, with acceptance fixed before it ran (`xl.pace.ACCEPT_*`): the stream
`pace_check` (index 172), 128 episodes, the initialisations of seeds 804-807; the gap per leg
pooled within 0.25 pp and in every cell within 1 pp, and no failed episode. A configuration whose
check fails is written with `passed: false`, and the runner refuses it. The record carries the
check's cells, and the runner recomputes the acceptance from them. A run with fewer episodes
(PACE_EPISODES, to test the script) prints and writes no calibration file.

With two upper levels (`three_level`, cycle mandate-sim-08) the hour-level offset is one offset
common to both; the search is otherwise the same. With ELTRA inputs (`eltra`, cycle mandate-sim-09)
`--xl1` names the XL-1 run that holds the encoder (release xl-2026-12-21, archive xl1; the runner's
own loader); the record names the encoder's digest, and the runner refuses any other encoder.

Untrained policies only: nothing is trained, no trained arm is evaluated, and no H-against-F
outcome is computed. Writes `experiments/xl/xl/pace_calibration.json`.
"""
from __future__ import annotations

import argparse
import json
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
from xl import marms as MA  # noqa: E402
from xl import pace as PC  # noqa: E402

E_TOTAL = int(os.environ.get("PACE_EPISODES", 128))  # 128; smaller only to test the script
STREAM, CHECK = "pace_calib", "pace_check"
CONFIGS = {"default": {}, "passive_off": {"shared": {"passive": False}},
           "queue_reset": {"shared": {"queue_reset": True}},
           "split_f": {"f": {"embedding": "split"}},
           "three_level": {"h": {"cadences": [4, 1], "upper_hidden": [64, 64]}},
           "eltra": {"shared": {"inputs": "eltra"}}}
COARSE = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
STEP0, STEP_MIN = 0.25, 1 / 32
# Offsets lie in [-8, 8]: at 8 the expected share of a unit-noise sigmoid is within 1e-3 of 1, so a
# larger offset changes nothing but the logit's distance from where learning can move it.
BOUND = MA.PACE_BOUND


def split(tree, S):
    return jax.tree_util.tree_map(lambda a: a.reshape((S, a.shape[0] // S) + a.shape[1:]), tree)


def flat(tree):
    return jax.tree_util.tree_map(lambda a: a.reshape((-1,) + a.shape[2:]), tree)


def failures(ex) -> int:
    return int(sum(np.asarray(ex[k]).sum() for k in ("bad", "gross", "px")))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--xl1", type=Path, required=True, help="XL-1 run directory (ELTRA encoder)")
    eref, encoder = R.load_eltra_dep(ap.parse_args().xl1)
    sc = R.SCALES["full"]
    rc, pe, be = R.setup(sc)
    norm = R.fit_normalizer(sc, rc, pe)
    S = len(PC.INIT_SEEDS)
    per = E_TOTAL // S
    noise = jax.random.split(jax.random.PRNGKey(7), E_TOTAL).reshape(S, per, -1)
    by_need: dict = {}

    def data_of(cfg):
        need = R.need_of(cfg)
        if need not in by_need:
            by_need[need] = {st: (split(PC.episodes(rc, pe, st, E_TOTAL, norm if need.feats else None,
                                                    None, need,
                                                    eref if need.skb else None), S), noise)
                             for st in (STREAM, CHECK)}
        return by_need[need]
    adv = np.asarray(pe.adv)
    rows = []
    print(__doc__.split("\n\n")[0])
    print(f"calibration: {STREAM}, {E_TOTAL} episodes, initialisations of seeds {PC.INIT_SEEDS}; "
          f"check: {CHECK}, {E_TOTAL} episodes, seeds {PC.CHECK_SEEDS}; stochastic policies\n")
    for name, over in CONFIGS.items():
        t0 = time.perf_counter()
        cfg = MA.cfg_from_dict(dict(over, shared=dict(over.get("shared", {}), init_pace="default")))
        h, f, _ = MA.make_arms(cfg, be.n)
        data, n_up = data_of(cfg), len(cfg.h.cadences)
        fn_h, fn_f = PC.rollout_fn(h, rc, be, pe, False), PC.rollout_fn(f, rc, be, pe, False)

        def reference(st, seeds):
            ep, keys = data[st]
            fh, ex = fn_f(PC.stack(PC.init_params(f, seeds)), ep, keys)
            if failures(ex):
                raise RuntimeError(f"F failed episodes on {st}")
            return PC.cells(flat(fh), adv)

        def evaluate(thetas, st=STREAM, seeds=PC.INIT_SEEDS, c_f=None):
            """Gap of each candidate against F (common episodes and noise)."""
            ep, keys = data[st]
            ps = [p for th in thetas for p in PC.init_params(h, seeds, PC.offsets_of(th, n_up))]
            rep = lambda a: jnp.concatenate([a] * len(thetas))  # noqa: E731
            fh, ex = fn_h(PC.stack(ps), jax.tree_util.tree_map(rep, ep), rep(keys))
            if failures(ex):
                raise RuntimeError(f"H failed episodes on {st}")
            out = []
            for i in range(len(thetas)):
                part = jax.tree_util.tree_map(lambda a: a[i * S:(i + 1) * S], fh)
                c_h = PC.cells(flat(part), adv)
                out.append((PC.gap(c_h, c_f), c_h))
            return out

        c_f = reference(STREAM, PC.INIT_SEEDS)
        coarse = [(b, 0.0, 0.0) for b in COARSE]
        res = evaluate(coarse, c_f=c_f)
        best_i = int(np.argmin([g["objective"] for g, _ in res]))
        theta, (g_best, c_best) = np.array(coarse[best_i]), res[best_i]
        print(f"[{name}] coarse scan of the hour-level offset (slice offsets 0): "
              + ", ".join(f"{b:.1f}: {g['objective']:.3e}" for b, (g, _) in zip(COARSE, res)))
        step, n_eval = STEP0, len(coarse)
        while step >= STEP_MIN:
            cand = []
            for d in range(3):
                if not cfg.shared.passive and d == 2:
                    continue  # the passive offset does nothing without passive orders
                for sgn in (1, -1):
                    t = theta.copy()
                    t[d] += sgn * step
                    if abs(t[d]) <= BOUND:
                        cand.append(t)
            if not cand:
                step /= 2
                continue
            res = evaluate(cand, c_f=c_f)
            n_eval += len(cand)
            j = int(np.argmin([g["objective"] for g, _ in res]))
            if res[j][0]["objective"] < g_best["objective"]:
                theta, (g_best, c_best) = cand[j], res[j]
            else:
                step /= 2
        off = PC.offsets_of(theta, n_up)
        # the check: another stream, other initialisations, acceptance fixed in advance
        c_fk = reference(CHECK, PC.CHECK_SEEDS)
        (g_chk, c_chk), = evaluate([theta], CHECK, PC.CHECK_SEEDS, c_fk)
        (g_chk0, _), = evaluate([np.zeros(3)], CHECK, PC.CHECK_SEEDS, c_fk)
        passed = PC.accepted(g_chk)
        print(f"[{name}] offsets {json.dumps(off)}; objective {g_best['objective']:.3e} after "
              f"{n_eval} candidates")
        print(f"[{name}] {time.perf_counter() - t0:.0f} s", file=sys.stderr)
        print(f"  first hour, all cells, {STREAM}: F market {c_f['all']['mkt']:.4f} passive "
              f"{c_f['all']['pas']:.4f}; H market {c_best['all']['mkt']:.4f} passive "
              f"{c_best['all']['pas']:.4f}")
        print("  cell (deadline h, ADV tercile): weight | F market, passive | H - F market, passive (pp)")
        for c, v in g_best["cells"].items():
            print(f"    {c:7s} {c_f[c]['w']:.3f} | {c_f[c]['mkt']:.4f} {c_f[c]['pas']:.4f} | "
                  f"{100 * v['mkt']:+.3f} {100 * v['pas']:+.3f}")
        print(f"  residual on {STREAM}: largest cell gap {100 * g_best['max_abs_mkt']:.3f} pp (market), "
              f"{100 * g_best['max_abs_pas']:.3f} pp (passive); pooled {100 * g_best['all_mkt']:+.3f}, "
              f"{100 * g_best['all_pas']:+.3f} pp")
        print(f"  check on {CHECK} (seeds {PC.CHECK_SEEDS}): pooled {100 * g_chk['all_mkt']:+.3f}, "
              f"{100 * g_chk['all_pas']:+.3f} pp; largest cell {100 * g_chk['max_abs_mkt']:.3f}, "
              f"{100 * g_chk['max_abs_pas']:.3f} pp (without the offsets: pooled "
              f"{100 * g_chk0['all_mkt']:+.3f}, {100 * g_chk0['all_pas']:+.3f} pp); "
              f"acceptance (pooled 0.25 pp, cell 1 pp): {'PASSED' if passed else 'FAILED'}\n")
        rows.append(dict(key=MA.pace_key(cfg, be.n), name=name, h_offsets=off,
                         stream=STREAM, episodes=E_TOTAL, init_seeds=list(PC.INIT_SEEDS),
                         policies="stochastic", objective=g_best["objective"],
                         residual=dict(max_abs_mkt=g_best["max_abs_mkt"],
                                       max_abs_pas=g_best["max_abs_pas"],
                                       all_mkt=g_best["all_mkt"], all_pas=g_best["all_pas"]),
                         f_first_hour=dict(mkt=c_f["all"]["mkt"], pas=c_f["all"]["pas"]),
                         h_first_hour=dict(mkt=c_best["all"]["mkt"], pas=c_best["all"]["pas"]),
                         check=dict(stream=CHECK, init_seeds=list(PC.CHECK_SEEDS), episodes=E_TOTAL,
                                    all_mkt=g_chk["all_mkt"], all_pas=g_chk["all_pas"],
                                    max_abs_mkt=g_chk["max_abs_mkt"], max_abs_pas=g_chk["max_abs_pas"],
                                    cells=g_chk["cells"], failed_episodes=0,  # (a failure raises)
                                    accept_pooled=PC.ACCEPT_POOLED, accept_cell=PC.ACCEPT_CELL,
                                    passed=bool(passed)),
                         **(dict(encoder=encoder) if cfg.shared.inputs == "eltra" else {})))
    out = dict(note="Matched initial pace of the mandate arms (docs/hrl-search.md, amendment A3): "
                    "H's actor-bias offsets; F's are zero. Written by checks/hrl_pace_calibration.py.",
               calibrations=rows)
    if E_TOTAL != PC.PRODUCTION["episodes"]:
        print(f"{E_TOTAL} episodes: a test of the script, no calibration written")
        return 0
    (XL / "xl" / "pace_calibration.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"written: experiments/xl/xl/pace_calibration.json ({len(rows)} configurations, "
          f"{sum(r['check']['passed'] for r in rows)} passed their check)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
