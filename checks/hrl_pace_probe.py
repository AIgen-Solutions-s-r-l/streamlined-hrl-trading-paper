#!/usr/bin/env python
"""Initial pace of the HRL search's mandate arms, before and after matched initialisation (A3)
and under the common reference pace (A5): the probe of docs/hrl-search-review-impl-3.md, finding 5,
and the check of the calibrations (docs/hrl-search.md, amendments A3 and A5;
checks/hrl_pace_calibration.py, checks/hrl_pace_common.py).

    cd experiments/xl && uv run python ../../checks/hrl_pace_probe.py > ../../checks/hrl_pace_probe.out

Untrained policies and fixed rules only: nothing is trained, and no trained arm is evaluated.
Three path sets of preset m (168 hours, base condition, the runner's full-scale normaliser):
the review's 16 weeks (`PRNGKey(31003)` split 16, to reproduce its table), and 128 episodes each of
`pace_calib` (the calibration's stream) and `pace_check` (a second stream, used for nothing else).

Per row: the notional-weighted share of each directive's parents filled after its first slice and
after its first hour (one minus the remaining fraction, as in the review), the first hour's
market and passive fills, and the pooled IS and its cost part (bp of arrival notional; the fixed
rows and the untrained arms are diagnostics, not results). Deterministic rows use seed 0's
initialisation; stochastic rows average the exploration noise over the initialisations of seeds
800-803 (`xl.pace.INIT_SEEDS`; one seed, 800, on the review's 16 weeks). The common rows (A5) give
both arms their committed offsets against the reference rule, which is the fixed row "Fixed F
shares both 1 - 0.5^(1/24)"; that calibration did not pass its predeclared checks, and its rows are
given for the record. The last block gives the matched calibration's residual gap by
deadline and ADV tercile on `pace_check`, and the common calibration's against the reference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "xl"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import run_mandate as R  # noqa: E402
from xl import campaign as C  # noqa: E402
from xl import marms as MA  # noqa: E402
from xl import mtask as T  # noqa: E402
from xl import pace as PC  # noqa: E402
from xl.market import Need  # noqa: E402

N_EPS = 128
C24 = 1.0 - 0.5 ** (1 / 24)
FIXED = {"Fixed H shares 1/2, 1/2, 1/2": (0.5, 0.5, 0.5), "Fixed F shares 1/2, 1/2": (1.0, 0.5, 0.5),
         "Fixed F shares 1/4, 1/6": (1.0, 0.25, 1 / 6), "Fixed F shares both 1 - 0.5^(1/24)": (1.0, C24, C24)}


def fixed_policy(hour, m, p):
    return T.Policy(lambda n: (), lambda pc, mh, k: (jnp.full_like(mh.rem, hour), pc, None),
                    lambda pc, ms, k: (jnp.full_like(ms.rem, m), jnp.full_like(ms.rem, p), pc, None),
                    override=True)


def row(fh, ex) -> dict:
    """Pooled first-slice and first-hour fill shares, first-hour legs, IS and cost."""
    q = np.asarray(fh["q"], np.float64)
    B = np.asarray(fh["B"], np.float64)
    w = q * B
    m = q > 0
    rem0, rem11 = (np.asarray(ex[k], np.float64) for k in ("rem0", "rem11"))
    S, cost, den = (np.asarray(ex[k], np.float64) for k in ("S", "cost", "notional"))
    return dict(slice1=1 - (rem0 * w)[m].sum() / w[m].sum(), hour1=1 - (rem11 * w)[m].sum() / w[m].sum(),
                mkt=(np.asarray(fh["mkt"], np.float64) * B)[m].sum() / w[m].sum(),
                pas=(np.asarray(fh["pas"], np.float64) * B)[m].sum() / w[m].sum(),
                is_bp=1e4 * S.sum() / den.sum(), cost_bp=1e4 * cost.sum() / den.sum(),
                bad=int(np.asarray(ex["bad"]).sum()), gross=int(np.asarray(ex["gross"]).sum()),
                px=int(np.asarray(ex["px"]).sum()))


def fixed_rows(rc, be, pe, ep):
    @jax.jit
    def _fixed(hour, m, p, ep):
        return _go(fixed_policy(hour, m, p), ep)

    def _go(pol, ep):
        def one(e):
            out = T.run_episode(pol, e, jax.random.PRNGKey(5), be, pe)[0]
            pp = out.parents
            return PC.first_hour(out), dict(S=pp.S, cost=pp.cost, notional=jnp.abs(pp.q) * pp.B,
                                            rem0=out.steps.rem_frac[::24, 0],
                                            rem11=out.steps.rem_frac[::24, -1], bad=out.bad,
                                            gross=out.gross_bound, px=out.px_bad)
        return jax.vmap(one)(ep)
    out = {name: row(*_fixed(*map(jnp.float32, v), ep)) for name, v in FIXED.items()}
    out["TWAP to the deadline (control)"] = row(*jax.jit(lambda e: _go(T.control("twap"), e))(ep))
    return out


def flat(tree):
    return jax.tree_util.tree_map(lambda a: a.reshape((-1,) + a.shape[2:]), tree)


def main() -> int:
    sc = R.SCALES["full"]
    rc, pe, be = R.setup(sc)
    norm = R.fit_normalizer(sc, rc, pe)
    cfg = MA.cfg_from_dict(dict(shared=dict(init_pace="default")))
    h, f, _ = MA.make_arms(cfg, be.n)
    off = MA.pace_offsets(MA.ArmsCfg(), be.n)
    # the common calibration's record (A5); read directly, since the runner refuses a calibration
    # that did not pass its predeclared checks
    crow = next(r for r in json.loads(MA.PACE_COMMON_FILE.read_text())["calibrations"]
                if r["key"] == MA.pace_key(MA.ArmsCfg(), be.n))
    com = dict(H=crow["reported_h_offsets"], F=crow["f_offsets"], rung=crow["reported_rung"])
    print(__doc__.split("\n\n")[0])
    print(f"\nmatched offsets of H (xl/pace_calibration.json, default configuration): {off}")
    print(f"common offsets (xl/pace_common.json, default configuration): H {com['H']}, F {com['F']}, "
          f"upper offset {com['rung']:+.0f}; "
          + ("passed its predeclared checks" if crow["passed"] else
             "DID NOT PASS its predeclared checks (the runner refuses it): the common rows below "
             "are its reported offsets, for the record") + "\n")
    sets = {"review's 16 weeks (PRNGKey(31003))":
            C.market(rc, pe, jax.random.split(jax.random.PRNGKey(31003), 16), jnp.zeros((16, 4)),
                     Need(feats=True), None, norm)}
    for st in PC.STREAMS:
        sets[f"{st} ({N_EPS} episodes)"] = PC.episodes(rc, pe, st, N_EPS, norm)
    adv = np.asarray(pe.adv)
    for name, ep in sets.items():
        E = ep.key.shape[0]
        S = len(PC.INIT_SEEDS) if E % len(PC.INIT_SEEDS) == 0 and E >= 32 else 1
        rows = {}
        for lab, arm, o in (("Initialized H", h, None), ("Initialized F", f, None),
                            ("Initialized H, matched", h, off), ("Initialized H, common", h, com["H"]),
                            ("Initialized F, common", f, com["F"])):
            ep1 = jax.tree_util.tree_map(lambda a: a[None], ep)
            fh, ex = PC.rollout_fn(arm, rc, be, pe, True)(PC.stack(PC.init_params(arm, (0,), o)), ep1,
                                                          jax.random.split(jax.random.PRNGKey(5), E)[None])
            rows[lab + " (deterministic)"] = row(flat(fh), flat(ex))
            epS = jax.tree_util.tree_map(lambda a: a.reshape((S, E // S) + a.shape[1:]), ep)
            keys = jax.random.split(jax.random.PRNGKey(7), E).reshape(S, E // S, -1)
            fh, ex = PC.rollout_fn(arm, rc, be, pe, False)(
                PC.stack(PC.init_params(arm, PC.INIT_SEEDS[:S], o)), epS, keys)
            rows[lab + " (stochastic)"] = row(flat(fh), flat(ex))
            if lab == "Initialized F":
                cf = PC.cells(flat(fh), adv)
            if lab == "Initialized H, matched":
                ch = PC.cells(flat(fh), adv)
            if lab == "Initialized H":
                ch0 = PC.cells(flat(fh), adv)
            if lab == "Initialized H, common":
                chc = PC.cells(flat(fh), adv)
            if lab == "Initialized F, common":
                cfc = PC.cells(flat(fh), adv)
        rows.update(fixed_rows(rc, be, pe, ep))
        print(f"## {name}\n")
        print("| Policy | First slice filled | First hour filled | first hour market | first hour passive "
              "| IS (bp) | Cost (bp) | failed episodes |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in rows.items():
            print(f"| {k} | {100 * v['slice1']:.2f}% | {100 * v['hour1']:.2f}% | {100 * v['mkt']:.2f}% | "
                  f"{100 * v['pas']:.2f}% | {v['is_bp']:.3f} | {v['cost_bp']:.3f} | "
                  f"{v['bad'] + v['gross'] + v['px']} |")
        g0, g1 = PC.gap(ch0, cf), PC.gap(ch, cf)
        print(f"\nStochastic first-hour gap H - F (pp), pooled: default market {100 * g0['all_mkt']:+.3f}, "
              f"passive {100 * g0['all_pas']:+.3f}; matched market {100 * g1['all_mkt']:+.3f}, "
              f"passive {100 * g1['all_pas']:+.3f}. Largest cell gap: default "
              f"{100 * max(g0['max_abs_mkt'], g0['max_abs_pas']):.3f}, matched "
              f"{100 * max(g1['max_abs_mkt'], g1['max_abs_pas']):.3f} pp.")
        d0 = rows["Initialized F (deterministic)"]["is_bp"] - rows["Initialized H (deterministic)"]["is_bp"]
        d1 = rows["Initialized F (deterministic)"]["is_bp"] - rows["Initialized H, matched (deterministic)"]["is_bp"]
        s0 = rows["Initialized F (stochastic)"]["is_bp"] - rows["Initialized H (stochastic)"]["is_bp"]
        s1 = rows["Initialized F (stochastic)"]["is_bp"] - rows["Initialized H, matched (stochastic)"]["is_bp"]
        print(f"IS(F) - IS(H) of the untrained policies: deterministic {d0:+.3f} bp before, {d1:+.3f} after; "
              f"stochastic {s0:+.3f} before, {s1:+.3f} after.")
        dc = rows["Initialized F, common (deterministic)"]["is_bp"] - rows["Initialized H, common (deterministic)"]["is_bp"]
        sc_ = rows["Initialized F, common (stochastic)"]["is_bp"] - rows["Initialized H, common (stochastic)"]["is_bp"]
        ref_fh, _ = jax.jit(lambda e: PC.reference_fn(rc, be, pe)(e, jax.random.split(jax.random.PRNGKey(5), E)))(ep)
        cr = PC.cells(ref_fh, adv)
        gc, gfc, ghf = PC.gap(chc, cr), PC.gap(cfc, cr), PC.gap(chc, cfc)
        print(f"Common reference pace (A5): IS(F) - IS(H) deterministic {dc:+.3f} bp, stochastic {sc_:+.3f} bp "
              f"(reference rule {rows['Fixed F shares both 1 - 0.5^(1/24)']['is_bp']:.3f} bp). Stochastic "
              f"first-hour gap, pooled market / passive (pp): F - reference {100 * gfc['all_mkt']:+.3f} / "
              f"{100 * gfc['all_pas']:+.3f}, H - reference {100 * gc['all_mkt']:+.3f} / {100 * gc['all_pas']:+.3f}, "
              f"H - F {100 * ghf['all_mkt']:+.3f} / {100 * ghf['all_pas']:+.3f}; largest cell gap H - F "
              f"{100 * max(ghf['max_abs_mkt'], ghf['max_abs_pas']):.3f} pp.\n")
        if name.startswith("pace_check"):
            print("Matched residual by cell on pace_check (stochastic; H - F, pp): deadline h, ADV tercile")
            for c, v in g1["cells"].items():
                print(f"    {c:7s} weight {cf[c]['w']:.3f}  market {100 * v['mkt']:+.3f}  passive {100 * v['pas']:+.3f}")
            print()
            print("Common residual by cell on pace_check (stochastic, pp): F - reference, H - reference, H - F; "
                  "deadline h, ADV tercile")
            for c in gc["cells"]:
                a, b, d = gfc["cells"][c], gc["cells"][c], ghf["cells"][c]
                print(f"    {c:7s} weight {cr[c]['w']:.3f}  F {100 * a['mkt']:+.3f} {100 * a['pas']:+.3f}  "
                      f"H {100 * b['mkt']:+.3f} {100 * b['pas']:+.3f}  H - F {100 * d['mkt']:+.3f} {100 * d['pas']:+.3f}")
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
