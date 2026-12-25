#!/usr/bin/env python
"""Power and error of the execution study's whole analysis: gate, family, diverged seeds, correlated
environments, skewed mixtures of seeds (docs/exec-study-protocol.md, sections 7 and 8; plan, section 8).

SIMULATED per-seed values only: no learned arm, no market path, no stream of the study. The p-values and the
step-down procedure are those of xl/exec_analysis.py, applied to many simulated studies at once; on some of them
the whole analysis (`analyse`) runs as well and must give the same rows and rejections.

usage: python tools/exec_power.py          # writes tools/exec_power.txt (CPU, a few minutes)
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402

from xl import exec_analysis as EA  # noqa: E402
from xl import exec_freeze as FZ  # noqa: E402

SZ = json.loads((HERE / "exec_sizing.json").read_text())
SHA = "0" * 64
G, G_SD = SZ["chosen"]["belief"]["gain_pos"], SZ["chosen"]["belief"]["sd_pos"]
IMM, IMM_SD = -SZ["table"]["immediate"]["minus_passive_first"], SZ["table"]["immediate"]["sd_per_set"]
PF = dict(positive=66.47, negative=66.47, default=SZ["table"]["passive_first"]["is_bp"])
ENVS = FZ.ENVS
ROWS = ("uninformative", "hierarchy_better", "flat_better", "no_relevant_difference", "inconclusive")


@dataclass(frozen=True)
class Cell:
    """A simulated truth. D: true means of D (positive, negative, default) without failures. sd: SD of D per
    seed; rho: its correlation between environments. share: F's mean share of the rule's gain. q: chance that a
    fit diverges. miss: chance that an arm misses the signal on a seed (its gain is lost). skew: (p, jump), adds
    jump * (Bernoulli(p) - p), of mean 0, to D of the environments in `skewed`."""

    D: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sd: float = 2.87
    rho: float = 0.5
    share: float = 0.75
    q: float = 0.0
    miss: float = 0.0
    skew: tuple[float, float] = (0.0, 0.0)
    skewed: tuple[str, ...] = ("positive",)
    default: bool = True


def truth(c: Cell) -> dict[str, float]:
    """True E[D] per environment, failures included: they are outcomes of the recipe."""
    k = {"positive": (1 - c.q) * (1 - c.miss), "negative": 1 - c.q, "default": 1 - c.q}
    return {e: k[e] * d for e, d in zip(ENVS, c.D)}


def true_nulls(c: Cell, fr: dict) -> dict[str, bool]:
    t, out = truth(c), {}
    for k, h in fr["analysis"]["nulls"].items():
        if h["env"] == "default" and not c.default:
            continue
        x = t[h["env"]] - (t[h["minus"]] if "minus" in h else 0.0)
        out[k] = abs(x) < 1e-9 if h["kind"] == "superiority" else abs(x) >= h["margin_bp"] - 1e-9
    return out


def draw(c: Cell, reps: int, n: int, rng) -> dict:
    """Gains over passive-first, [reps, n]: the rule's, the immediate rule's, and each arm's per environment,
    a diverged seed with the immediate rule's; and where each arm diverged."""
    size = (reps, n)
    out = dict(rule=G + G_SD * rng.standard_normal(size), immediate=IMM + IMM_SD * rng.standard_normal(size),
               gain={}, diverged={})
    common = rng.standard_normal(size)
    for e, mu in zip(ENVS, c.D):
        noise = c.sd * (np.sqrt(c.rho) * common + np.sqrt(1 - c.rho) * rng.standard_normal(size))
        d = mu + noise
        if e in c.skewed and c.skew[0]:
            d = d + c.skew[1] * ((rng.random(size) < c.skew[0]) - c.skew[0])
        # what the arms share (SD 1), then training noise of SD sd / sqrt(2) in each, independent between them
        f = rng.standard_normal(size) + c.sd / 2 * rng.standard_normal(size) - noise / 2 + (c.share * out["rule"] if e == "positive" else 0.0)
        for a, g in (("H", f + d), ("F", f)):
            if e == "positive" and c.miss:
                g = np.where(rng.random(size) < c.miss, 0.0, g)
            div = rng.random(size) < c.q
            out["gain"][e, a], out["diverged"][e, a] = np.where(div, out["immediate"], g), div
    return out


def decide(x: dict, fr: dict, default: bool = True) -> dict:
    """The analysis on all simulated studies at once: the gate, each null's rejection, the positive row."""
    an, g = fr["analysis"], x["gain"]
    bar = an["assay"]["share"] * x["rule"]
    p = np.stack([EA.p_greater(g["positive", a] - bar) for a in ("H", "F")], -1)
    step1, _ = EA.step_down(p, an["assay"]["divisors"], an["alpha"])
    ok = {e: (x["diverged"][e, "H"] | x["diverged"][e, "F"]).sum(-1) <= an["max_diverged_seeds"] for e in ENVS}
    D = {e: g[e, "H"] - g[e, "F"] for e in ENVS}
    P, names = [], []
    for k, h in an["nulls"].items():
        if h["env"] == "default" and not default:
            continue
        y, use = D[h["env"]], ok[h["env"]]
        if "minus" in h:
            y, use = y - D[h["minus"]], use & ok[h["minus"]]
        P.append(np.where(use, EA.p_two_sided(y) if h["kind"] == "superiority" else
                          EA.p_equivalence(y, h["margin_bp"]), 1.0))
        names.append(k)
    rej, _ = EA.step_down(np.stack(P, -1), an["divisors"]["with_default" if default else "without_default"],
                          an["alpha"])
    gate = step1.any(-1) & ok["positive"]
    r = {k: rej[..., i] & gate for i, k in enumerate(names)}
    m = D["positive"].mean(-1)
    row = np.select([~gate, r["positive_equivalence"], r["positive_superiority"] & (m > 0), r["positive_superiority"]],
                    [0, 3, 1, 2], 4)
    return dict(gate=gate, assay=step1 & ok["positive"][:, None], rejected=r, row=row, mean={e: d.mean(-1) for e, d in D.items()})


def assay_error(c: Cell, r: dict, fr: dict) -> np.ndarray:
    """Whether each study passes an arm whose true gain, failures included, is not above the bar."""
    bad = np.zeros(len(r["gate"]), bool)
    for i, d in enumerate((c.D[0], 0.0)):  # H, F
        gain = (1 - c.q) * (1 - c.miss) * (c.share * G + d) + c.q * IMM
        if gain <= fr["analysis"]["assay"]["share"] * G + 1e-9:
            bad |= r["assay"][:, i]
    return bad


def error(c: Cell, r: dict, fr: dict) -> np.ndarray:
    """Whether each study has a familywise error in Step 2: a true null rejected, or a difference found with the wrong
    sign."""
    t, bad = truth(c), np.zeros(len(r["gate"]), bool)
    for k, null in true_nulls(c, fr).items():
        h = fr["analysis"]["nulls"][k]
        if null:
            bad |= r["rejected"][k]
        elif h["kind"] == "superiority":
            x = t[h["env"]] - (t[h["minus"]] if "minus" in h else 0.0)
            m = r["mean"][h["env"]] - (r["mean"][h["minus"]] if "minus" in h else 0.0)
            bad |= r["rejected"][k] & (np.sign(m) != np.sign(x))
    return bad


# ------------------------------------------------------------------------------------------------
# A per-seed file from simulated values: for the cross-check here, the tests, and the rehearsal of step 9
# ------------------------------------------------------------------------------------------------
def draft(start: str = "common", cuts=(), status: str = "draft") -> dict:
    """A freeze with the current digests and made-up records, for simulated input only."""
    return FZ.build(dict(applies=start, records={"simulated": SHA}),
                    dict(sha256=SHA, usd_per_fit=0.45, cuts_made=list(cuts)), status=status)


def arm_record(is_bp, div, arm: str, env: str) -> dict:
    """A well-formed record around the IS values; the descriptive fields are made up."""
    def v(f):
        return [None if d else float(f(x)) for x, d in zip(is_bp, div)]
    extra = 0.0 if env == "default" else 32.0  # 80 bp on 40 % of the notional
    made = dict(cost_bp=lambda x: x - 0.5 - extra, timing_bp=lambda x: 0.5, surcharge_bp=lambda x: extra,
                expensive_share=lambda x: 0.4, other_signal_is_bp=lambda x: x + 5.0, upper_share_b_above=lambda x: 0.2,
                upper_share_b_below=lambda x: 0.8)
    return dict(is_bp=[float(x) for x in is_bp], diverged=[bool(d) for d in div],
                by_deadline_bp={k: v(lambda x, k=k: x + float(k) / 10) for k in EA.DEADLINES},
                **{k: [0] * len(div) for k in EA.COUNTS}, **{k: v(made[k]) for k in EA.arm_fields(arm, env)})


def tuning_record(fr: dict, arms, no_point=()) -> dict:
    """Made-up tuning results of `arms` [(env, arm)], the same IS everywhere, so the ties decide; those in `no_point`
    have a diverged fit at every point."""
    tu, points, selected = fr["tuning"], [], []
    for e, a in arms:
        for lr in tu["learning_rates"]:
            for h in tu["horizons_h"]:
                bad = (e, a) in no_point
                points += [dict(env=e, arm=a, learning_rate=lr, horizon=h, seed=s, is_bp=None if bad else 60.0,
                                diverged=bad) for s in fr["seeds"]["tune"]]
        if (e, a) not in no_point:
            selected.append(dict(env=e, arm=a, learning_rate=tu["learning_rates"][0], horizon="1.6"))
    return dict(points=points, selected=selected, validation=dict(passive_first=PF["positive"], belief=PF["positive"] - G))


def per_seed(x: dict, i: int, fr: dict, *, default: bool = True, attribution: bool = True) -> dict:
    """Simulated study i of `draw` as a `per_seed.json` (kind `simulated`)."""
    envs = {}
    for e in ENVS if default else ENVS[:2]:
        imm = PF[e] - x["immediate"][i]
        n = len(imm)
        refs = dict(passive_first=np.full(n, PF[e]), twap=np.full(n, PF[e] + 6.7), immediate=imm,
                    belief=PF[e] - (x["rule"][i] if e == "positive" else 0.2),
                    last=np.full(n, PF[e] - (5.8 if e == "positive" else -0.3)), state=np.full(n, PF[e] - 23.0))
        arms = {a: arm_record(np.where(x["diverged"][e, a][i], imm, PF[e] - x["gain"][e, a][i]),
                              x["diverged"][e, a][i], a, e) for a in ("H", "F")}
        envs[e] = dict(seeds=fr["seeds"]["confirmation"], arms=arms, references={
            r: [float(v) for v in np.broadcast_to(refs[r], n)] for r in fr["references"][e]})
    at = None
    if attribution:
        k = len(fr["seeds"]["attribution"])
        base = {a: np.asarray(envs["positive"]["arms"][a]["is_bp"][:k]) for a in ("H", "F")}
        at = dict(seeds=fr["seeds"]["attribution"], arms={
            a: arm_record(base[EA.BASE[a]] + np.linspace(0, 2, k), [False] * k, a, "positive")
            for a in fr["arms"]["attribution"]})
    tuned = [("positive", a) for a in (fr["tuning"]["tuned"]["positive"] if attribution else ("H", "F"))]
    tuned += [("default", a) for a in ("H", "F")] if default else []
    ps = dict(schema=EA.SCHEMA, kind="simulated", freeze_sha256=SHA, selection_sha256=SHA, stop=None,
              jobs=dict(C1="complete", C2="complete", C3="complete" if default else "cut",
                        C4="complete" if attribution else "cut"),
              dropped_arms=[], environments=envs, attribution=at, tuning=tuning_record(fr, tuned))
    ps["opening"] = dict(row_id="simulated", jobs=[j for j, v in ps["jobs"].items() if v == "complete"])
    return json.loads(json.dumps(ps))


def cross_check(c: Cell, fr: dict, rng, k: int) -> int:
    """`analyse` on k simulated studies against `decide`: same gate, rejections and row."""
    x = draw(c, k, len(fr["seeds"]["confirmation"]), rng)
    r = decide(x, fr, c.default)
    for i in range(k):
        res = EA.analyse(per_seed(x, i, fr, default=c.default, attribution=c.default), fr)
        assert res["verdict"]["positive"]["row"] == ROWS[r["row"][i]], (c, i)
        assert (res["family"] is not None) == r["gate"][i], (c, i)
        if res["family"]:
            got = {n: h["rejected"] for n, h in res["family"]["nulls"].items()}
            assert got == {n: bool(v[i]) for n, v in r["rejected"].items()}, (c, i, got)
    return k


def main() -> int:
    fr, rng, reps = draft(), np.random.default_rng(20261225), 20000
    n = len(fr["seeds"]["confirmation"])
    out: list[str] = []

    def say(s=""):
        out.append(s)
        print(s, flush=True)

    def run(c):
        r = decide(draw(c, reps, n, rng), fr, c.default)
        return r, float(error(c, r, fr).mean()), float(assay_error(c, r, fr).mean())

    say("EXECUTION STUDY: power and error of the whole analysis. SIMULATED VALUES ONLY, NOT A RESULT.")
    say(f"{reps} studies of {n} seeds per line; Monte Carlo SE at most {0.5 / reps ** 0.5:.4f}, at 0.05 "
        f"{(0.05 * 0.95 / reps) ** 0.5:.4f}. Normal differences unless stated.")
    say(f"Rule's gain {G:.2f} bp (SD {G_SD:.2f} per seed), immediate rule {IMM:.2f} bp (tools/exec_sizing.json); D = "
        "(positive, negative, default), bp.")
    say("Error (Step 2): a true null of the family rejected, or a difference found with the wrong sign. Assay error: an arm")
    say("passes whose true gain is not above the bar. Each step has its own familywise level of 0.05.")

    say()
    say("1. FAMILYWISE ERROR at the corners, normal differences, gate open (both arms far above the bar)")
    m, h = FZ.MRE, FZ.MRE / 2
    corners = {"D = 0 everywhere": [(0, 0, 0)],
               "each D at 0 or a margin": [(a, b, d) for a in (0, m, -m) for b in (h, -h) for d in (0, m)],
               "D+ = D-, not 0; D0 at 0 or its margin": [(a, a, d) for a in (h, m, -m, 6.0) for d in (0, m)],
               "mixtures: some differences 0, some large": [(0, 6.0, 0), (6.0, 0, 0), (0, 0, 6.0), (6.0, 6.0, m)]}
    for fam in (True, False):
        for name, Ds in corners.items():
            res = [(run(Cell(D=tuple(map(float, D)), sd=sd, rho=rho, default=fam, share=1.5))[1], D, sd, rho)
                   for D in Ds for sd in (0.5, 1.5, 2.87, 5.0) for rho in (0.0, 0.9)]
            w = max(res)
            say(f"   {'six nulls ' if fam else 'four nulls'}  {name:42s} {len(res):3d} cells, largest {w[0]:.4f} at "
                f"D = {w[1]}, SD {w[2]}, rho {w[3]}")

    say()
    say("2. THE GATE: chance that the assay passes, D = 0, by the arms' true share of the rule's gain")
    for sd in (1.5, 2.87, 5.0):
        say(f"   SD {sd:4.2f}  " + "  ".join(
            f"{s:.0%}: {run(Cell(share=s, sd=sd))[0]['gate'].mean():.3f}" for s in (0.4, 0.5, 0.6, 0.7, 0.75, 0.9)))

    head = "gate  H better  F better  no rel.diff  inconcl.  contrast  neg.equiv  def.equiv    error  assay err."

    def line(lab, c):
        r, err, a_err = run(c)
        row = [float((r["row"] == i).mean()) for i in range(1, 5)]
        rj = r["rejected"]
        say(f"   {lab:46s}{r['gate'].mean():6.3f}{row[0]:9.3f}{row[1]:10.3f}{row[2]:12.3f}{row[3]:11.3f}"
            f"{rj['contrast'].mean():10.3f}{rj['negative_equivalence'].mean():10.3f}"
            + (f"{rj['default_equivalence'].mean():11.3f}" if c.default else f"{'-':>11s}") + f"{err:9.3f}{a_err:12.3f}")

    say()
    say("3. OUTCOMES of the whole procedure. F at 75 % of the rule's gain, rho 0.5, no failures")
    say("   " + " " * 46 + head)
    for D in ((m, 0, 0), (-m, 0, 0), (2 * m, 0, 0), (0, 0, 0), (h, 0, 0), (m, m, m)):
        for sd in (1.5, 2.0, 2.87, 4.0, 5.0):
            line(f"D = ({D[0]:+.2f}, {D[1]:+.2f}, {D[2]:+.2f}), SD {sd:.2f}", Cell(D=tuple(map(float, D)), sd=sd))
    say("   by the correlation between environments:")
    for rho in (0.0, 0.9):
        for D in ((m, 0, 0), (0, 0, 0)):
            line(f"D = ({D[0]:+.2f}, 0, 0), SD 2.87, rho {rho}", Cell(D=tuple(map(float, D)), rho=rho))
    say("   without the default market (four nulls):")
    for D in ((m, 0, 0), (0, 0, 0)):
        line(f"D = ({D[0]:+.2f}, 0, -), SD 2.87", Cell(D=tuple(map(float, D)), default=False))

    say()
    say("4. DIVERGED SEEDS: each fit diverges with chance q and gets the immediate rule's IS; more than two seeds of")
    say("   an environment with a diverged H or F make it uninformative. SD 2.87 before failures")
    say("   " + " " * 46 + head)
    for q in (0.01, 0.02, 0.05, 0.1):
        for D in ((m, 0, 0), (0, 0, 0)):
            line(f"q {q:.2f}, D = ({D[0]:+.2f}, 0, 0)", Cell(D=tuple(map(float, D)), q=q))

    say()
    say("5. SKEWED MIXTURES OF SEEDS. The t-test's level is not guaranteed here (protocol, Section 8)")
    say("   a. an arm misses the signal on a seed with the same chance for H and F (positive control), SD 1.5")
    say("   " + " " * 46 + head)
    for p in (0.05, 0.1, 0.2, 0.5):
        line(f"miss {p:.2f}, D = 0", Cell(miss=p, sd=1.5))
    say("   b. a share p of the seeds differs by 10 bp from the rest, true mean as given, SD 1")
    say("   " + " " * 46 + head)
    for where in (("positive",), ENVS):
        for p in (0.05, 0.1, 0.2, 0.5):
            for D in ((0.0, 0.0, 0.0), (m, h, m)):
                line(f"p {p:.2f} in {'all three' if len(where) == 3 else 'positive'}, D = ({D[0]:.2f}, {D[1]:.2f}, "
                     f"{D[2]:.2f})", Cell(D=D, sd=1.0, skew=(p, 10.0), skewed=where, share=1.0))

    say()
    cells = [Cell(D=D, sd=sd, q=q, default=f, share=s) for D in ((0.0, 0.0, 0.0), (m, 0.0, 0.0), (-m, h, m))
             for sd, q, s in ((1.5, 0.0, 0.75), (2.87, 0.05, 0.6)) for f in (True, False)]
    k = sum(cross_check(c, fr, rng, 25) for c in cells)
    say(f"6. CROSS-CHECK: the study's own analysis on {k} of the simulated studies gives the same gate, rejections and row.")
    (HERE / "exec_power.txt").write_text("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
