"""Analysis and decision table of the execution study (docs/exec-study-protocol.md, sections 6, 7 and 9).

Input: `per_seed.json`, written by the merge (schema: docs/exec-study-plan.md, section 8), and `freeze.json`,
the only source of seeds, levels, margins and divisors. The command line takes the two paths and nothing else.

    python -m xl.exec_analysis PER_SEED FREEZE OUT_DIR     # writes analysis.json, report.md, per_seed.svg

`D = IS(F) - IS(H)` per seed, in bp: positive means that the hierarchy is cheaper. The unit is the seed.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from . import exec_freeze as FZ
from . import exec_streams as XS

SCHEMA = 1
KINDS = ("confirmation", "simulated", "smoke")  # a smoke file is refused: it holds trained arms at smoke scale
STOPS = ("futility", "no_eligible_point", "not_paid")
JOB_ENV = {"C1": "positive", "C2": "negative", "C3": "default"}
JOB_STATES = {"C1": ("complete", "incomplete"), "C2": ("complete", "incomplete"),
              "C3": ("complete", "incomplete", "cut", "no_eligible_point"), "C4": ("complete", "incomplete", "cut")}
PARTS = ("cost_bp", "timing_bp", "surcharge_bp")
DEADLINES = ("2", "6", "12", "24")
COUNTS = ("infrastructure_retries", "bad_price_episodes", "gross_cap_episodes")
SHARES = ("expensive_share", "upper_share_b_above", "upper_share_b_below")
PART_TOL, SAME_TOL = 1e-3, 1e-2  # bp


class PerSeedError(ValueError):
    """The per-seed file is not what the study's analysis may read."""


# ------------------------------------------------------------------------------------------------
# Tests. Arrays [..., seeds]; tools/exec_power.py calls the same functions on many simulated studies.
# ------------------------------------------------------------------------------------------------
def _mean_se(x):
    x = np.asarray(x, float)
    if not np.isfinite(x).all():
        raise ValueError("non-finite values in a test")
    m, sd = x.mean(-1), x.std(-1, ddof=1)
    return m, sd / math.sqrt(x.shape[-1]), x.shape[-1] - 1


def _flat(m, se):
    return se <= 1e-12 * np.maximum(1.0, np.abs(m))


def _p(value, m, se, df, sides: int = 1):
    """p-value of `value(m) / se`. Where the seeds do not differ the t-test is undefined and p = 1: such a null
    is never rejected (the protocol does not name the case)."""
    flat = _flat(m, se)
    return np.where(flat, 1.0, sides * stats.t.sf(value / np.where(flat, 1.0, se), df))


def p_two_sided(x):
    """H0: mean = 0."""
    m, se, df = _mean_se(x)
    return _p(np.abs(m), m, se, df, 2)


def p_greater(x):
    """H0: mean <= 0."""
    m, se, df = _mean_se(x)
    return _p(m, m, se, df)


def p_equivalence(x, margin: float):
    """H0: |mean| >= margin. The larger of the two one-sided p-values."""
    m, se, df = _mean_se(x)
    return _p(margin - np.abs(m), m, se, df)


def step_down(p, divisors, alpha: float):
    """Holm's procedure with the given divisors, over the last axis. Returns (rejected, the level at which
    each hypothesis was decided: its own step's, or that of the step where the procedure stopped)."""
    p = np.asarray(p, float)
    if p.shape[-1] != len(divisors):
        raise ValueError(f"{p.shape[-1]} p-values for {len(divisors)} divisors")
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("p-values must lie in [0, 1]")
    levels = alpha / np.asarray(divisors, float)
    order = np.argsort(p, -1, kind="stable")
    ok = np.logical_and.accumulate(np.take_along_axis(p, order, -1) < levels, -1)
    stop = np.minimum(ok.sum(-1, keepdims=True), len(divisors) - 1)
    decided = np.where(ok, levels, levels[stop])
    rejected, at = np.zeros(p.shape, bool), np.zeros(p.shape)
    np.put_along_axis(rejected, order, ok, -1)
    np.put_along_axis(at, order, decided, -1)
    return rejected, at


def interval(x, level: float = 0.95) -> dict:
    """Mean, SD and t-interval of the per-seed values; no spread is not an error here."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return dict(n=n, mean=float(x.mean()) if n else None, sd=None, low=None, high=None, level=level)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    h = float(stats.t.ppf((1 + level) / 2, n - 1)) * sd / math.sqrt(n)
    return dict(n=n, mean=m, sd=sd, low=m - h, high=m + h, level=level)


# ------------------------------------------------------------------------------------------------
# Input
# ------------------------------------------------------------------------------------------------
def _need(ok, what: str) -> None:
    if not ok:
        raise PerSeedError(what)


def _keys(d, want, what: str) -> None:
    _need(isinstance(d, dict), f"{what}: not an object")
    _need(set(d) == set(want), f"{what}: missing {sorted(set(want) - set(d))}, unknown {sorted(set(d) - set(want))}")


def _numbers(v, n: int, what: str, null=None) -> None:
    """n finite numbers; None exactly where `null` is set."""
    _need(isinstance(v, list) and len(v) == n, f"{what}: needs {n} values, one per seed")
    for i, x in enumerate(v):
        if null is not None and null[i]:
            _need(x is None, f"{what}[{i}]: a diverged seed has no policy, so null")
        else:
            _need(type(x) in (int, float) and math.isfinite(x), f"{what}[{i}]: not a finite number: {x!r}")


def _counts(v, n: int, what: str) -> None:
    _need(isinstance(v, list) and len(v) == n and all(type(x) is int and x >= 0 for x in v),
          f"{what}: needs {n} counts")


def arm_fields(arm: str, env: str) -> tuple[str, ...]:
    """The numeric fields of an arm's record that are null for a diverged seed."""
    f = PARTS
    if env != "default":
        f += ("expensive_share",)
    if env == "positive" and arm in ("H", "F"):
        f += ("other_signal_is_bp",)
    if env == "positive" and arm == "H":
        f += ("upper_share_b_above", "upper_share_b_below")
    return f


def _arm(rec, arm: str, env: str, n: int, immediate, kappa: float, what: str) -> None:
    fields = arm_fields(arm, env)
    _keys(rec, ("is_bp", "diverged", "by_deadline_bp", *COUNTS, *fields), what)
    div = rec["diverged"]
    _need(isinstance(div, list) and len(div) == n and all(type(x) is bool for x in div), f"{what}.diverged: {n} bools")
    _numbers(rec["is_bp"], n, f"{what}.is_bp")
    for k in fields:
        _numbers(rec[k], n, f"{what}.{k}", div)
    for k in COUNTS:
        _counts(rec[k], n, f"{what}.{k}")
    _keys(rec["by_deadline_bp"], DEADLINES, f"{what}.by_deadline_bp")
    for k in DEADLINES:
        _numbers(rec["by_deadline_bp"][k], n, f"{what}.by_deadline_bp.{k}", div)
    for i in range(n):
        if div[i]:
            _need(rec["is_bp"][i] == immediate[i], f"{what}.is_bp[{i}]: a diverged seed must carry the immediate "
                                                   "rule's IS on the same set")
        else:
            _need(abs(sum(rec[k][i] for k in PARTS) - rec["is_bp"][i]) <= PART_TOL,
                  f"{what}[{i}]: the parts do not add up to the IS")
            _need(all(0 <= rec[k][i] <= 1 for k in fields if k in SHARES), f"{what}[{i}]: a share outside [0, 1]")
            want = kappa * rec["expensive_share"][i] if kappa else 0.0
            _need(abs(rec["surcharge_bp"][i] - want) <= SAME_TOL,
                  f"{what}[{i}]: the surcharge is not kappa times the share executed in expensive hours")


def horizons(fr: dict) -> list[str]:
    """The horizon grid's labels, shortest first."""
    h = fr["tuning"]["horizons_h"]
    return sorted(h, key=h.get)


def best_point(cell: dict, fr: dict) -> tuple | None:
    """Section 4.2's rule on one arm's fits {(rate, horizon, seed): validation IS, None if diverged}: the lowest
    mean over the tuning seeds; ties to the smaller rate, then the shorter horizon; None without a point."""
    best = None
    for lr in sorted(fr["tuning"]["learning_rates"]):
        for h in horizons(fr):
            v = [cell[lr, h, s] for s in fr["seeds"]["tune"]]
            if None not in v and (best is None or math.fsum(v) / len(v) < best[0]):
                best = (math.fsum(v) / len(v), lr, h)
    return best


def _tuning(t, fr: dict, ps: dict) -> None:
    _keys(t, ("points", "selected", "validation"), "tuning")
    _need(isinstance(t["points"], list) and isinstance(t["selected"], list), "tuning: two lists")
    tu, seeds = fr["tuning"], fr["seeds"]["tune"]
    grid = {(lr, h, s) for lr in tu["learning_rates"] for h in tu["horizons_h"] for s in seeds}
    seen: dict = {}
    for p in t["points"]:
        _keys(p, ("env", "arm", "learning_rate", "horizon", "seed", "is_bp", "diverged"), "tuning point")
        _need(p["arm"] in tu["tuned"].get(p["env"], ()), f"tuning: {p['arm']} is not tuned on {p['env']}")
        _need(type(p["diverged"]) is bool, "tuning: diverged is a bool")
        _numbers([p["is_bp"]], 1, "tuning is_bp", [p["diverged"]])
        cell = seen.setdefault((p["env"], p["arm"]), {})
        key = (p["learning_rate"], p["horizon"], p["seed"])
        _need(key in grid and key not in cell, f"tuning: {key} is not a grid point, or is there twice")
        cell[key] = p["is_bp"]
    _need(all(set(c) == grid for c in seen.values()), "tuning: an arm's grid is incomplete")
    best = {k: b for k, c in seen.items() if (b := best_point(c, fr))}
    sel = {}
    for s in t["selected"]:
        _keys(s, ("env", "arm", "learning_rate", "horizon"), "tuning selection")
        k = (s["env"], s["arm"])
        _need(k not in sel, f"tuning: {k} is selected twice")
        sel[k] = (s["learning_rate"], s["horizon"])
    _need(sel == {k: b[1:] for k, b in best.items()}, "tuning: the selected points are not those of Section 4.2's rule")
    main = {("positive", a) for a in fr["arms"]["primary"]}
    if ps["stop"] == "not_paid" and not main & set(seen):  # the budget ended the study before E1a
        _need(not seen and t["validation"] is None, "tuning: other arms are tuned after H and F on the positive control")
        return
    _need(main <= set(seen), "tuning: H and F on the positive control are missing")
    if ps["stop"] == "no_eligible_point" or not main <= set(sel):
        _need(ps["stop"] == "no_eligible_point" and not main <= set(sel),
              "the stop no_eligible_point holds exactly when H or F has no point on the positive control")
    else:  # the futility check, right after E1a
        c = fr["analysis"]["assay"]
        _keys(t["validation"], (c["against"], c["rule"]), "tuning.validation")
        _numbers(list(t["validation"].values()), 2, "tuning.validation")
        pf = t["validation"][c["against"]]
        bar = tu["futility_share"] * (pf - t["validation"][c["rule"]])
        futile = all(pf - best[k][0] < bar for k in main)
        _need(futile == (ps["stop"] == "futility"), f"the futility check gives {futile}, the stop is {ps['stop']!r}")
    dflt = {("default", a) for a in fr["arms"]["primary"]}
    if ps["jobs"]["C3"] == "no_eligible_point":
        _need(dflt <= set(seen) and not dflt <= set(sel), "C3 no_eligible_point, but H and F have selected points")
    elif ps["jobs"]["C3"] in ("complete", "incomplete"):
        _need(dflt <= set(sel), "C3 was opened without a selected point of H and F on the default market")
    if ps["jobs"]["C4"] in ("complete", "incomplete"):
        lost = {a for a in fr["arms"]["attribution"] if ("positive", a) in set(seen) - set(sel)}
        _need(set(ps["dropped_arms"]) == lost, f"dropped_arms: without an eligible point are {sorted(lost)}")
        _need({("positive", a) for a in tu["tuned"]["positive"]} <= set(seen), "tuning: C4 was opened without E1b")


def validate(ps: dict, fr: dict) -> None:
    """Refuse a file that is not complete, finite and consistent with the freeze."""
    FZ.check(fr)
    _keys(ps, ("schema", "kind", "freeze_sha256", "selection_sha256", "stop", "jobs", "dropped_arms", "environments",
               "attribution", "tuning", "opening"), "per_seed")
    _need(ps["schema"] == SCHEMA, f"schema {ps['schema']!r}")
    _need(ps["kind"] in KINDS, f"kind {ps['kind']!r}")
    if ps["kind"] == "smoke":
        raise PermissionError("a smoke run compares no trained arms: its per-seed file is not analysed")
    if ps["kind"] == "confirmation" and fr["status"] != "frozen":
        raise PermissionError("a confirmation is analysed with a frozen freeze.json only")
    jobs, stop, envs = ps["jobs"], ps["stop"], ps["environments"]
    _keys(jobs, JOB_STATES, "jobs")
    _need(stop is None or stop in STOPS, f"stop {stop!r}")
    _need(isinstance(ps["dropped_arms"], list) and len(set(ps["dropped_arms"])) == len(ps["dropped_arms"])
          and set(ps["dropped_arms"]) <= set(fr["arms"]["attribution"]) - set(fr["tuning"]["takes_point_of"]),
          "dropped_arms: only a tuned attribution arm can be dropped")
    if stop is not None:
        _need(set(jobs.values()) == {"not_opened"} and envs == {} and ps["attribution"] is ps["opening"] is None,
              "a study that stopped before the opening has no confirmation data, and its jobs are 'not_opened'")
        _tuning(ps["tuning"], fr, ps)
        return
    for j, states in JOB_STATES.items():
        _need(jobs[j] in states, f"jobs.{j}: {jobs[j]!r}, must be one of {states}")
        _need(j not in fr["plan"]["cuts_made"] or jobs[j] == "cut", f"jobs.{j}: the freeze has it cut")
    _keys(ps["opening"], ("row_id", "jobs"), "opening")
    _need(ps["opening"]["jobs"] == [j for j in JOB_STATES if jobs[j] in ("complete", "incomplete")],
          "a job is complete or incomplete exactly when the opening row has it: nothing is cut after the opening")
    cuts = [c[0] for c in fr["budget"]["cuts"]]
    if "cut" in (jobs[c] for c in cuts[1:]):
        _need(jobs[cuts[0]] == "cut", f"the cuts are made in the order {cuts}")
    _need(set(envs) == {e for j, e in JOB_ENV.items() if jobs[j] == "complete"},
          f"environments {sorted(envs)} are not those of the complete jobs")
    seeds, hf = fr["seeds"]["confirmation"], fr["arms"]["primary"]
    for e, d in envs.items():
        _keys(d, ("seeds", "arms", "references"), e)
        _need(d["seeds"] == seeds, f"{e}: the seeds are not the {len(seeds)} of the freeze, in order")
        _keys(d["references"], fr["references"][e], f"{e}.references")
        for r, v in d["references"].items():
            _numbers(v, len(seeds), f"{e}.references.{r}")
        _keys(d["arms"], hf, f"{e}.arms")
        for a in hf:
            _arm(d["arms"][a], a, e, len(seeds), d["references"]["immediate"],
                 fr["environments"][e]["kappa_bp"], f"{e}.{a}")
    if {"positive", "negative"} <= set(envs):  # same paths, orders and surcharge: rules blind to the signal agree
        for r in fr["references"]["default"]:
            gap = np.abs(np.subtract(envs["positive"]["references"][r], envs["negative"]["references"][r])).max()
            _need(gap <= SAME_TOL, f"{r} differs between the controls by {gap:.3g} bp: not the same sets")
    at = ps["attribution"]
    if jobs["C4"] == "complete":
        _need("positive" in envs, "C4 is compared with C1: without C1 the merge records it as incomplete")
        _keys(at, ("seeds", "arms"), "attribution")
        n = len(fr["seeds"]["attribution"])
        _need(at["seeds"] == fr["seeds"]["attribution"] == seeds[:n], "attribution: not the freeze's seeds")
        _keys(at["arms"], set(fr["arms"]["attribution"]) - set(ps["dropped_arms"]), "attribution.arms")
        for a, rec in at["arms"].items():
            _arm(rec, a, "positive", n, envs["positive"]["references"]["immediate"][:n],
                 fr["environments"]["positive"]["kappa_bp"], f"attribution.{a}")
    else:
        _need(at is None, "attribution must be null unless C4 is complete")
    _tuning(ps["tuning"], fr, ps)


# ------------------------------------------------------------------------------------------------
# The quantities
# ------------------------------------------------------------------------------------------------
def arm_is(ps: dict, env: str, arm: str) -> np.ndarray:
    return np.asarray(ps["environments"][env]["arms"][arm]["is_bp"], float)


def ref_is(ps: dict, env: str, ref: str) -> np.ndarray:
    return np.asarray(ps["environments"][env]["references"][ref], float)


def differences(ps: dict, env: str) -> np.ndarray:
    return arm_is(ps, env, "F") - arm_is(ps, env, "H")


def diverged(ps: dict, env: str) -> int:
    """Seeds of the environment at which H or F diverged (a seed at which both did counts once)."""
    a = ps["environments"][env]["arms"]
    return sum(h or f for h, f in zip(a["H"]["diverged"], a["F"]["diverged"]))


def informative(ps: dict, fr: dict, env: str) -> bool:
    return env in ps["environments"] and diverged(ps, env) <= fr["analysis"]["max_diverged_seeds"]


def assay(ps: dict, fr: dict) -> dict:
    """Step 1: does H or F reach the bar on the positive control? One-sided paired t-tests, Holm."""
    an = fr["analysis"]
    c, hf = an["assay"], fr["arms"]["primary"]
    pf = ref_is(ps, "positive", c["against"])
    G = pf - ref_is(ps, "positive", c["rule"])
    if G.mean() <= 0:
        raise PerSeedError("the hand-written rule gains nothing over passive-first: the reference rules are wrong")
    g = {a: pf - arm_is(ps, "positive", a) for a in hf}
    p = [float(p_greater(g[a] - c["share"] * G)) for a in hf]
    rej, at = step_down(p, c["divisors"], an["alpha"])
    arms = {a: dict(p=p[i], level=float(at[i]), rejected=bool(rej[i]), share_of_rule=float(g[a].mean() / G.mean()),
                    gain=interval(g[a], an["interval_level"]),
                    above_bar=interval(g[a] - c["share"] * G, an["interval_level"])) for i, a in enumerate(hf)}
    return dict(rule_gain=interval(G, an["interval_level"]), arms=arms, passed=bool(rej.any()))


def in_family(ps: dict) -> str:
    """Which family applies: C3 cut before the opening, or without an eligible point, leaves it."""
    return "without_default" if ps["jobs"]["C3"] in ("cut", "no_eligible_point") else "with_default"


def family(ps: dict, fr: dict) -> dict:
    """Step 2: the six nulls (four without the default market). A null on an uninformative or incomplete
    environment keeps its place with p = 1. Call it only when the assay passed."""
    an, kind = fr["analysis"], in_family(ps)
    # in the order of their names: ties between p-values must not depend on the order of the file's keys
    nulls = {k: h for k, h in sorted(an["nulls"].items()) if kind == "with_default" or h["env"] != "default"}
    out, p = {}, []
    for k, h in nulls.items():
        used = [h["env"], *([h["minus"]] if "minus" in h else [])]
        if not all(informative(ps, fr, e) for e in used):
            x, pk = None, 1.0
        else:
            x = differences(ps, h["env"]) - (differences(ps, h["minus"]) if "minus" in h else 0.0)
            pk = float(p_two_sided(x) if h["kind"] == "superiority" else p_equivalence(x, h["margin_bp"]))
        out[k] = dict(h, p=pk, tested=x is not None, x=x)
        p.append(pk)
    rej, at = step_down(p, an["divisors"][kind], an["alpha"])
    for (k, h), r, a in zip(out.items(), rej, at):
        x = h.pop("x")
        h.update(level=float(a), rejected=bool(r), mean=None if x is None else float(x.mean()))
        if h["kind"] == "equivalence" and x is not None and not _flat(*_mean_se(x)[:2]):  # inside the margins exactly when rejected
            h["interval"] = interval(x, 1 - 2 * float(a))
    return dict(family=kind, divisors=an["divisors"][kind], alpha=an["alpha"], nulls=out)


# ------------------------------------------------------------------------------------------------
# Section 9
# ------------------------------------------------------------------------------------------------
START = {"common": "started at the common moderate pace", "match": "started at the matched pace"}
NAME = {"H": "hierarchy", "F": "flat agent"}
WHERE = {"positive": "with slow information present", "default": "in the default XL market"}


def _bp(x: float) -> str:
    return f"{x:+.2f} bp"


def _ci(c: dict) -> str:
    return f"{_bp(c['mean'])}, {100 * c['level']:g} % interval [{c['low']:+.2f}, {c['high']:+.2f}]"


def _found(tests: dict, key: str) -> bool:
    return key in tests and tests[key]["rejected"]


def _table_row(env: str, tests: dict, d: dict, mre: float, start: str, step1: dict | None) -> dict:
    """The row of Section 9 for the positive control (`step1` given) or the default market."""
    sup, eq = _found(tests, f"{env}_superiority"), _found(tests, f"{env}_equivalence")
    say, no = [], []
    where = WHERE[env][0].upper() + WHERE[env][1:]
    shares = "" if step1 is None else " Share of the hand-written rule's gain reached: " + ", ".join(
        f"{NAME[a]} {100 * v['share_of_rule']:.0f} %" for a, v in step1["arms"].items()) + "."
    if eq:
        row = "no_relevant_difference"
        say.append(f"{where}, the two recipes (hierarchy {start}) differ by less than {mre:g} bp "
                   f"(F minus H {_ci(d)}).{shares}")
        if sup:
            say.append(f"The {NAME['H' if d['mean'] > 0 else 'F']} was cheaper by a small amount, "
                       f"{abs(d['mean']):.2f} bp.")
        no += ["no difference", "the hierarchy is useless"]
    elif sup:
        win, lose = ("H", "F") if d["mean"] > 0 else ("F", "H")
        row = "hierarchy_better" if win == "H" else "flat_better"
        who = f"the hierarchy, {start}," if win == "H" else "the flat agent"
        than = "" if win == "H" else f" than the hierarchy {start}"
        near = d["low"] if win == "H" else -d["high"]  # the end of the interval nearer to zero
        say.append(f"{where}, {who} executed the same orders at a lower shortfall{than} (F minus H {_ci(d)}). The "
                   f"estimate is {'above' if abs(d['mean']) > mre else 'not above'} {mre:g} bp in size.")
        if near > mre:
            say.append(f"The advantage is of a relevant amount: the whole interval lies beyond {mre:g} bp.")
        else:
            no.append("by a relevant amount")
        if step1 is not None:
            c = tests["contrast"]
            if c["rejected"] and c["mean"] * d["mean"] > 0:
                say.append("The advantage was larger than where the signal carries no information.")
            else:
                no.append("that the slow information is the reason")
            if not step1["arms"][lose]["rejected"]:
                say.append(f"The {NAME[lose]} reached {100 * step1['arms'][lose]['share_of_rule']:.0f} % of the "
                           "hand-written rule's gain.")
                no.append(f"that a {NAME[lose]} cannot, or did not, learn the signal")
        no.append(f"that {'hierarchies' if win == 'H' else 'flat agents'} are better in general, or in markets")
        no.append("that the hierarchy alone, apart from its two time scales, is the reason" if win == "H" else
                  "that the architecture is the cause: H's start is a known handicap, and H-free does not remove "
                  "this limit")
    else:
        row = "inconclusive"
        say.append(f"{where}, the experiment did not resolve whether the recipes differ (hierarchy {start}; F minus H "
                   f"{_ci(d)}).")
        no.append("any reading of the p-value")
    return dict(row=row, say=say, may_not_say=no)


def verdict(ps: dict, fr: dict, step1: dict | None, tests: dict | None) -> dict:
    """The rows of Section 9 that apply, with their sentences. `step1`: `assay`'s result, None if the positive
    control is not informative. `tests`: `family`'s result, None unless the assay passed."""
    an, jobs = fr["analysis"], ps["jobs"]
    if ps["stop"] == "not_paid":
        return dict(study="not_run", reason="not_paid", positive=dict(
            row="not_run", say=["The confirmation could not be paid under the cap and was not opened: the study was "
                                "not run."], may_not_say=["anything about D, in any environment"]))
    # Section 9 has "neither agent reached half the gain"; a missed test does not show that
    weak = ("Under this budget neither agent was shown to reach half the gain of a simple rule that uses the signal, "
            "so the experiment cannot tell the recipes apart.")
    limit = an["max_diverged_seeds"]
    if ps["stop"] == "futility":
        reason, text = "futility", (f"In the tuning, neither agent gained {100 * fr['tuning']['futility_share']:g} % "
                                    "of what a simple rule that uses the signal gains. The study stopped there, and "
                                    "it cannot tell the recipes apart.")
    elif ps["stop"] == "no_eligible_point":
        reason, text = "no_eligible_point", ("At least one of the two recipes had no grid point without a diverged "
                                             "fit on the positive control. The study stopped there, and it cannot "
                                             "tell the recipes apart.")
    elif lost := [j for j in fr["budget"]["never_cut"] if jobs[j] != "complete"]:
        reason, text = "incomplete", (f"The confirmation ran out of budget before {' and '.join(lost)} was complete, "
                                      "so the experiment cannot tell the recipes apart.")
    elif not informative(ps, fr, "positive"):
        reason, text = "diverged_seeds", (f"On the positive control {diverged(ps, 'positive')} of "
                                          f"{len(fr['seeds']['confirmation'])} seeds had a diverged fit (more than {limit} "
                                          "make it uninformative), so the experiment cannot tell the recipes apart.")
    elif not step1["passed"]:
        reason, text = "assay_failed", weak + " (Shares of that gain: " + ", ".join(
            f"{NAME[a]} {100 * v['share_of_rule']:.0f} %" for a, v in step1["arms"].items()) + ".)"
    else:
        reason = None
    if reason:
        return dict(study="uninformative", reason=reason, positive=dict(
            row="uninformative", say=[text], may_not_say=["anything about D, in any environment"]))
    t, start = tests["nulls"], START[fr["start"]["applies"]]
    ci = {e: interval(differences(ps, e), an["interval_level"]) for e in ps["environments"]}
    mre = an["min_relevant_effect_bp"]
    out = dict(study="informative", reason=None, positive=_table_row("positive", t, ci["positive"], mre, start, step1))
    if out["positive"]["row"] == "flat_better":
        out["positive"]["say"].append(_h_free(ps, fr))
    m = t["negative_equivalence"]["margin_bp"]
    if _found(t, "negative_equivalence"):
        out["negative"] = dict(row="equivalent", may_not_say=["no difference"], say=[
            f"Without information the recipes differ by less than {m:g} bp (F minus H {_ci(ci['negative'])})."])
    else:
        why = "" if informative(ps, fr, "negative") else (
            f" The negative control is uninformative: {diverged(ps, 'negative')} seeds had a diverged fit.")
        out["negative"] = dict(row="equivalence_not_found" if not why else "uninformative", say=[
            "A difference between the recipes unrelated to the signal is not excluded (negative control, F minus H "
            f"{_ci(ci['negative'])}).{why}"], may_not_say=["that the recipes differ, or are equal, without information"])
    if jobs["C3"] != "complete":
        why = {"cut": "cut before the opening", "incomplete": "the budget ran out before it was complete",
               "no_eligible_point": "a recipe had no grid point without a diverged fit"}[jobs["C3"]]
        out["default"] = dict(row="not_run", say=[f"Default XL market: not run ({why})."],
                              may_not_say=["anything about D in the default market"])
    elif not informative(ps, fr, "default"):
        out["default"] = dict(row="uninformative", may_not_say=["anything about D in the default market"], say=[
            f"In the default XL market {diverged(ps, 'default')} of {len(fr['seeds']['confirmation'])} seeds had a diverged "
            "fit, so the experiment cannot tell the recipes apart there."])
    else:
        out["default"] = _table_row("default", t, ci["default"], mre, start, None)
        pf = ref_is(ps, "default", "passive_first").mean()
        if all(arm_is(ps, "default", a).mean() > pf for a in ("H", "F")):
            out["default"]["say"].append("Neither is a good executor there: both cost more than the passive rule.")
    return out


def _h_free(ps: dict, fr: dict) -> str:
    c = attribution(ps, fr).get("H-free")
    if c is None:
        return "H-free, the hierarchy without starting offsets, was not run."
    if c["difference"] is None:
        return f"H-free, the hierarchy without starting offsets, diverged on {c['diverged']} seeds: no comparison."
    return (f"H-free, the hierarchy without starting offsets, against H (H-free minus H, {c['difference']['n']} seeds, "
            f"descriptive): {_ci(c['difference'])}.")


# ------------------------------------------------------------------------------------------------
# Descriptive, no test
# ------------------------------------------------------------------------------------------------
BASE = {"H-fixed": "H", "F-belief": "F", "H-free": "H"}


def attribution(ps: dict, fr: dict) -> dict:
    """IS of each attribution arm minus that of its base arm, on the same seeds (positive: dearer)."""
    out = {}
    for a, rec in (ps["attribution"] or dict(arms={}))["arms"].items():
        x, n = np.asarray(rec["is_bp"], float), len(rec["is_bp"])
        nd = sum(rec["diverged"])
        ok = nd <= fr["analysis"]["max_diverged_seeds"]
        out[a] = dict(base=BASE[a], diverged=nd, mean_is=float(x.mean()), difference=interval(
            x - arm_is(ps, "positive", BASE[a])[:n], fr["analysis"]["interval_level"]) if ok else None)
    return out


def _mean(v) -> dict:
    v = [x for x in v if x is not None]
    return dict(mean=float(np.mean(v)) if v else None, n=len(v))


def describe(ps: dict, fr: dict) -> dict:
    level = fr["analysis"]["interval_level"]
    out = dict(environments={}, attribution=attribution(ps, fr))
    recs = {(e, a): r for e, d in ps["environments"].items() for a, r in d["arms"].items()}
    if ps["attribution"]:
        recs |= {("positive", a): r for a, r in ps["attribution"]["arms"].items()}
    for (e, a), r in recs.items():
        n = len(r["is_bp"])
        pf = ref_is(ps, e, "passive_first")[:n]
        g = pf - np.asarray(r["is_bp"], float)
        nd = sum(r["diverged"])  # an attribution arm with too many diverged seeds is reported without comparison
        ok = a not in fr["arms"]["attribution"] or nd <= fr["analysis"]["max_diverged_seeds"]
        d = dict(is_bp=float(np.mean(r["is_bp"])), n=n, gain=interval(g, level) if ok else None, diverged=nd,
                 **{k: sum(r[k]) for k in COUNTS}, **{k: _mean(r[k]) for k in arm_fields(a, e)},
                 by_deadline_bp={k: _mean(v) for k, v in r["by_deadline_bp"].items()})
        if e == "positive" and ok:
            G = float((pf - ref_is(ps, e, "belief")[:n]).mean())
            d["share_of_rule"] = float(g.mean() / G) if G > 0 else None
        if "other_signal_is_bp" in r:
            d["use_of_signal"] = interval([o - x for o, x in zip(r["other_signal_is_bp"], r["is_bp"])
                                           if o is not None], level)
        out["environments"].setdefault(e, dict(arms={}, references={}))["arms"][a] = d
    for e, d in ps["environments"].items():
        pf = ref_is(ps, e, "passive_first")
        for r in d["references"]:
            x = ref_is(ps, e, r)
            out["environments"][e]["references"][r] = dict(is_bp=float(x.mean()), gain=interval(pf - x, level))
    return out


def at_edge(s: dict, fr: dict) -> list[str]:
    """Which coordinates of a selected point are at an end of the grid."""
    lr, hz = sorted(fr["tuning"]["learning_rates"]), horizons(fr)
    return [k for k, v, g in (("learning rate", s["learning_rate"], lr), ("horizon", s["horizon"], hz))
            if v in (g[0], g[-1])]


def analyse(ps: dict, fr: dict) -> dict:
    """Everything of Sections 7 and 9, from the two files' contents."""
    validate(ps, fr)
    ready = ps["stop"] is None and all(ps["jobs"][j] == "complete" for j in fr["budget"]["never_cut"])
    step1 = assay(ps, fr) if ready and informative(ps, fr, "positive") else None
    tests = family(ps, fr) if step1 and step1["passed"] else None
    level = fr["analysis"]["interval_level"]
    est = {e: interval(differences(ps, e), level) for e in ps["environments"]}
    if {"positive", "negative"} <= set(est):
        est["contrast"] = interval(differences(ps, "positive") - differences(ps, "negative"), level)
    return dict(kind=ps["kind"], start=fr["start"]["applies"], jobs=ps["jobs"], stop=ps["stop"], assay=step1,
                family=tests, estimates=est, verdict=verdict(ps, fr, step1, tests), descriptive=describe(ps, fr),
                selected=[dict(s, at_edge=at_edge(s, fr)) for s in ps["tuning"]["selected"]])


def check_opening(ps: dict, rows: list[dict]) -> None:
    """A confirmation's file against the rows of the study's ledger: the one opening, the jobs it opened, and the
    freeze and the selection it is bound to."""
    opened = [r for r in rows if r.get("kind") == "confirmation_open"]
    if ps["stop"] is not None:
        _need(not opened, "the study stopped before the opening, but the ledger has one")
        return
    _need(len(opened) == 1, f"the ledger holds {len(opened)} openings, not one")
    r = opened[0]
    _need((r["row_id"], r["config"].get("jobs")) == (ps["opening"]["row_id"], ps["opening"]["jobs"]),
          "the opening row is another one, or opened other jobs")
    for k in ("freeze_sha256", "selection_sha256"):
        _need(r.get(k) == ps[k], f"{k} is not the opening row's")


def check_merge(ps: dict, per_seed_sha: str, freeze_sha: str, changed: list[str]) -> str | None:
    """A confirmation's file against the ledger, repairs included (protocol, section 11). Returns the repair's row under
    which it is read, or None. The freeze and the code are the opening's, or the last repair's on origin/v2; then the
    file is the one that the repaired merge wrote."""
    rows = XS._rows()  # as committed on origin/v2
    check_opening(ps, rows)
    fixes = XS.repairs(rows)
    _need(freeze_sha == (fixes[-1]["repaired"]["freeze_sha256"] if fixes else ps["freeze_sha256"]),
          "the per-seed file was made under another freeze.json")
    if ps["opening"] is None:  # a study that stopped before the opening compares nothing: `changed` is reported
        return None
    if changed:
        raise PermissionError(f"changed since the freeze: {changed}. A changed analysis needs an amendment and its repair row")
    XS.study_repair(rows)
    rows = XS.LG.budget_rows(XS.LG.REPO / XS.LEDGER)  # the merge's row may not be merged yet
    last = fixes[-1]["row_id"] if fixes else None
    said = [r["outcome"]["per_seed_sha256"] for r in rows if r.get("kind") == "confirmation_result" and r.get("repair") == last]
    _need(bool(said) and said[-1] == per_seed_sha, "the per-seed file is not the one the last merge wrote"
          + (": after a repair the merge runs again first" if fixes else ""))
    return last


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        print("usage: python -m xl.exec_analysis PER_SEED FREEZE OUT_DIR", file=sys.stderr)
        return 2
    from . import exec_report as RP  # noqa: PLC0415
    ps = json.loads(Path(argv[0]).read_text())
    fr = FZ.load(argv[1], test=ps.get("kind") != "confirmation", allow_changed=True)
    repair, sha = None, FZ.sha256(argv[1])
    if ps.get("kind") == "confirmation":
        repair = check_merge(ps, FZ.sha256(argv[0]), sha, FZ.changed(fr))
    else:
        _need(ps.get("freeze_sha256") == sha, "the per-seed file was made under another freeze.json")
    res = analyse(ps, fr)
    res["digests"] = dict(per_seed_sha256=FZ.sha256(argv[0]), freeze_sha256=ps["freeze_sha256"],
                          selection_sha256=ps["selection_sha256"], changed_since_freeze=FZ.changed(fr))
    if repair:
        res["digests"]["repair"] = repair
        for f in ("analysis.json", "report.md", "per_seed.svg"):
            XS.keep(Path(argv[2]) / f, repair)
    RP.write(res, ps, fr, Path(argv[2]))
    print(f"{ps['kind']}: wrote analysis.json, report.md, per_seed.svg in {argv[2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
