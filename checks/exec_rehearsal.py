#!/usr/bin/env python
"""Rehearsal of the execution study before its freeze (docs/exec-study-protocol.md, section 12, item 6; docs/exec-study-plan.md,
section 9, item 4). NOT A RESULT: simulated per-seed values, and policies of two updates on the test root.

    cd experiments/xl && uv run python ../../checks/exec_rehearsal.py > ../../checks/exec_rehearsal.out

Part 1, simulated outcomes (`tools/exec_power.py`): one constructed study for every row of the decision table of Section 9,
every failure of Section 6 and every cut of Section 10. Each goes through the merge's last step (`write_merge`, which has the
analysis accept the file), the analysis command and the independent recomputation (`checks/exec_results.py`).

Part 2, the whole pipeline at smoke scale on CPU with the real commands and a test ledger: draft, bench, E1a, select with
the futility check, E2, E1b, every check of the budget script, open, C1 (killed and resumed), C2, C3, C4 (killed, then given
up for lack of budget), abandon, merge, analysis and report. Billed costs and the futility check's two reference
values are made up. The runs stand for whole jobs: a closing row says that all fits are done where the smoke run made its own.
The analysis refuses a smoke merge, by design; its command and the report are run on a simulated file with the same job states.

About three minutes on 96 cores, most of it compilation. Exits with 1 if a check fails. No shortfall is printed.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
XL = REPO / "experiments" / "xl"
sys.path[:0] = [str(XL), str(XL / "tools"), str(REPO / "checks")]
os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np  # noqa: E402

import exec_budget as BU  # noqa: E402
import exec_e0 as E0  # noqa: E402
import exec_power as PW  # noqa: E402
import exec_results as CK  # noqa: E402
import run_exec as E  # noqa: E402
from xl import exec_analysis as EA  # noqa: E402
from xl import exec_freeze as FZ  # noqa: E402
from xl import exec_ledger as EL  # noqa: E402
from xl import ledger as LG  # noqa: E402

JOBS = ("C1", "C2", "C3", "C4")
OK: list[bool] = []


def show(ok: bool, *cells) -> None:
    OK.append(bool(ok))
    print("| " + " | ".join([*map(str, cells), "ok" if ok else "**FAIL**"]) + " |", flush=True)


def check(what: str, ok) -> None:
    OK.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'}  {what}", flush=True)


# ------------------------------------------------------------------------------------------------
# Part 1: simulated outcomes
# ------------------------------------------------------------------------------------------------
def study(fr, D=(0.0, 0.0, 0.0), sd=1.0, share=0.75, div=(), **kw) -> dict:
    """One simulated study; `div`: (environment, arm, index of the seed) of diverged fits."""
    n = len(fr["seeds"]["confirmation"])
    x = PW.draw(PW.Cell(D=D, sd=sd, share=share), 1, n, np.random.default_rng(7))
    for e, a, i in div:
        x["diverged"][e, a][0, i], x["gain"][e, a][0, i] = True, x["immediate"][0, i]
    return PW.per_seed(x, 0, fr, **kw)


def tuned(fr, **kw) -> dict:
    return PW.tuning_record(fr, [("positive", a) for a in fr["tuning"]["tuned"]["positive"]] + [
        ("default", a) for a in fr["arms"]["primary"]], **kw)


def stopped(fr, why, seen=True) -> dict:
    """A study that ended before the opening."""
    ps, arms = study(fr), [("positive", a) for a in ("H", "F")]
    ps.update(stop=why, opening=None, environments={}, attribution=None, jobs=dict.fromkeys(JOBS, "not_opened"),
              tuning=PW.tuning_record(fr, arms if seen else [], no_point=arms[:1] if why == "no_eligible_point" else ()))
    if why == "futility":
        for p in ps["tuning"]["points"]:
            p["is_bp"] = 65.0
    if not seen:
        ps["tuning"]["validation"] = None
    return ps


def ran_out(ps, *jobs) -> dict:
    """Jobs that were opened and not completed under the cap."""
    for j in jobs:
        ps["jobs"][j] = "incomplete"
        ps["environments"].pop(EA.JOB_ENV.get(j), None)
        if j in ("C1", "C4"):
            ps["attribution"] = None
            ps["jobs"]["C4"] = "incomplete"
    return ps


def edit(ps, f) -> dict:
    f(ps)
    return ps


def _dropped(ps, fr):
    ps["dropped_arms"] = ["H-fixed"]
    del ps["attribution"]["arms"]["H-fixed"]
    ps["tuning"] = tuned(fr, no_point=[("positive", "H-fixed")])


def _no_default_point(ps, fr):
    ps["jobs"]["C3"] = "no_eligible_point"
    ps["tuning"] = tuned(fr, no_point=[("default", "F")])


def _lost_point(ps):
    """The best point of H has one diverged fit: the next one is taken."""
    p = next(p for p in ps["tuning"]["points"] if (p["env"], p["arm"]) == ("positive", "H"))
    p.update(is_bp=None, diverged=True)
    ps["tuning"]["selected"][0]["horizon"] = "5.6"


def _attribution_lost(ps):
    r, imm = ps["attribution"]["arms"]["H-free"], ps["environments"]["positive"]["references"]["immediate"]
    ps["attribution"]["arms"]["H-free"] = PW.arm_record([imm[i] if i < 3 else x for i, x in enumerate(r["is_bp"])],
                                                         [i < 3 for i in range(10)], "H-free", "positive")


def _count(field, k):
    return lambda ps: ps["environments"]["positive"]["arms"]["H"][field].__setitem__(4, k)


def _dear(ps):
    """A finite policy that costs 100 bp more on one seed."""
    r = ps["environments"]["default"]["arms"]["F"]
    for k in ("is_bp", "cost_bp"):
        r[k][5] += 100.0


def _both_dear(ps):
    for a in ("H", "F"):
        r = ps["environments"]["default"]["arms"][a]
        for k in ("is_bp", "cost_bp"):
            r[k] = [x + 8.0 for x in r[k]]


B, W = (7.0, 0.0, 0.0), "wins"
BETTER, NONE = "hierarchy_better", "no_relevant_difference"
FINE = (BETTER, "equivalent", NONE)
MORE = "larger than where the signal carries no information"


def cases(fr) -> list[tuple]:
    """(section, case, study, cuts of the freeze, expected (reason or rows), a phrase that must be there or None, what
    must hold of the analysis or None)."""
    three = lambda e: {(e, "H", 1), (e, "F", 2), (e, "F", 3)}  # noqa: E731
    nulls = lambda r: r["family"]["nulls"]  # noqa: E731
    arm = lambda r, e, a: r["descriptive"]["environments"][e]["arms"][a]  # noqa: E731
    un = lambda why: ("uninformative", why)  # noqa: E731
    return [
        ("9", "uninformative: futility stop", stopped(fr, "futility"), (), un("futility"), "stopped there", None),
        ("9", "uninformative: H or F without an eligible point", stopped(fr, "no_eligible_point"), (), un("no_eligible_point"), "no grid point", None),
        ("9", "uninformative: three diverged seeds", study(fr, B, div=three("positive")), (), un("diverged_seeds"), "3 of 20 seeds", None),
        ("9", "uninformative: no arm passes the assay", study(fr, share=0.1), (), un("assay_failed"), "neither agent was shown to reach half", None),
        ("9", "hierarchy better, no contrast", study(fr, (3.6, 3.6, 0.0)), (), (BETTER, "equivalence_not_found", NONE), None,
         lambda r: not nulls(r)["contrast"]["rejected"] and "that the slow information is the reason" in r["verdict"]["positive"]["may_not_say"]),
        ("9", "hierarchy better, with the contrast", study(fr, B), (), FINE, MORE, None),
        ("9", "hierarchy better, F misses the bar", study(fr, B, share=0.3), (), FINE, "The flat agent reached", None),
        ("9", "flat better, H misses the bar, with the contrast", study(fr, (-7.0, 0.0, -7.0)), (), ("flat_better", "equivalent", "flat_better"),
         "The hierarchy reached", lambda r: MORE in " ".join(r["verdict"]["positive"]["say"])),
        ("9", "no relevant difference", study(fr, sd=1.5), (), (NONE, "equivalent", NONE), "differ by less than 3.73 bp", None),
        ("9", "no relevant difference, D+ = 0 rejected too", study(fr, (1.5, 0.0, -1.5)), (), (NONE, "equivalent", NONE), "cheaper by a small amount", None),
        ("9", "inconclusive", study(fr, (2.0, 0.0, 2.0), sd=6.0), (), ("inconclusive", "equivalence_not_found", "inconclusive"), "did not resolve", None),
        ("9", "default market: hierarchy better", study(fr, (7.0, 0.0, 7.0)), (), (BETTER, "equivalent", BETTER), None, None),
        ("9", "default market: both dearer than the passive rule", edit(study(fr, B), _both_dear), (), FINE, None,
         lambda r: "Neither is a good executor there" in " ".join(r["verdict"]["default"]["say"])),

        ("6", "infrastructure: a fit run again", edit(study(fr, B), _count("infrastructure_retries", 2)), (), FINE, None,
         lambda r: arm(r, "positive", "H")["infrastructure_retries"] == 2),
        ("6", "divergence in tuning: that point is not eligible", edit(study(fr, B), _lost_point), (), FINE, None,
         lambda r: r["selected"][0]["horizon"] == "5.6"),
        ("6", "divergence in the confirmation, two seeds: the immediate rule's IS", study(fr, B, div={("negative", "H", 0), ("negative", "F", 0), ("negative", "F", 5)}),
         (), (BETTER, "equivalence_not_found", NONE), None, lambda r: nulls(r)["negative_equivalence"]["tested"] and arm(r, "negative", "F")["diverged"] == 2),
        ("6", "no eligible point: H or F, default market", edit(study(fr, B, default=False), lambda p: _no_default_point(p, fr)), (),
         (BETTER, "equivalent", "not_run"), None, lambda r: len(nulls(r)) == 4),
        ("6", "no eligible point: an attribution arm", edit(study(fr, B), lambda p: _dropped(p, fr)), (), FINE, None,
         lambda r: set(r["descriptive"]["attribution"]) == {"F-belief", "H-free"}),
        ("6", "three diverged seeds: negative control", study(fr, B, div=three("negative")), (), (BETTER, "uninformative", NONE), None,
         lambda r: len(nulls(r)) == 6 and nulls(r)["negative_equivalence"]["p"] == nulls(r)["contrast"]["p"] == 1),
        ("6", "three diverged seeds: default market", study(fr, B, div=three("default")), (), (BETTER, "equivalent", "uninformative"), None,
         lambda r: len(nulls(r)) == 6 and nulls(r)["default_superiority"]["p"] == nulls(r)["default_equivalence"]["p"] == 1),
        ("6", "three diverged seeds: an attribution arm", edit(study(fr, B), _attribution_lost), (), FINE, None,
         lambda r: r["descriptive"]["attribution"]["H-free"]["difference"] is None),
        ("6", "non-positive price: counted and kept", edit(study(fr, B), _count("bad_price_episodes", 3)), (), FINE, None,
         lambda r: arm(r, "positive", "H")["bad_price_episodes"] == 3),
        ("6", "binding gross cap: counted and kept", edit(study(fr, B), _count("gross_cap_episodes", 3)), (), FINE, None,
         lambda r: arm(r, "positive", "H")["gross_cap_episodes"] == 3),
        ("6", "a bad but finite policy counts with its own IS", edit(study(fr, B), _dear), (), (BETTER, "equivalent", "inconclusive"), None,
         lambda r: arm(r, "default", "F")["diverged"] == 0),

        ("10", "cut at the freeze: C4 with E1b", study(fr, B, attribution=False), ("C4",), FINE, None, lambda r: r["descriptive"]["attribution"] == {}),
        ("10", "cut at the freeze: also C3 with E2", study(fr, B, default=False, attribution=False), ("C4", "C3"), (BETTER, "equivalent", "not_run"), None,
         lambda r: r["family"]["divisors"] == [3, 3, 2, 1]),
        ("10", "cut later: C4, E1b already spent", edit(study(fr, B, attribution=False), lambda p: p.update(tuning=tuned(fr))), (), FINE, None, None),
        ("10", "cut later: C4 and C3, E1b and E2 already spent",
         edit(study(fr, B, default=False, attribution=False), lambda p: p.update(tuning=tuned(fr))), (), (BETTER, "equivalent", "not_run"), None, None),
        ("10", "C1 and C2 cannot be paid, before E1a", stopped(fr, "not_paid", seen=False), ("C4", "C3"), ("not_run", "not_paid"), "was not opened", None),
        ("10", "C1 and C2 cannot be paid, just before the opening", stopped(fr, "not_paid"), (), ("not_run", "not_paid"), "was not opened", None),
        ("10", "after the opening: C1 incomplete", ran_out(study(fr, B), "C1"), (), un("incomplete"), "ran out of budget before C1", None),
        ("10", "after the opening: C2 incomplete", ran_out(study(fr, B), "C2"), (), un("incomplete"), "ran out of budget before C2", None),
        ("10", "after the opening: C3 incomplete", ran_out(study(fr, B), "C3"), (), (BETTER, "equivalent", "not_run"), None,
         lambda r: len(nulls(r)) == 6 and nulls(r)["default_equivalence"]["p"] == 1),
        ("10", "after the opening: C4 incomplete", ran_out(study(fr, B), "C4"), (), FINE, None, lambda r: r["descriptive"]["attribution"] == {}),
    ]


def analysed(ps: dict, fr: dict, d: Path) -> dict:
    """The merge's last step, the analysis command, the report, the independent recomputation."""
    d.mkdir(parents=True)
    E.put_json(d / "freeze.json", fr)
    ps = dict(ps, freeze_sha256=FZ.sha256(d / "freeze.json"))
    with contextlib.redirect_stdout(io.StringIO()):
        E.write_merge(SimpleNamespace(smoke=False, out=d), fr, ps, dict(note="simulated"))
        assert EA.main([str(d / "per_seed.json"), str(d / "freeze.json"), str(d)]) == 0
        assert CK.main([str(d)]) == 0  # raises where the two disagree
    assert "NOT A RESULT: the input is simulated" in (d / "report.md").read_text()
    return json.loads((d / "analysis.json").read_text())


def part1(t: Path) -> None:
    print("PART 1. SIMULATED OUTCOMES: merge's last step, analysis, report, independent recomputation\n")
    print("Rows are (positive control, negative control, default market), or (study, reason) where nothing is said of D.\n")
    print("| Section | Case | Expected | Obtained | |\n|---|---|---|---|---|")
    made = {c: PW.draft(cuts=c) for c in ((), ("C4",), ("C4", "C3"))}
    todo = cases(made[()])
    got = [analysed(ps, made[cuts], t / f"case{k}") for k, (_, _, ps, cuts, *_) in enumerate(todo)]
    for (sec, name, _, _, want, phrase, holds), r in zip(todo, got):
        v = r["verdict"]
        have = (v["study"], v["reason"]) if v["reason"] else tuple(v[e]["row"] for e in FZ.ENVS)
        said = phrase is None or phrase in " ".join(v["positive"]["say"])
        show(have == want and said and (holds is None or bool(holds(r))), sec, name, ", ".join(want), ", ".join(have))
    rows = {v for *_, want, _, _ in todo for v in want}
    print()
    check("every row of the table was obtained: " + ", ".join(sorted(PW.ROWS)), set(PW.ROWS) <= rows)


# ------------------------------------------------------------------------------------------------
# Part 2: the pipeline
# ------------------------------------------------------------------------------------------------
class Rehearsal:
    def __init__(self, t: Path):
        self.t, self.ledger, self.n = t, t / "ledger.jsonl", 0
        self.freeze, self.sel = t / "freeze.json", t / "selection.json"

    def cmd(self, args, script="run_exec.py", **env) -> str:
        self.n += 1
        return E0.run(args, self.t / f"cmd{self.n}.log", script, **env)

    def refused(self, args, script="run_exec.py") -> str:
        self.n += 1
        log = self.t / f"cmd{self.n}.log"
        return log.read_text() if E0.start(args, log, script).wait() else ""

    def plan(self, name: str, *more, ledger=None) -> Path:
        out = self.t / f"plan-{name}.json"
        self.cmd(["--ledger", ledger or self.ledger, "plan", "--check", name.split(".")[0], "--out", out, *more], "tools/exec_budget.py")
        return out

    def reserve(self, plan: Path, job: str) -> str:
        return json.loads(self.cmd(["--ledger", self.ledger, "reserve", "--plan", plan, "--job", job], "tools/exec_budget.py"))["row_id"]

    def close(self, job: str, row: str, usd: float, whole: bool = True, exit_: str = "exit 0") -> dict:
        """Close a run from a made-up spend file. `whole`: the smoke run stands for all of the job's fits."""
        d = self.t / f"launcher-{job}"
        d.mkdir()
        (d / "pod.json").write_text(json.dumps(dict(pod=dict(id=f"pod-{job}"))))
        (d / "spend.jsonl").write_text(json.dumps(dict(run=f"exec-{job}", pod=f"pod-{job}", gpus=3, hours=usd / 2.67,
                                                       gpu_hours=usd / 0.89, usd=usd, status=exit_)) + "\n")
        said = dict(job="E0")
        if job != "E0":
            said = json.loads(self.cmd(["--stage", "status", "--reservation", row, "--out", self.t / job]))
        n = said.get("fits_done")
        if whole and job != "E0":
            said["fits_done"] = len(EL.BY_NAME[job].fits())
        self.cmd(["--ledger", self.ledger, "close", "--reservation", row, "--launcher-out", d, "--outcome", json.dumps(said),
                  *([] if exit_ == "exit 0" else ["--reason", "lost pod"])], "tools/hrl_ledger.py")
        return dict(said, made=n)

    def job(self, stage: str, job: str, plan: Path, row: str) -> list:
        more = ["--selection", self.sel, "--ledger", self.ledger] if stage == "confirm" else []
        return ["--stage", stage, "--smoke", "--job", job, "--plan", plan, "--reservation", row, "--freeze", self.freeze, *more]

    def straight(self, stage: str, job: str, plan: Path, row: str) -> None:
        E0.run([*self.job(stage, job, plan, row), "--out", self.t / job], self.t / f"{job}.log", LAUNCH_ID=job)


def stops(r: Rehearsal, base: dict) -> None:
    """Studies that end before the opening, and the openings under each permitted cut, with the real commands."""
    small, first = E.load_freeze(r.freeze, smoke=True), E.futility_job(E.load_freeze(r.freeze, smoke=True))
    points = [p for p in base["tuning"]["points"] if p["env"] == "positive" and p["arm"] in ("H", "F")]
    head = {k: base[k] for k in ("schema", "kind", "note", "freeze_sha256", "inputs", "previous_sha256")}
    lost = [dict(p, is_bp=None, diverged=True) if p["arm"] == "H" else p for p in points]
    ten = [dict(p, is_bp=59.0) for p in points]  # gains 1 of the 4 that make a quarter
    edge = [dict(p, is_bp=56.0) for p in points]  # exactly a quarter
    vals = dict(passive_first=60.0, belief=44.0)
    sel = {}
    for name, recs in (("futility", ten), ("no_eligible_point", lost), ("exactly a quarter", edge)):
        sel[name] = r.t / f"selection-{len(sel)}.json"
        E.put_json(sel[name], dict(E.make_selection({first: recs}, vals, small), **head))
    said = json.loads(sel["exactly a quarter"].read_text())
    check("futility check: a gain of exactly 25 % of the rule's goes on", said["stop"] is None and not said["futility"]["futile"])
    poor = r.t / "poor.jsonl"  # a ledger that has spent too much for C1 and C2 at their reservations
    for job, usd in dict(E0=4.0, E1a=17.0, E2=17.0, E1b=17.0, other=50.5).items():
        LG.enter_billed(f"exec-{job}", job, "ok" if job != "other" else "failed", gpu_hours=1.0, usd=usd, outcome={}, commit="test",
                        config=dict(job=job), seeds=[], data={}, path=poor)
    out = r.t / "plan-poor.json"
    code = E0.start(["--ledger", poor, "plan", "--check", "before-opening", "--rates", r.t / "rates.json", "--previous", r.t / "plan-after-E2.json",
                     "--out", out], r.t / "poor.log", "tools/exec_budget.py").wait()
    p = EL.load_plan(out)
    check("before the opening, C1 and C2 not admissible at their reservations: exit status 2, not payable", code == 2 and not p["confirmation_payable"] and p["total_usd"] <= 150 < p["opening_level_usd"])
    for name, s, plan in (("futility", sel["futility"], []), ("no_eligible_point", sel["no_eligible_point"], []), ("not_paid", r.sel, ["--plan", out])):
        ledger, d = r.t / f"stop-{name}.jsonl", r.t / f"stop-{name}"
        args = ["--smoke", "--freeze", r.freeze, "--selection", s, "--ledger", ledger]
        if name != "not_paid":
            check(f"open is refused after the stop {name}", "has stopped" in r.refused(["--stage", "open", *args]) and not LG.read(ledger))
        r.cmd(["--stage", "merge", *args, *plan, "--out", d])
        ps = json.loads((d / "per_seed.json").read_text())
        check(f"merge writes the record of the stop {name}", ps["stop"] == name and set(ps["jobs"].values()) == {"not_opened"})
    plans = {"C4": ["C4"], "C4 with E1b": ["E1b", "C4"], "C4 with E1b, C3 with E2": ["E1b", "C4", "E2", "C3"], "C4 and C3": ["C4", "C3"]}


    def opening(k, cut):
        plan = copy.deepcopy(EL.load_plan(r.t / "plan-before-opening.json"))
        for j in cut:
            plan["jobs"][j]["status"] = "cut"
        plan["sha256"] = EL.plan_digest(plan)
        s = dict(base, tuning=copy.deepcopy(base["tuning"]))
        gone = {(small["budget"]["jobs"][j]["env"], a) for j in cut if j[0] == "E" for a in small["budget"]["jobs"][j]["arms"]}
        s["jobs"] = [j for j in s["jobs"] if j not in cut]
        s["details"] = [x for x in s["details"] if (x["env"], x["arm"]) not in gone]
        for f in ("points", "selected"):
            s["tuning"][f] = [x for x in s["tuning"][f] if (x["env"], x["arm"]) not in gone]
        files = [r.t / f"cut{k}-{n}" for n in ("plan.json", "selection.json", "ledger.jsonl")]
        E.put_json(files[0], plan)
        E.put_json(files[1], s)
        E0.run(["--stage", "open", "--smoke", "--freeze", r.freeze, "--plan", files[0], "--selection", files[1], "--ledger", files[2]],
               r.t / f"cut{k}.log")
        return LG.read(files[2])[0]["config"]
    with ThreadPoolExecutor(4) as ex:
        configs = list(ex.map(opening, range(len(plans)), plans.values()))
    for (name, cut), c in zip(plans.items(), configs):
        want = [j for j in JOBS if j not in cut]
        check(f"opening under the cut of {name}: {', '.join(want)}", c["jobs"] == want and c["not_opened"] == dict.fromkeys(
            [j for j in JOBS if j in cut], "cut"))


def part2(t: Path) -> None:
    print("\nPART 2. THE PIPELINE AT SMOKE SCALE, CPU, TEST ROOT, TEST LEDGER, MADE-UP COSTS\n")
    r = Rehearsal(t)
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(t / "programs")
    rates = t / "rates.json"
    p0 = r.plan("initial")
    r.cmd(["--stage", "draft", "--plan", p0, "--out", r.freeze])
    e0 = r.reserve(p0, "E0")
    with ThreadPoolExecutor(8) as ex:
        bench = ex.submit(r.cmd, ["--stage", "bench", "--freeze", r.freeze, "--usd-per-gpu-hour", E0.PRICE, "--bench-envs", 4,
                                  "--bench-reps", 1, "--plan", p0, "--reservation", e0, "--out", t / "bench"])
        r.close("E0", e0, 4.0)
        # the bench of 4 environments on a CPU is no rate, and says so: the search's speeds stand in for E0's
        rates.write_text(json.dumps(dict(usd_per_gpu_hour=E0.PRICE, sim_hours_per_s={
            "H": 6987.0, "F": 6501.0, "H-fixed": 6987.0, "F-belief": 6501.0})))
        p1 = r.plan("after-E0", "--rates", rates, "--previous", p0)
        check("budget, after E0: no cut, C1 and C2 payable", EL.load_plan(p1)["cuts"] == [] and EL.load_plan(p1)["confirmation_payable"])

        row = r.reserve(p1, "E1a")
        r.straight("tune", "E1a", p1, row)
        r.close("E1a", row, 17.0)
        r.cmd(["--stage", "select", "--smoke", "--freeze", r.freeze, "--runs", t / "E1a", "--out", r.sel])
        s = json.loads(r.sel.read_text())
        check("select: E1a alone, the futility check made (its answer after two updates is not shown)",
              s["jobs"] == ["E1a"] and set(s["futility"]) == {"share", "bar_bp", "gain_bp", "futile"})
        # two updates teach nothing: made-up values of the two reference rules let the rehearsal go on
        s["tuning"]["validation"] = dict(passive_first=1e4, belief=1e4 - 1.0)
        s["futility"] = E.futility({d["arm"]: d["point"] for d in s["details"]}, s["tuning"]["validation"], E.load_freeze(r.freeze, smoke=True))
        s["stop"] = None
        E.put_json(r.sel, s)

        row = r.reserve(p1, "E2")
        r.straight("tune", "E2", p1, row)
        r.close("E2", row, 17.0)
        p2 = r.plan("after-E2", "--rates", rates, "--previous", p1)
        check("budget, after E2: the rate is scaled by what was billed", EL.load_plan(p2)["rate_calibration"] > 1.0 and EL.load_plan(p2)["cuts"] == [])
        row = r.reserve(p2, "E1b")
        r.straight("tune", "E1b", p2, row)
        r.close("E1b", row, 17.0)
        bench.result()
        check("bench: four arms, and no rates file from a CPU", len(json.loads((t / "bench" / "bench.json").read_text())["arms"]) == 4
              and not (t / "bench" / "rates.json").exists())
        r.cmd(["--stage", "select", "--smoke", "--freeze", r.freeze, "--runs", t / "E2", t / "E1b", "--out", r.sel])
        sel = json.loads(r.sel.read_text())
        check("select: E2 and E1b added, the futility check left as it was", sel["jobs"] == ["E1a", "E2", "E1b"] and sel["futility"] == s["futility"])
        p3 = r.plan("before-opening", "--rates", rates, "--previous", p2)
        check("budget, before the opening: no cut, C1 and C2 admissible at their reservations",
              EL.load_plan(p3)["cuts"] == [] and EL.load_plan(p3)["confirmation_payable"])

        base = ["--smoke", "--freeze", r.freeze, "--selection", r.sel, "--ledger", r.ledger]
        r.cmd(["--stage", "open", *base, "--plan", p3])
        opened = LG.read(r.ledger)[-1]
        check("open: one row, C1 to C4", opened["kind"] == "confirmation_open" and opened["config"]["jobs"] == list(JOBS))
        check("a second opening is refused", "already has its opening" in r.refused(["--stage", "open", *base, "--plan", p3]))
        # C1 to C4 are reserved and closed in order; the smoke runs themselves go on at the same time, on one plan
        p4 = r.plan("after-opening", "--rates", rates, "--previous", p3)
        rows = {j: r.reserve(p4, j) for j in JOBS}
        killed = ex.submit(E0.killed_and_resumed, r.job("confirm", "C1", p4, rows["C1"]), t / "C1", "c1")
        runs = [ex.submit(r.straight, "confirm", j, p4, rows[j]) for j in ("C2", "C3")]

        def c4():
            log = t / "C4.log"
            p = E0.start([*r.job("confirm", "C4", p4, rows["C4"]), "--out", t / "C4"], log, LAUNCH_ID="C4")
            E0.kill_when(p, lambda: any((t / "C4" / "raw").glob("fit_*.pkl")), log)
        last = ex.submit(c4)
        stops(r, sel)  # on ledgers and files of their own, while the four jobs run
        check("C1: killed after a checkpoint, resumed from it", killed.result())
        [f.result() for f in (*runs, last)]
    for j in ("C1", "C2", "C3"):
        r.close(j, rows[j], 19.0)
    part = r.close("C4", rows["C4"], 22.0, whole=False, exit_="pod-gone")
    check("C4: killed for good, some of its fits done", 1 <= part["made"] < 6)
    p5 = r.plan("after-opening.2", "--rates", rates, "--previous", p4)
    check("the cap refuses a new reservation of C4", "admission refused" in r.refused(
        ["--ledger", r.ledger, "reserve", "--plan", p5, "--job", "C4"], "tools/exec_budget.py"))
    dirs = ["--runs", *(t / j for j in JOBS), "--out", t / "merged"]
    check("merge before C4 is given up: refused, nothing written", "missing" in r.refused(["--stage", "merge", *base, *dirs]) and not (t / "merged").exists())
    r.cmd(["--stage", "abandon", "--smoke", "--job", "C4", "--plan", p5, "--freeze", r.freeze, "--ledger", r.ledger])
    r.cmd(["--stage", "merge", *base, *dirs])
    ps, said = (json.loads((t / "merged" / f"{n}.json").read_text()) for n in ("per_seed", "disclosures"))
    check("merge: C1 to C3 complete, C4 incomplete, its finished fits only disclosed", ps["jobs"] == dict(
        C1="complete", C2="complete", C3="complete", C4="incomplete") and ps["attribution"] is None
          and sum("values" in x for x in said["fits"]) == part["made"])
    check("the restart of C1 is counted", sum(x["infrastructure_retries"] for x in said["fits"] if x["job"] == "C1") >= 1)
    check("after the merge the attempt is closed", "closed" in r.refused(["--stage", "merge", *base, *dirs]))
    check("the analysis refuses the smoke merge: it compares no trained arms", refuses_smoke(t / "merged" / "per_seed.json", r.freeze))
    fr = PW.draft()
    same = ran_out(study(fr, B), "C4")
    res = analysed(same, fr, t / "analysis")
    check("the analysis and the report on a simulated file with the same job states", same["jobs"] == ps["jobs"]
          and res["verdict"]["study"] == "informative" and (t / "analysis" / "per_seed.svg").exists())
    text = "".join(f.read_text() for f in [*t.glob("*.log"), *t.glob("*/logs/*"), *t.glob("*/config_*.json"), *t.glob("*/stats_*.json")])
    vals = fractions(dict(e=ps["environments"], d=[x.get("values") for x in said["fits"]], t=sel["tuning"]["points"]))
    check("no log holds a value of a trained arm or a rule", len(vals) > 100 and not any(f"{v:.{n}f}" in text for v in vals for n in (3, 4, 5)))
    check("no log names an outcome or a failure flag", not E0.leaks("".join(f.read_text() for f in [
        *(t / f"{j}.log" for j in ("E1a", "E2", "E1b", "C2", "C3", "C4")), *t.glob("C1.*.log"), *t.glob("*/logs/*")])))


def refuses_smoke(ps: Path, freeze: Path) -> bool:
    try:
        EA.main([str(ps), str(freeze), str(ps.parent / "no")])
    except PermissionError as e:
        return "smoke" in str(e) and not (ps.parent / "no").exists()
    return False


def fractions(x) -> set:
    """Every fractional number in a JSON value, larger than 1 in size (a small one could be anywhere in a log)."""
    if isinstance(x, dict):
        return set().union(*map(fractions, x.values())) if x else set()
    if isinstance(x, list):
        return set().union(*map(fractions, x)) if x else set()
    return {x} if isinstance(x, float) and x != round(x) and abs(x) > 1 else set()


def main() -> int:
    print("NOT A RESULT: rehearsal of the execution study under the test root (docs/exec-study-protocol.md, section 12, item 6)\n")
    with tempfile.TemporaryDirectory() as tmp:
        part1(Path(tmp) / "simulated")
        (Path(tmp) / "pipeline").mkdir()
        part2(Path(tmp) / "pipeline")
    print("\nall checks pass" if all(OK) else "\nA CHECK FAILED")
    return 0 if all(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
