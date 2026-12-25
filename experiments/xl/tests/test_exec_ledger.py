"""Ledger, budget plan and pod checkout of the execution study (docs/exec-study-plan.md, step 5; protocol,
section 10). Every ledger here is a file of the test's or of a temporary repository; no key of the study's
confirmation streams is derived."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from xl import exec_freeze as XF
from xl import exec_ledger as EL
from xl import exec_streams as ES
from xl import ledger as LG

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import exec_budget as BU  # noqa: E402

RATES = dict(usd_per_gpu_hour=0.89,
             sim_hours_per_s={"H": 6987.0, "F": 6501.0, "H-fixed": 6987.0, "F-belief": 6501.0})
FITS = {"E1a": 36, "E2": 36, "E1b": 36, "C1": 40, "C2": 40, "C3": 40, "C4": 30}


def _enter(path, usd, job=None, status="ok", outcome=None, run_id=None):
    """A billed run without a reservation: a row of the ledger's history."""
    LG.enter_billed(run_id or (f"exec-{job}" if job else "other"), job or "x", status, gpu_hours=usd / 0.89,
                    usd=usd, outcome=outcome, commit="abc", config=dict(job=job) if job else {}, seeds=[], data={},
                    reason="test" if outcome is None else None, path=path)


def _billed(path):
    return LG.budget(LG.read(path), 150.0)["billed_usd"]


def _run(path, plan, job, usd=None, fits=None, status="ok"):
    """Reserve a job as the plan has it and close it; billed: its estimate unless given."""
    r = EL.reserve_job(plan, job, commit="abc", path=path)
    assert r["reserve_usd"] == pytest.approx(plan["jobs"][job]["reservation_usd"])
    usd = plan["jobs"][job]["estimate_usd"] if usd is None else usd
    LG.close(r["row_id"], status, gpu_hours=usd / 0.89, usd=usd, path=path,
             outcome={"job": job} if fits is None else {"job": job, "fits_done": fits},
             reason=None if status == "ok" else "lost pod")
    return r


# ------------------------------------------------------------------------------------------------
# The programme
# ------------------------------------------------------------------------------------------------
def test_the_programmes_terms_and_paths():
    s, e = LG.programmes()[LG.SEARCH], EL.programme()
    assert (s.path, s.cap, s.reserve_factor, s.max_reservation) == (LG.DEFAULT_LEDGER, 1000.0, 2.0, None)
    assert (e.cap, e.reserve_factor, e.max_reservation) == (150.0, 1.25, 25.0)
    b = XF.constants()["budget"]  # ledger.py is loaded without the package: its terms are the freeze's
    assert (e.cap, e.reserve_factor, e.max_reservation) == (b["cap_usd"], b["reservation_factor"],
                                                            b["max_reservation_usd"])
    assert e.path == REPO / ES.LEDGER  # the ledger the opening is written to
    assert LG.is_production(e.path) and LG.is_production(s.path) and LG.is_production(None)
    assert LG.terms(e.path) == e and LG.terms(None) == s


def test_admission_at_the_caps_edge(tmp_path):
    g = dataclasses.replace(EL.programme(), path=tmp_path / "l.jsonl")
    p = g.path
    _enter(p, 130.0)
    kw = dict(config={}, seeds=[], data={}, commit="abc", programme=g)
    with pytest.raises(LG.BudgetExceeded):
        LG.reserve("over", "c", 16.01, **kw)  # 130 + 20.0125 > 150
    assert len(LG.read(p)) == 1
    r = LG.reserve("edge", "c", 16.0, gpus=1, **kw)  # 130 + 20 = 150; the programme gives the path too
    assert r["reserve_usd"] == 20.0 and r["admission"]["cap_usd"] == 150.0
    with pytest.raises(LG.BudgetExceeded):
        LG.reserve("more", "c", 0.01, **kw)
    assert LG.check_launch(r["row_id"], programme=g)["run_id"] == "edge"
    b = dict(r, run_id="b", row_id="b" * 32)  # admitted on another machine against the same history
    LG._write_line(p, json.dumps(b, sort_keys=True))
    with pytest.raises(LG.BudgetExceeded):
        LG.check_launch(b["row_id"], programme=g)


def test_a_reservation_holds_at_most_25_usd(tmp_path):
    g = dataclasses.replace(EL.programme(), path=tmp_path / "l.jsonl")
    r = LG.reserve("big", "c", 30.0, config={}, seeds=[], data={}, commit="abc", programme=g, gpus=3)
    assert r["reserve_usd"] == 25.0 and r["pod_timeout_min"] == int(25.0 / (3 * 0.89) * 60)
    assert LG.check_launch(r["row_id"], programme=g)["reserve_usd"] == 25.0
    LG._write_line(g.path, json.dumps(dict(r, run_id="h", row_id="h" * 32, reserve_usd=26.0)))  # written by hand
    with pytest.raises(LG.BudgetExceeded, match="may hold"):
        LG.check_launch("h" * 32, programme=g)


def test_the_studys_ledger_needs_origin_v2(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "results" / "exec-study").mkdir(parents=True)
    (repo / "x.py").write_text("x = 1\n")

    def git(*a):
        subprocess.run(["git", "-C", str(repo), *a], capture_output=True, check=True)

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    git("add", ".")
    git("commit", "-qm", "init")
    monkeypatch.setattr(LG, "REPO", repo)
    monkeypatch.setattr(LG, "DEFAULT_LEDGER", repo / "results" / "hrl-search" / "ledger.jsonl")
    plan = BU.make_plan("initial", [])
    with pytest.raises(PermissionError, match="origin/v2"):
        EL.reserve_job(plan, "E0", commit="abc")
    git("update-ref", "refs/remotes/origin/v2", "HEAD")
    r = EL.reserve_job(plan, "E0", commit="abc")
    assert (r["reserve_usd"], r["gpus"], r["run_id"]) == (5.0, 1, "exec-E0")
    with pytest.raises(PermissionError):  # unmerged rows: no second reservation
        EL.reserve_job(plan, "E1a", commit="abc")
    with pytest.raises(PermissionError, match="origin/v2"):  # and no pod before the merge
        LG.check_launch(r["row_id"], programme=EL.programme())
    git("add", "results/exec-study/ledger.jsonl")
    git("commit", "-qm", "reserve")
    git("update-ref", "refs/remotes/origin/v2", "HEAD")
    assert LG.check_launch(r["row_id"], programme=EL.programme())["run_id"] == "exec-E0"
    (repo / "results" / "exec-study" / "ledger.jsonl").write_text("")  # a checkout that lost the row
    assert LG.budget(LG.budget_rows(EL.programme().path), 150.0)["reserved_usd"] == 5.0


# ------------------------------------------------------------------------------------------------
# Jobs and plan
# ------------------------------------------------------------------------------------------------
def test_the_jobs_are_the_protocols():
    assert [j.name for j in EL.JOBS] == ["E0", "E1a", "E2", "E1b", "C1", "C2", "C3", "C4"]
    for name, n in FITS.items():
        fits = EL.BY_NAME[name].fits()
        assert len(fits) == n == XF.constants()["budget"]["jobs"][name]["fits"]
        assert len({json.dumps(f, sort_keys=True) for f in fits}) == n
    assert {f["seed"] for f in EL.BY_NAME["C4"].fits()} == set(ES.ATTRIBUTION_SEEDS)
    assert {f["seed"] for f in EL.BY_NAME["E1a"].fits()} == set(ES.TUNE_SEEDS)
    assert {(f["learning_rate"], f["horizon"]) for f in EL.BY_NAME["E2"].fits()} == \
        {(a, b) for a in (1e-4, 3e-4, 1e-3) for b in ("1.6", "5.6", "19.5")}
    assert [list(c) for c in EL.CUTS] == [["C4", "E1b"], ["C3", "E2"]] and EL.NEVER_CUT == ("C1", "C2")


def test_the_first_plan_reproduces_the_design_arithmetic():
    plan = BU.make_plan("initial", [])
    j = plan["jobs"]
    assert [round(j[n]["estimate_usd"], 1) for n in plan["order"]] == [4.0, 16.2, 16.2, 16.2, 18.0, 18.0, 18.0, 13.5]
    assert round(sum(e["estimate_usd"] for e in j.values()), 1) == 120.1  # 4 + 258 fits x 0.450
    assert [round(j[n]["reservation_usd"], 1) for n in plan["order"]] == [5.0, 20.2, 20.2, 20.2, 22.5, 22.5, 22.5,
                                                                         16.9]
    assert plan["cuts"] == [] and plan["confirmation_payable"] and plan["not_admissible_at_margin"] == []
    for name, n in FITS.items():
        sizes = [len(s) for s in j[name]["shards"]]
        assert j[name]["gpus"] == 3 and sum(sizes) == n and max(sizes) - min(sizes) <= 1
        price = plan["rates"]["usd_per_gpu_hour"]
        assert j[name]["max_minutes"] == LG.pod_minutes(j[name]["reservation_usd"], 3, price)["max_minutes"]
    assert plan == BU.make_plan("initial", []) and plan["sha256"] == EL.plan_digest(plan)
    assert plan["usd_per_fit"] == 0.45 and plan["cuts_made"] == []


def test_a_job_of_the_study_is_not_written_to_the_searchs_ledger():
    before = LG.DEFAULT_LEDGER.read_bytes()
    with pytest.raises(PermissionError, match="another programme"):
        EL.reserve_job(BU.make_plan("initial", []), "E0", commit="abc", path=LG.DEFAULT_LEDGER)
    assert LG.DEFAULT_LEDGER.read_bytes() == before


def test_an_altered_or_old_plan_reserves_nothing(tmp_path):
    p, f = tmp_path / "l.jsonl", tmp_path / "plan.json"
    plan = BU.make_plan("initial", [])
    f.write_text(json.dumps(plan))
    assert EL.load_plan(f) == plan
    bad = json.loads(json.dumps(plan))
    bad["jobs"]["E1a"]["estimate_usd"] = 1.0
    f.write_text(json.dumps(bad))
    with pytest.raises(PermissionError, match="digest"):
        EL.load_plan(f)
    with pytest.raises(PermissionError, match="digest"):
        EL.reserve_job(bad, "E1a", commit="abc", path=p)
    _run(p, plan, "E1a", usd=10.0, fits=20, status="failed")
    with pytest.raises(PermissionError, match="older"):
        EL.reserve_job(plan, "E1a", commit="abc", path=p)
    assert len(LG.read(p)) == 2


def test_a_job_that_ran_out_resumes_for_its_remaining_fits(tmp_path):
    p = tmp_path / "l.jsonl"
    plan = BU.make_plan("initial", [])
    _run(p, plan, "E0")
    _run(p, plan, "E1a", usd=10.0, fits=20, status="failed")
    again = BU.make_plan("after-E0", LG.read(p), RATES, plan)
    e = again["jobs"]["E1a"]
    assert e["fits_left"] == 16 and e["status"] == "to run"
    r = EL.reserve_job(again, "E1a", commit="abc", path=p)
    assert r["config"]["fits"] == 16 and r["config"]["plan_sha256"] == again["sha256"]
    held = BU.make_plan("after-E0", LG.read(p), RATES, plan)
    assert held["jobs"]["E1a"]["status"] == "reserved" and held["reserved_usd"] == pytest.approx(r["reserve_usd"])
    with pytest.raises(PermissionError, match="reserved"):
        EL.reserve_job(held, "E1a", commit="abc", path=p)
    LG.close(r["row_id"], "ok", gpu_hours=8.0, usd=7.2, outcome={"job": "E1a", "fits_done": 16}, path=p)
    assert EL.fits_left(LG.read(p), "E1a") == 0 and EL.is_done(LG.read(p), "E1a")
    with pytest.raises(ValueError, match="fits_done"):
        EL.fits_left(LG.read(p) + [dict(kind="exploration", status="ok", config={"job": "E2"},
                                        outcome={"fits_done": 37})], "E2")


def test_the_rates_are_scaled_by_what_was_billed(tmp_path):
    p = tmp_path / "l.jsonl"
    _, unit = BU.predicted(RATES)
    assert sum(unit[a] for a in ("H", "F")) / 2 == pytest.approx(28.82 / 64, rel=0.003)
    _enter(p, 36 * (unit["H"] + unit["F"]) / 2 * 1.3, "E1a", outcome={"job": "E1a"})
    _enter(p, 9.0, "E2", status="failed")  # billed, nothing completed: spend, not a rate
    assert BU.calibration(LG.read(p), unit) == pytest.approx(1.3)
    LG.correct(LG.read(p)[0]["row_id"], 36 * (unit["H"] + unit["F"]) / 2 * 0.1, "invoice", commit="abc", path=p)
    assert BU.calibration(LG.read(p), unit) == pytest.approx(1.4)
    for bad in (dict(RATES, usd_per_gpu_hour=0), dict(RATES, sim_hours_per_s={"H": 1.0})):
        with pytest.raises(ValueError):
            BU.predicted(bad)


# ------------------------------------------------------------------------------------------------
# The cuts, at each of the three checks
# ------------------------------------------------------------------------------------------------
# (check, jobs done, factor on the search's cost per fit, cuts; None: C1 and C2 cannot be paid)
DONE = {"after-E0": ("E0",), "after-E2": ("E0", "E1a", "E2"), "before-opening": ("E0", "E1a", "E2", "E1b")}
CASES = [("after-E0", 1.0, []), ("after-E0", 1.4, ["E1b", "C4"]), ("after-E0", 2.0, ["E2", "E1b", "C3", "C4"]),
         ("after-E0", 2.8, None),
         ("after-E2", 1.0, []), ("after-E2", 1.4, ["E1b", "C4"]), ("after-E2", 1.8, ["E1b", "C3", "C4"]),
         ("after-E2", 2.5, None),
         ("before-opening", 1.0, []), ("before-opening", 1.3, ["C4"]), ("before-opening", 1.5, ["C3", "C4"]),
         ("before-opening", 2.0, None)]


def _state(path, check, k):
    """A ledger with the jobs of a check done, and rates under which a fit costs k times the search's."""
    _, unit = BU.predicted(RATES)
    _enter(path, 4.0, "E0", outcome={})
    for job in DONE[check][1:]:  # billed at k times what the bench predicts: the measured rate
        arms = EL.BY_NAME[job].arms
        _enter(path, k * FITS[job] * sum(unit[a] for a in arms) / len(arms), job, outcome={})
    if check != "after-E0":
        return RATES
    return dict(RATES, sim_hours_per_s={a: v / k for a, v in RATES["sim_hours_per_s"].items()})


@pytest.mark.parametrize("check,k,cuts", CASES, ids=[f"{c}-{k}" for c, k, _ in CASES])
def test_the_cuts(tmp_path, check, k, cuts):
    p = tmp_path / "l.jsonl"
    rates = _state(p, check, k)
    plan = BU.make_plan(check, LG.read(p), rates, BU.make_plan("initial", []))
    for job in DONE[check]:
        assert plan["jobs"][job]["status"] == "done" and job not in plan["cuts"]
    assert plan["jobs"]["C1"]["status"] == plan["jobs"]["C2"]["status"] == "to run"  # never cut or shortened
    assert len(plan["jobs"]["C1"]["shards"][0]) == 14
    if cuts is None:
        assert not plan["confirmation_payable"] and plan["total_usd"] > 150
        with pytest.raises(LG.BudgetExceeded, match="not run"):
            EL.reserve_job(plan, "C1", commit="abc", path=p)
        return
    assert plan["cuts"] == cuts and plan["confirmation_payable"] and plan["total_usd"] <= 150
    assert plan["cuts_made"] == [c for c in ("C4", "C3") if c in cuts]
    XF.check(dict(XF.constants(), status="draft", protocol_sha256="0" * 64, code_sha256="0" * 64,
                  start=dict(applies="match", records={"x": "0" * 64}),
                  plan={k: plan[k] for k in ("sha256", "usd_per_fit", "cuts_made")}))  # the freeze takes it
    assert (plan["total_before_cuts_usd"] > 150) == bool(cuts)
    for job in cuts:
        with pytest.raises(PermissionError, match="cut"):
            EL.reserve_job(plan, job, commit="abc", path=p)
    # a cut stays cut, even where a later measurement would pay for it
    later = BU.make_plan("before-opening", LG.read(p)[:1], RATES, plan)
    assert set(later["cuts"]) == set(cuts)


def test_the_protocols_numbers_on_a_dearer_fit():
    """Section 10: where the cuts of the after-E0 check begin, and where the 25 USD limit binds, in multiples of 0.450."""
    e0 = [dict(kind="exploration", status="ok", run_id="exec-E0", row_id="e0", config=dict(job="E0"), outcome={}, usd=4.0)]
    flat = dict(usd_per_gpu_hour=0.89, sim_hours_per_s=dict.fromkeys(BU.ARMS, 1.0))
    unit = BU.predicted(flat)[1]["H"] / 0.450
    first = BU.make_plan("initial", [])

    def at(k):
        return BU.make_plan("after-E0", e0, dict(flat, sim_hours_per_s=dict.fromkeys(BU.ARMS, unit / k)), first)
    for k, below, above in ((1.143, [], ["E1b", "C4"]), (1.536, ["E1b", "C4"], ["E2", "E1b", "C3", "C4"])):
        assert at(k - 0.002)["cuts"] == below and at(k + 0.002)["cuts"] == above
    assert at(2.540)["confirmation_payable"] and not at(2.546)["confirmation_payable"]
    assert not at(1.110)["jobs"]["C1"]["reservation_capped"] and at(1.113)["jobs"]["C1"]["reservation_capped"]


def test_the_opening_needs_c1_and_c2_at_their_reservations(tmp_path):
    """Section 10: just before the opening, billed + open + 1.25 times both estimates within the cap."""
    p = tmp_path / "l.jsonl"
    rates, first = _state(p, "before-opening", 1.0), BU.make_plan("initial", [])
    need = 1.25 * sum(BU.make_plan("before-opening", LG.read(p), rates, first)["jobs"][j]["estimate_usd"] for j in ("C1", "C2"))
    _enter(p, 150.0 - need - _billed(p) - 0.01, status="failed")
    plan = BU.make_plan("before-opening", LG.read(p), rates, first)
    assert plan["confirmation_payable"] and plan["opening_level_usd"] == pytest.approx(149.99)
    _enter(p, 0.02, status="failed", run_id="more")
    plan = BU.make_plan("before-opening", LG.read(p), rates, first)
    assert plan["total_usd"] < 150 and set(plan["cuts"]) == {"C3", "C4"} and not plan["confirmation_payable"]
    with pytest.raises(LG.BudgetExceeded, match="not run"):
        EL.reserve_job(plan, "C1", commit="abc", path=p)
    assert BU.make_plan("after-E2", LG.read(p), rates, first)["confirmation_payable"]  # the other checks: the total alone


def test_later_checks_need_rates_and_the_previous_plan_and_nothing_is_cut_after_the_opening(tmp_path):
    first = BU.make_plan("initial", [])
    with pytest.raises(ValueError, match="previous"):
        BU.make_plan("after-E2", [], RATES)
    with pytest.raises(ValueError, match="rates"):
        BU.make_plan("after-E0", [])
    with pytest.raises(PermissionError, match="digest"):
        BU.make_plan("after-E0", [], RATES, dict(first, cuts=["C4"]))
    with pytest.raises(PermissionError, match="nothing is cut"):
        BU.make_plan("before-opening", [dict(kind="confirmation_open")], RATES, first)
    with pytest.raises(PermissionError, match="not open"):
        BU.make_plan("after-opening", [], RATES, first)


def test_after_the_opening_a_job_that_ran_out_is_reserved_again_and_nothing_is_cut(tmp_path):
    p = tmp_path / "l.jsonl"
    first = BU.make_plan("initial", [])
    _enter(p, 110.0, "E0", outcome={})
    LG.append(dict(kind="confirmation_open", run_id="exec-confirm", commit="abc", config={}, seeds=[], data={},
                   gpu_hours=None, outcome=None, status="opened"), p)
    _run(p, first, "C1", usd=18.0, fits=38, status="failed")  # two fits are left
    plan = BU.make_plan("after-opening", LG.read(p), RATES, first)
    e = plan["jobs"]["C1"]
    assert plan["cuts"] == [] and plan["total_usd"] > 150 and plan["confirmation_payable"]
    assert e["fits_left"] == 2 and e["gpus"] == 2
    assert e["estimate_usd"] > 2 * plan["usd_per_fit_by_arm"]["H"]  # the pod's margins do not shrink with the job
    per_fit_min = plan["usd_per_fit_by_arm"]["F"] / 0.89 * 60
    assert e["max_minutes"] >= per_fit_min
    assert EL.reserve_job(plan, "C1", commit="abc", path=p)["max_minutes"] == e["max_minutes"]
    with pytest.raises(LG.BudgetExceeded):  # admission alone decides
        EL.reserve_job(plan, "C2", commit="abc", path=p)


def test_every_remainder_gets_a_pod_that_can_be_launched():
    for job in EL.JOBS[1:]:
        for done in range(len(job.fits())):
            rows = [dict(kind="exploration", status="failed", config={"job": job.name}, row_id="r", usd=0.0,
                         outcome={"fits_done": done})]
            e = BU.make_plan("initial", rows)["jobs"][job.name]
            assert e["max_minutes"] >= LG.MIN_RUN_MIN and e["reservation_usd"] <= 25.0, (job.name, done)


# ------------------------------------------------------------------------------------------------
# The whole sequence of reservations
# ------------------------------------------------------------------------------------------------
def _study(path, over, lost=None):
    """The study as the plan of step 9 lays it out. A run costs `over` times what the protocol plans for it
    (the first plan's estimate, whatever later plans measure); the job `lost` is first billed its whole
    reservation without a fit, then run again."""
    plan = first = BU.make_plan("initial", [])
    ran = []
    for step in ("E0", "after-E0", "E1a", "E2", "after-E2", "E1b", "before-opening", "open", "C1", "C2", "C3",
                 "C4"):
        if step.startswith(("after", "before")):
            plan = BU.make_plan(step, LG.read(path), RATES, plan)
            assert plan["confirmation_payable"]
        elif step == "open":
            LG.append(dict(kind="confirmation_open", run_id="exec-confirm", commit="abc", config={}, seeds=[],
                           data={}, gpu_hours=None, outcome=None, status="opened"), path)
        elif plan["jobs"][step]["status"] != "cut":
            if step == lost:
                _run(path, plan, step, usd=plan["jobs"][step]["reservation_usd"], fits=0, status="failed")
            _run(path, plan, step, usd=over * first["jobs"][step]["estimate_usd"])
            ran.append(step)
        assert _billed(path) <= 150.0 + 1e-9
    return ran, plan["cuts"]


@pytest.mark.parametrize("over,lost,cuts", [
    (1.0, None, []), (1.0, "E1a", []), (1.0, "C1", []),
    (1.25, None, ["E1b", "C4"]), (1.25, "E1a", ["E1b", "C4"]), (1.25, "C1", ["E1b", "C4"])])
def test_the_planned_sequence_stays_under_the_cap(tmp_path, over, lost, cuts):
    ran, got = _study(tmp_path / "l.jsonl", over, lost)
    assert got == cuts and ran == [j.name for j in EL.JOBS if j.name not in cuts]


def test_without_cuts_25_percent_overruns_do_not_fit(tmp_path):
    """The last reservation of the uncut plan is refused (tools/exec_design.txt, part 4: 150.2 USD at its unrounded rate, 150.1
    at 0.450)."""
    g = dataclasses.replace(EL.programme(), path=tmp_path / "l.jsonl")
    plan = BU.make_plan("initial", [])
    for name in plan["order"][:-1]:
        _run(g.path, plan, name, usd=plan["jobs"][name]["reservation_usd"])
    assert _billed(g.path) + plan["jobs"]["C4"]["reservation_usd"] == pytest.approx(150.1, abs=0.1)
    with pytest.raises(LG.BudgetExceeded):
        EL.reserve_job(plan, "C4", commit="abc", path=g.path)


# ------------------------------------------------------------------------------------------------
# Command line, committed files, the pod's checkout
# ------------------------------------------------------------------------------------------------
def test_the_command_line(tmp_path, capsys):
    import hrl_ledger
    p, out, out2 = tmp_path / "l.jsonl", tmp_path / "plan.json", tmp_path / "plan2.json"
    assert BU.main(["--ledger", str(p), "plan", "--check", "initial", "--out", str(out)]) == 0
    assert f"plan sha256 {EL.load_plan(out)['sha256']}" in capsys.readouterr().out
    assert BU.main(["--ledger", str(p), "reserve", "--plan", str(out), "--job", "E0", "--commit", "abc"]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["reserve_usd"] == 5.0 and row["gpus"] == 1 and row["max_minutes"] == int(5 / 0.89 * 60) - 70
    (tmp_path / "rates.json").write_text(json.dumps(dict(RATES, sim_hours_per_s={a: 1500.0 for a in BU.ARMS})))
    assert BU.main(["--ledger", str(p), "plan", "--check", "after-E0", "--rates", str(tmp_path / "rates.json"),
                    "--previous", str(out), "--out", str(out2)]) == 2
    assert "CANNOT BE PAID" in capsys.readouterr().out
    assert hrl_ledger.LG.terms(EL.programme().path).cap == 150.0  # `hrl_ledger.py --ledger <study's> status`


def test_what_the_results_gitignore_lets_through():
    def ignored(rel):
        return subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", "--no-index", rel]).returncode == 0

    for rel in ("ledger.jsonl", "freeze.json", "selection.json", "plan-initial.json", "rates.json",
                "per_seed.json", "report.md", "analysis.json", "per_seed.svg", "disclosures.json",
                "per_seed-before-0123abcd.json", "report-before-0123abcd.md", "runs/e1a/summary.json", "runs/e1a/spend.jsonl",
                "runs/e1a/job.log", "runs/e1a/shard0.out", "runs/e1a/logs/shard0.log"):
        assert not ignored(f"results/exec-study/{rel}"), rel
    for rel in ("ledger.jsonl.lock", "raw/fit.pkl", "runs/e1a/raw/fit.pkl", "runs/e1a/repo-x.bundle",
                "scratch.json"):
        assert ignored(f"results/exec-study/{rel}"), rel


def test_a_pods_checkout_from_the_bundle_verifies_the_opening(tmp_path, monkeypatch):
    """The reason for `runpod_job.py --bundle`: in an archive of the commit `verify` refuses (no origin/v2); in
    the checkout made from the bundle the study's authorisation works."""
    spec = importlib.util.spec_from_file_location("runpod_job_for_test", REPO / "tools" / "runpod_job.py")
    J = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO / "tools"))
    spec.loader.exec_module(J)
    monkeypatch.setattr(ES, "ROOT", 0x7E57F)  # no key of the study exists here
    src, pod = tmp_path / "src", tmp_path / "pod"

    def write(rel, text):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(text)

    def merge():
        J.git(str(src), "add", "-A")
        J.git(str(src), "commit", "-qm", "x")
        J.git(str(src), "update-ref", "refs/remotes/origin/v2", "HEAD")

    subprocess.run(["git", "init", "-q", str(src)], check=True)
    J.git(str(src), "config", "user.email", "t@example.invalid")
    J.git(str(src), "config", "user.name", "t")
    monkeypatch.setattr(LG, "REPO", src)
    write("experiments/xl/xl/code.py", "x = 1\n")
    write(ES.PROTOCOL, "**Status: FROZEN on 2027-01-01.**\n")
    write(ES.SELECTION, '{"H": [0, 0]}')
    write(ES.LEDGER, "")
    write(".gitignore", "*.lock\n")
    write(ES.FREEZE, json.dumps(dict(protocol_sha256=ES._sha((src / ES.PROTOCOL).read_bytes()),
                                     code_sha256=ES.code_digest())))
    merge()
    auth = ES.open_attempt(open_the_confirmation=True)
    merge()
    sha = J.git(str(src), "rev-parse", "HEAD")
    J.make_bundle(str(src), sha, str(tmp_path / "repo.bundle"))
    subprocess.run(["bash", "-c", J.checkout_cmd(sha, str(tmp_path / "repo.bundle"), str(pod))], check=True,
                   capture_output=True)
    monkeypatch.setattr(LG, "REPO", pod)
    assert ES.study_auth() == auth and ES.verify(auth)["row_id"] == auth.row_id
    archive = tmp_path / "archive"
    archive.mkdir()
    subprocess.run(f"git -C {src} archive {sha} | tar -x -C {archive}", shell=True, check=True)
    monkeypatch.setattr(LG, "REPO", archive)
    with pytest.raises(PermissionError):
        ES.study_auth()
