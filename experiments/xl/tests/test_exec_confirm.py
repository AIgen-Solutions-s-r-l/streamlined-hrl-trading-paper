"""The sealed confirmation of the execution study (docs/exec-study-plan.md, step 7), as rehearsals: smoke scale, keys of
the test root, a test ledger, made-up selected points. No key of the study's confirmation is derived, `open_attempt` is
never called, and no trained arm is compared: outcomes are read only to see that they are hidden, or put in their place."""
from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT.parents[1] / "checks")]
import exec_budget as BU  # noqa: E402
import run_exec as E  # noqa: E402
from exec_confirm_driver import broken  # noqa: E402
from exec_confirm_smoke import made_up_selection, numbers  # noqa: E402
from test_exec_arms import START, T0, arm_of, cell  # noqa: E402
from xl import campaign as C  # noqa: E402
from xl import exec_analysis as EA  # noqa: E402
from xl import exec_arms as AR  # noqa: E402
from xl import exec_env as X  # noqa: E402
from xl import exec_ledger as EL  # noqa: E402
from xl import exec_streams as XS  # noqa: E402
from xl import ledger as LG  # noqa: E402
from xl import marms as MA  # noqa: E402
from xl import mtask as T  # noqa: E402

S0, S1 = XS.CONFIRM_SEEDS[:2]
JOBS = ("C1", "C2", "C3", "C4")
LOST = (S0, "F")  # the fit of C1 that diverges


@pytest.fixture(scope="module")
def draft():
    return E.draft_freeze(BU.make_plan("initial", []))


def selection_of(fr, value=lambda env, arm, lr, h, s: 50.0 + 1e4 * lr, jobs=("E1a", "E2", "E1b")):
    def recs(job):
        j, tu = fr["budget"]["jobs"][job], fr["tuning"]
        return [dict(env=j["env"], arm=a, learning_rate=lr, horizon=h, seed=s, is_bp=(v := value(j["env"], a, lr, h, s)),
                     diverged=v is None) for a in j["arms"] for lr in tu["learning_rates"] for h in tu["horizons_h"]
                for s in fr["seeds"]["tune"]]
    out = None
    for j in jobs:
        out = E.make_selection({j: recs(j)}, dict(passive_first=66.0, belief=50.0), fr, out)
    return out


# ------------------------------------------------------------------------------------------------
# The opening
# ------------------------------------------------------------------------------------------------
def plan_with(*cut):
    return dict(sha256="1" * 64, jobs={j: dict(status="cut" if j in cut else "to run") for j in EL.BY_NAME})


def test_the_opening_names_the_jobs_and_why_the_others_are_not_run(draft):
    s = selection_of(draft)
    assert E.opening_config(draft, s, plan_with()) == dict(jobs=list(JOBS), not_opened={}, dropped_arms=[], plan_sha256="1" * 64)
    assert E.opening_config(draft, s, plan_with("C4"))["not_opened"] == {"C4": "cut"}
    c = E.opening_config(draft, selection_of(draft, jobs=("E1a",)), plan_with("E1b", "C4", "E2", "C3"))
    assert c["jobs"] == ["C1", "C2"] and c["not_opened"] == {"C3": "cut", "C4": "cut"}

    def lost(env, arm):
        return selection_of(draft, lambda e, a, lr, h, s: None if (e, a) == (env, arm) else 50.0)
    c = E.opening_config(draft, lost("default", "F"), plan_with())
    assert c["jobs"] == ["C1", "C2", "C4"] and c["not_opened"] == {"C3": "no_eligible_point"}
    c = E.opening_config(draft, lost("positive", "F-belief"), plan_with())
    assert c["jobs"] == list(JOBS) and c["dropped_arms"] == ["F-belief"]
    fits = E.confirm_fits(draft, "C4", E.points_of(lost("positive", "F-belief"), draft, "C4"))
    assert len(fits) == 20 and {f["arm"] for f in fits} == {"H-fixed", "H-free"}


def test_an_opening_that_the_analysis_would_refuse_is_refused(draft):
    s = selection_of(draft)
    moved = copy.deepcopy(s)
    moved["tuning"]["selected"][0]["learning_rate"] = 1e-3
    for bad, plan, why in ((dict(s, stop="futility"), plan_with(), "stopped"), (moved, plan_with(), "analysis"),
                           (selection_of(draft, jobs=("E1a", "E2")), plan_with(), "neither cut nor selected"),
                           (s, plan_with("C1"), "never cut")):
        with pytest.raises(SystemExit, match=why):
            E.opening_config(draft, bad, plan)


def test_the_studys_opening_needs_a_current_plan_and_the_studys_files(draft, tmp_path, monkeypatch):
    """`open_attempt` is replaced: the study's ledger is not touched."""
    calls = []
    monkeypatch.setattr(E.XS, "open_attempt", lambda **k: calls.append(k) or SimpleNamespace(row_id="x"))
    monkeypatch.setattr(E, "read_selection", lambda a, sha: selection_of(draft))
    monkeypatch.setattr(E.LG, "budget_rows", lambda path=None: [])
    args = SimpleNamespace(smoke=False, ledger=None, freeze=LG.REPO / XS.FREEZE, selection=LG.REPO / XS.SELECTION,
                           open_the_confirmation=True)
    done = dict(plan_with(), check="before-opening", confirmation_payable=True, cap_usd=150.0, billed_usd=0.0, reserved_usd=0.0)
    for plan, why in ((None, "before-opening"), (dict(done, check="after-E2"), "before-opening"),
                      (dict(done, confirmation_payable=False), "before-opening"), (dict(done, billed_usd=1.0), "older")):
        with pytest.raises(SystemExit, match=why):
            E.open_confirmation(args, draft, "0" * 64, plan)
    with pytest.raises(SystemExit, match="reads results/exec-study/freeze.json"):
        E.open_confirmation(SimpleNamespace(**dict(vars(args), freeze=tmp_path / "f.json")), draft, "0" * 64, done)
    with pytest.raises(SystemExit, match="--ledger"):
        E.open_confirmation(SimpleNamespace(**dict(vars(args), ledger=tmp_path / "l")), draft, "0" * 64, done)
    assert not calls
    E.open_confirmation(args, draft, "0" * 64, done)
    assert calls == [dict(open_the_confirmation=True, config=E.opening_config(draft, selection_of(draft), done))]


def test_the_fits_are_the_ledgers_with_the_selected_points(draft):
    s = selection_of(draft)
    for j in JOBS:
        fits = E.confirm_fits(draft, j, E.points_of(s, draft, j))
        assert [{k: f[k] for k in ("env", "arm", "seed")} for f in fits] == EL.BY_NAME[j].fits()
        assert all((f["learning_rate"], f["horizon"]) == (1e-4, "1.6") for f in fits)
    with pytest.raises(SystemExit):
        E.points_of(s, draft, "E1a")


def test_only_the_cap_gives_a_job_up(draft, tmp_path):
    p = tmp_path / "ledger.jsonl"
    rates = dict(usd_per_gpu_hour=0.9, sim_hours_per_s=dict.fromkeys(("H", "F", "H-fixed", "F-belief"), 7000.0))
    before = BU.make_plan("initial", [])
    auth = XS.open_rehearsal(p, config=dict(jobs=list(JOBS)))

    def bill(job, usd, n):
        j = EL.BY_NAME[job]
        LG.enter_billed(j.run_id, job, "ok", gpu_hours=1.0, usd=usd, outcome=dict(job=job, fits_done=n), commit="x",
                        config=dict(job=job), seeds=[], data={}, path=p)

    def give_up(job="C4"):
        E.abandon(SimpleNamespace(smoke=True, ledger=p, job=job), draft, BU.make_plan("after-opening", LG.read(p), rates, before))
    bill("C1", 20.0, 40)
    with pytest.raises(SystemExit, match="still fits"):
        give_up()
    bill("C2", 115.0, 40)
    held = LG.reserve("other", "x", 0.1, config={}, seeds=[], data={}, commit="x", path=p)
    with pytest.raises(SystemExit, match="reservation is open"):
        give_up()
    LG.cancel(held["row_id"], "test", path=p)
    with pytest.raises(SystemExit):
        give_up("E1a")
    assert not E.given_up(LG.read(p), "C4", auth.row_id)
    give_up()
    rows = LG.read(p)
    assert E.given_up(rows, "C4", auth.row_id) and not E.given_up(rows, "C3", auth.row_id)
    assert rows[-1]["usd"] == 0 and rows[-1]["status"] == "abandoned" and rows[-1]["config"]["job"] == "C4"
    with pytest.raises(SystemExit, match="already"):
        give_up()
    # a later reservation takes it back, and a pod that did not start is not a lack of budget
    again = LG.reserve("exec-C4", "C4", 0.1, config=dict(job="C4"), seeds=[], data={}, commit="x", path=p)
    assert not E.given_up(LG.read(p), "C4", auth.row_id)
    LG.cancel(again["row_id"], "the pod did not start", path=p)
    assert not E.given_up(LG.read(p), "C4", auth.row_id)


@pytest.mark.parametrize("why", ["futility", "no_eligible_point", "not_paid"])
def test_a_study_that_stopped_before_the_opening_has_its_record(draft, tmp_path, monkeypatch, why):
    monkeypatch.setattr(E.XS, "_rows", lambda: [])
    monkeypatch.setattr(E, "check_plan_current", lambda *a: None)
    value = {"futility": lambda *a: 66.0, "no_eligible_point": lambda e, a, *k: None if a == "H" else 50.0}.get(why)
    s = dict(selection_of(draft, *([value] if value else []), jobs=("E1a",)), kind="study", freeze_sha256="0" * 64)
    f = tmp_path / "selection.json"
    E.put_json(f, s)
    args = SimpleNamespace(smoke=False, ledger=None, selection=f, freeze=None, out=tmp_path / "o", runs=[])
    monkeypatch.setattr(E.EA, "validate", lambda ps, fr, v=EA.validate: v(dict(ps, kind="simulated"), fr))  # the freeze is a draft
    if why == "not_paid":
        with pytest.raises(SystemExit, match="nothing says"):
            E.merge(args, draft, "0" * 64, None)
    E.merge(args, draft, "0" * 64, dict(confirmation_payable=False))
    ps = json.loads((args.out / "per_seed.json").read_text())
    assert ps["stop"] == why and ps["kind"] == "confirmation" and set(ps["jobs"].values()) == {"not_opened"}
    assert (args.out / "disclosures.json").exists()


# ------------------------------------------------------------------------------------------------
# What the confirmation measures
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["H", "F"])
def test_the_other_signal_changes_what_is_shown_and_not_the_surcharge(name):
    pe, be, ep = cell()
    arm, key = arm_of(name, be.n, T0, START), jax.random.PRNGKey(0)
    params = MA.make_init(arm)(jax.random.PRNGKey(1), 1e-3)[0]
    pos, neg = X.ENVS["positive"], X.ENVS["negative"]

    def go(fn):
        return jax.tree_util.tree_map(np.asarray, jax.jit(fn)(params, ep, key))
    own, m = go(AR.make_measured_eval(arm, pos, be, pe))
    other, mo = go(AR.make_measured_eval(arm, pos, be, pe, neg))
    plain, there = go(AR.make_eval(arm, pos, be, pe)), go(AR.make_eval(arm, neg, be, pe))
    np.testing.assert_allclose(own.parents.S, plain.parents.S, rtol=1e-5, atol=1e-2)
    # the two controls share cycle and surcharge: the positive with the other signal is the negative control
    np.testing.assert_allclose(other.parents.S, there.parents.S, rtol=1e-5, atol=1e-2)
    np.testing.assert_allclose(other.parents.state, there.parents.state, rtol=1e-5, atol=1e-2)
    assert not np.allclose(own.parents.mkt_filled, other.parents.mkt_filled, rtol=1e-6)
    for out, x in ((own, m), (other, mo)):  # the share from fills and cycle, against the booked surcharge
        np.testing.assert_allclose(x["expensive"] * pos.kappa * 1e-4, out.parents.state.sum((1, 2)), rtol=1e-4)
    if name == "F":
        assert set(m) == {"expensive"}
        return
    choice = own.steps.rem_pos[:, :, 0] & ~own.steps.is_dl[:, :, None]  # something left at the start of the hour
    b = np.stack([X.observe(pos, k, be.rc.horizon).b for k in ep.key])[:, :, None]
    for side, on in (("above", b > 0.5), ("below", b < 0.5)):
        assert np.array_equal(m[f"upper_{side}_n"], (choice & on).sum((1, 2)))
        assert (m[f"upper_{side}"] > 0).all() and (m[f"upper_{side}"] < m[f"upper_{side}_n"]).all()


# ------------------------------------------------------------------------------------------------
# A rehearsal: C1 (with a fit that diverges, and without), C2, C3, C4
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def runs(draft, tmp_path_factory):
    """The four jobs, each in a process of its own, and C1 once more without the divergence."""
    d = tmp_path_factory.mktemp("sealed")
    freeze, sel, ledger = d / "freeze.json", d / "selection.json", d / "ledger.jsonl"
    E.put_json(freeze, draft)
    small = E.load_freeze(freeze, smoke=True)
    E.put_json(sel, made_up_selection(E, small, freeze))
    base = ["--smoke", "--freeze", str(freeze), "--selection", str(sel), "--ledger", str(ledger)]
    assert E.main(["--stage", "open", *base]) == 0
    ps = {}
    for name in (*JOBS, "plain"):
        job = "C1" if name == "plain" else name
        cmd = [ROOT / "tests" / "exec_confirm_driver.py", *LOST] if name == "C1" else [ROOT / "run_exec.py"]
        with open(d / f"{name}.log", "w") as h:
            ps[name] = subprocess.Popen([sys.executable, *map(str, cmd), "--stage", "confirm", "--job", job, *base, "--out",
                                         str(d / name)], cwd=ROOT, stdout=h, stderr=subprocess.STDOUT,
                                        env=dict(os.environ, JAX_PLATFORMS="cpu", LAUNCH_ID="one"))
    codes = {n: p.wait() for n, p in ps.items()}
    assert not any(codes.values()), {n: (d / f"{n}.log").read_text()[-1500:] for n, c in codes.items() if c}
    return SimpleNamespace(d=d, fr=small, freeze=freeze, sel=sel, ledger=ledger, sha=E.XF.sha256(freeze))


@pytest.fixture(scope="module")
def worlds(runs):
    auth = XS.rehearsal_auth(runs.ledger)
    return {e: E.World(runs.fr, e, True, auth) for e in ("positive", "negative", "default")}


@pytest.fixture
def merge(runs, worlds, tmp_path, monkeypatch):
    """merge(**{job: directory}) -> (per_seed, disclosures), on a copy of the ledger, so that it can be done again."""
    monkeypatch.setattr(E, "World", lambda fr, env, smoke, auth: worlds[env])
    shutil.copy(runs.ledger, tmp_path / "ledger.jsonl")
    out = tmp_path / "merged"

    def go(**dirs):
        dirs = {**{j: runs.d / j for j in JOBS}, **dirs}
        args = SimpleNamespace(smoke=True, ledger=tmp_path / "ledger.jsonl", freeze=runs.freeze, selection=runs.sel, out=out,
                               runs=[d for d in dirs.values() if d])
        E.merge(args, runs.fr, runs.sha, None)
        return [json.loads((out / f"{n}.json").read_text()) for n in ("per_seed", "disclosures")]
    go.ledger, go.out = tmp_path / "ledger.jsonl", out
    return go


def accepted(ps, fr, monkeypatch):
    """The analysis accepts the file's form (as a simulated one, on the smoke freeze). It computes nothing."""
    monkeypatch.setattr(EA.FZ, "check", lambda fr: None)
    EA.validate(dict(ps, kind="simulated"), fr)


def fit_file(d, seed, arm):
    return next((d / "raw").glob(f"fit_*_{arm}_*_s{seed}.pkl"))


def small_files(d, name):
    return "".join(p.read_text() for p in [d / f"{name}.log", *(d / name / "logs").glob("*"), *(d / name).glob("*.json")])


def test_the_keys_are_the_test_roots_and_each_seed_has_its_own(runs, worlds):
    w = worlds["positive"]
    ids = [ds.ident() for s in (S0, S1) for ds in (w.pool(s), w.evaluation_set(s))]
    assert {i["root"] for i in ids} == {XS.TEST_ROOT} and [i["stream"] for i in ids[:2]] == ["confirm_train", "confirm_eval"]
    assert len({(i["stream"], i["sub"]) for i in ids}) == 4
    for f in (w.pool, w.evaluation_set, lambda s: w.policy_key(s, "H")):
        with pytest.raises(PermissionError):
            f(XS.CONFIRM_SEEDS[5])  # not of this rehearsal
    with pytest.raises(PermissionError, match="rehearsal"):
        E.World(runs.fr, "positive", False, w.auth)


def test_no_log_holds_an_outcome_or_a_flag(runs, merge):
    ps, said = merge()
    vals = numbers(dict(e=ps["environments"], a=ps["attribution"]))
    logs = [C.load(f)["logs"] for j in (*JOBS, "plain") for f in (runs.d / j / "raw").glob("fit_*.pkl")]
    vals |= {float(lg["train_is_bp"]) for x in logs for lg in x if np.isfinite(lg["train_is_bp"])}
    text = "".join(small_files(runs.d, n) for n in (*JOBS, "plain"))
    assert len(vals) > 100
    for v in vals:
        for n in (3, 4, 5):
            assert not re.search(rf"(?<![\d.]){re.escape(f'{v:.{n}f}')}(?!\d)", text), "an outcome is in a log"
    assert not re.search(r"diverg|nonfinite|non-finite|is_bp|gross|flag|\bnan\b|warning|stand", text.lower())


def test_a_diverged_fit_looks_like_any_other_from_outside(runs):
    def lines(name):
        t = (runs.d / f"{name}.log").read_text() + (runs.d / name / "logs" / "xl_shard0.log").read_text()
        return re.sub(r"\[\d{4}-[^\]]*\]|[\d,]+(?= simulated)|[0-9a-f]{64}", "#", t).splitlines()
    assert lines("C1") == lines("plain") and len(lines("C1")) > 12
    stats = [json.loads((runs.d / n / "stats_shard0_one.json").read_text())["fits"] for n in ("C1", "plain")]
    assert [set(a) for a in stats[0]] == [set(b) for b in stats[1]] and all(f["sim_hours_per_s"] > 0 for f in stats[0])
    assert sorted(p.name for p in (runs.d / "C1" / "raw").iterdir()) == sorted(p.name for p in (runs.d / "plain" / "raw").iterdir())
    a, b = (C.load(fit_file(runs.d / n, *LOST)) for n in ("C1", "plain"))
    assert a["diverged"] and a["divergence"]["update"] == 0 and not b["diverged"]
    assert len(a["logs"]) == len(b["logs"]) == 2 and a["tape"] == b["tape"]  # every update was run, on the same episodes
    shapes = [jax.tree_util.tree_map(np.shape, {k: x[k] for k in ("params", "logs", "evaluation", "other_signal")}) for x in (a, b)]
    assert shapes[0] == shapes[1]
    assert not E.R._finite_tree(a["params"])


def test_the_merge_gives_the_file_the_analysis_reads(runs, merge, draft, monkeypatch):
    ps, said = merge()
    assert ps["kind"] == "smoke" and set(ps["jobs"].values()) == {"complete"} and ps["opening"]["jobs"] == list(JOBS)
    with pytest.raises(PermissionError, match="smoke"):
        EA.analyse(ps, draft)
    accepted(ps, runs.fr, monkeypatch)
    pos = ps["environments"]["positive"]
    f = pos["arms"]["F"]
    assert f["diverged"] == [True, False] and f["is_bp"][0] == pos["references"]["immediate"][0]
    assert f["cost_bp"][0] is None and f["other_signal_is_bp"][0] is None and f["by_deadline_bp"]["24"][0] is None
    assert not any(pos["arms"]["H"]["diverged"]) and set(ps["attribution"]["arms"]) == set(XS.ATTRIBUTION_ARMS)
    # the IS of a fit is that of its record, on its own seed's set
    r = C.load(fit_file(runs.d / "C1", S1, "H"))
    assert pos["arms"]["H"]["is_bp"][1] == E.is_bp(r["evaluation"]) != E.is_bp(r["other_signal"])
    assert pos["arms"]["H"]["other_signal_is_bp"][1] == E.is_bp(r["other_signal"])
    # disclosed: every fit, the three causes apart; no value of a complete job
    assert len(said["fits"]) == 18 and not any("values" in x for x in said["fits"]) and said["note"] == E.NOTE
    lost = [x for x in said["fits"] if x["diverged"]]
    assert [(x["job"], x["seed"], x["arm"]) for x in lost] == [("C1", *LOST)] and lost[0]["infrastructure_retries"] == 0
    name = fit_file(runs.d / "C1", *LOST).name
    assert said["files"]["C1"][name] == E.XF.sha256(runs.d / "C1" / "raw" / name)


def test_there_is_one_merge(runs, merge):
    merge()
    row = LG.read(merge.ledger)[-1]
    assert row["kind"] == "confirmation_result" and row["outcome"]["per_seed_sha256"] == E.XF.sha256(merge.out / "per_seed.json")
    assert numbers(row) == set()
    with pytest.raises(PermissionError, match="closed"):
        merge()
    args = SimpleNamespace(smoke=True, ledger=merge.ledger, freeze=runs.freeze, selection=runs.sel, job="C1", out=runs.d / "no")
    with pytest.raises(PermissionError, match="closed"):
        E.confirm(args, runs.fr, runs.sha, dict(launch_id="late", reservation=None), 0, 1)
    assert not (runs.d / "no").exists()


def refused(merge, **dirs) -> str:
    with pytest.raises(SystemExit) as e:
        merge(**dirs)
    assert not merge.out.exists() and LG.read(merge.ledger)[-1]["kind"] == "confirmation_open"
    return str(e.value)


def test_a_missing_seed_blocks_the_merge_before_any_result_is_read(runs, merge, tmp_path, monkeypatch):
    t = tmp_path / "C2"
    shutil.copytree(runs.d / "C2", t)
    fit_file(t, S1, "H").unlink()
    monkeypatch.setattr(E.C, "load", lambda p: pytest.fail(f"{p} was read"))
    assert re.search(r"missing:\nC2: fit_negative_H_\S+_s2100001.pkl$", refused(merge, C2=t))
    (t / "raw" / f"references_s{S0}.pkl").unlink()
    assert "2 planned files" in refused(merge, C2=t)
    assert "C3: no run" in refused(merge, C3=None)


def test_a_changed_record_is_refused(runs, merge, tmp_path):
    def with_change(name, seed, arm, change, job="C1"):
        t = tmp_path / name
        shutil.copytree(runs.d / job, t)
        p = fit_file(t, seed, arm)
        r = C.load(p)
        change(r)
        C.save(r, p)
        return refused(merge, **{job: t})

    def cheaper(r):
        r["evaluation"]["parents"]["S"] = r["evaluation"]["parents"]["S"] - 100.0
    assert "training pool" in with_change("tape", S1, "F", lambda r: r["tape"].update(q="0" * 64))
    assert "training pool" in with_change("signal", S1, "H", lambda r: r["tape"].update(y="0" * 64))
    assert "flags" in with_change("hidden", *LOST, lambda r: r.update(diverged=False, divergence={}))
    assert "flags" in with_change("claimed", S1, "H", lambda r: r.update(diverged=True, divergence=dict(update=1)))
    assert "parts check" in with_change("cost", S1, "H", cheaper)
    assert "another fit" in with_change("seed", S1, "H", lambda r: r["ident"].update(seed=S0))
    assert "keys" in with_change("set", S1, "H", lambda r: r["other_signal"].update(keys=r["other_signal"]["keys"][::-1]))
    t = tmp_path / "manifest"
    shutil.copytree(runs.d / "C3", t)
    man = json.loads((t / "manifest.json").read_text())
    (t / "manifest.json").write_text(json.dumps(dict(man, opening="another")))
    assert "another experiment: ['opening']" in refused(merge, C3=t)


def give_up(ledger, job, done=0):
    j = EL.BY_NAME[job]
    if done:
        LG.enter_billed(j.run_id, job, "failed", gpu_hours=1.0, usd=1.0, outcome=dict(job=job, fits_done=done), commit="x",
                        config=dict(job=job), seeds=[], data={}, path=ledger)
    LG.enter_billed(j.run_id, job, "abandoned", gpu_hours=0.0, usd=0.0, outcome=None, reason="cap", commit="x",
                    config=dict(job=job), seeds=[], data={}, path=ledger)


def test_a_job_the_budget_ended_is_incomplete_and_its_fits_are_disclosed(runs, merge, tmp_path, monkeypatch):
    t = tmp_path / "C3"
    shutil.copytree(runs.d / "C3", t)
    fit_file(t, S1, "F").unlink()
    assert "missing" in refused(merge, C3=t)
    give_up(merge.ledger, "C3", done=3)
    with pytest.raises(SystemExit, match="pass its run"):
        merge(C3=None)
    ps, said = merge(C3=t)
    accepted(ps, runs.fr, monkeypatch)
    assert ps["jobs"] == dict(C1="complete", C2="complete", C3="incomplete", C4="complete") and "default" not in ps["environments"]
    shown = [x for x in said["fits"] if "values" in x]
    assert len(shown) == 3 and {x["job"] for x in shown} == {"C3"} and all(math.isfinite(x["values"]["is_bp"]) for x in shown)
    assert set(said["unused_references"]["C3"]) == {str(S0), str(S1)}


# ------------------------------------------------------------------------------------------------
# A repair of the merge (protocol, section 11)
# ------------------------------------------------------------------------------------------------
def repair_setup(runs, merge, tmp_path, monkeypatch, worlds, closed=JOBS):
    """The rehearsal's ledger with closed runs, and the freeze of a repaired code at the place of the old one. Returns
    (args of a stage, a function that makes the code another one)."""
    auth = XS.rehearsal_auth(merge.ledger)
    freeze, sel = tmp_path / "freeze.json", tmp_path / "selection.json"
    shutil.copy(runs.freeze, freeze)
    shutil.copy(runs.sel, sel)
    text = merge.ledger.read_text().replace(str(runs.freeze.resolve()), str(freeze.resolve())).replace(
        str(runs.sel.resolve()), str(sel.resolve()))
    merge.ledger.write_text(text)
    for j in closed:
        r = LG.reserve(f"exec-{j}", j, 0.1, config=dict(job=j), seeds=[], data={}, commit="x", path=merge.ledger)
        LG.close(r["row_id"], "ok", gpu_hours=0.0, usd=0.0, outcome=dict(E.status(runs.d / j, None), fits_done=len(EL.BY_NAME[j].fits())),
                 path=merge.ledger)
    old = auth.code_sha256
    monkeypatch.setattr(E, "World", lambda fr, env, smoke, auth: (setattr(worlds[env], "auth", auth), worlds[env])[1])

    def change(code):
        monkeypatch.setattr(XS, "code_digest", lambda: code)
        freeze.write_text(re.sub(r'("code_sha256": ")[0-9a-f]{64}', rf"\g<1>{code}", freeze.read_text()))
    args = SimpleNamespace(smoke=True, ledger=merge.ledger, freeze=freeze, selection=sel, out=merge.out, reason="a test's",
                           runs=[runs.d / j for j in JOBS])
    return args, change, old


def files_of(args):
    return {n: json.loads((args.out / f"{n}.json").read_text()) for n in ("per_seed", "disclosures")}


@pytest.fixture
def restored(worlds):
    auths = {e: w.auth for e, w in worlds.items()}
    yield
    for e, w in worlds.items():
        w.auth = auths[e]


def test_a_repair_row_lets_the_merge_run_again_on_unchanged_files(runs, merge, worlds, tmp_path, monkeypatch, restored):
    args, change, old = repair_setup(runs, merge, tmp_path, monkeypatch, worlds)

    def again():
        E.merge(args, runs.fr, E.XF.sha256(args.freeze), None)
    again()
    first, freeze0 = files_of(args), E.XF.sha256(args.freeze)
    change("a" * 64)
    with pytest.raises(PermissionError, match="closed"):  # a repaired code without its row
        again()
    E.repair(args, runs.fr)
    row = LG.read(args.ledger)[-1]
    assert row["kind"] == "merge_repair" and set(row["files"]) == set(JOBS) and numbers(row) == set()
    assert (row["replaced"]["code_sha256"], row["repaired"]["code_sha256"]) == (old, "a" * 64)
    with pytest.raises(SystemExit, match="repair of the merge was recorded"):
        monkeypatch.setattr(E, "check_plan_current", lambda *a: None)
        E.abandon(SimpleNamespace(**dict(vars(args), job="C4")), runs.fr, dict(jobs={}))
    again()
    second = files_of(args)
    assert second["per_seed"] == first["per_seed"] and second["per_seed"]["freeze_sha256"] == freeze0
    assert [r["row_id"] for r in second["disclosures"]["repairs"]] == [row["row_id"]] and first["disclosures"]["repairs"] == []
    kept = args.out / f"disclosures-before-{row['row_id'][:8]}.json"
    assert json.loads(kept.read_text()) == first["disclosures"]
    with pytest.raises(PermissionError, match="closed"):  # the repaired merge closes the attempt again
        again()
    change("b" * 64)  # and a second repair follows from the first
    E.repair(args, runs.fr)
    again()
    assert [r["repaired"]["code_sha256"][0] for r in XS.repairs(LG.read(args.ledger))] == ["a", "b"]


def test_no_fit_is_made_again_in_a_closed_job(runs, merge, worlds, tmp_path, monkeypatch, restored):
    """A merge that failed may have read them, and leaves no row."""
    args, *_ = repair_setup(runs, merge, tmp_path, monkeypatch, worlds)
    late = SimpleNamespace(**dict(vars(args), job="C1", out=tmp_path / "late"))
    with pytest.raises(SystemExit, match="closed with all its fits"):
        E.confirm(late, runs.fr, E.XF.sha256(args.freeze), dict(launch_id="late", reservation=None), 0, 1)
    assert not late.out.exists()


def test_a_repair_before_the_merge_has_finished(runs, merge, worlds, tmp_path, monkeypatch, restored):
    args, change, _ = repair_setup(runs, merge, tmp_path, monkeypatch, worlds)
    change("a" * 64)
    with pytest.raises(PermissionError, match="changed since the opening"):
        E.merge(args, runs.fr, E.XF.sha256(args.freeze), None)
    E.repair(args, runs.fr)
    E.merge(args, runs.fr, E.XF.sha256(args.freeze), None)
    assert set(files_of(args)["per_seed"]["jobs"].values()) == {"complete"}


def test_no_repair_while_a_job_is_open(runs, merge, worlds, tmp_path, monkeypatch, restored):
    """After the row nothing is fitted, so a job that still lacks a fit could never be merged."""
    args, change, _ = repair_setup(runs, merge, tmp_path, monkeypatch, worlds)
    change("a" * 64)
    part = tmp_path / "C3"
    shutil.copytree(runs.d / "C3", part)
    fit_file(part, S1, "F").unlink()
    args.runs[2] = part
    with pytest.raises(SystemExit, match="C3: fit_default_F"):
        E.repair(args, runs.fr)
    assert LG.read(args.ledger)[-1]["kind"] != "merge_repair"


def test_a_file_that_changed_after_the_close_is_not_merged(runs, merge, worlds, tmp_path, monkeypatch, restored):
    args, *_ = repair_setup(runs, merge, tmp_path, monkeypatch, worlds)
    bad = tmp_path / "C2"
    shutil.copytree(runs.d / "C2", bad)
    f = fit_file(bad, S1, "H")
    x = C.load(f)
    x["meta"]["train_s"] += 1.0
    C.save(x, f)
    args.runs[1] = bad
    with pytest.raises(PermissionError, match="C2: the files"):
        E.merge(args, runs.fr, E.XF.sha256(args.freeze), None)
    assert not args.out.exists()


def test_after_a_repair_nothing_is_fitted_or_evaluated(runs, merge, worlds, tmp_path, monkeypatch, restored):
    args, change, old = repair_setup(runs, merge, tmp_path, monkeypatch, worlds)
    change("a" * 64)
    E.repair(args, runs.fr)
    sha = E.XF.sha256(args.freeze)
    late = SimpleNamespace(**dict(vars(args), job="C1", out=tmp_path / "late"))
    with pytest.raises(PermissionError, match="only the stages that read results"):
        E.confirm(late, runs.fr, sha, dict(launch_id="late", reservation=None), 0, 1)
    assert not late.out.exists()
    auth = XS.rehearsal_auth(args.ledger, reading=True)
    ds = XS.ExecDataSet("e", "confirm_eval", S0, "confirm", 4, 2, auth)
    ds.block(0)  # the merge compares episode keys
    with pytest.raises(PermissionError, match="no training path"):
        XS.ExecDataSet("t", "confirm_train", S0, "confirm", 4, 2, auth).block(0)
    with pytest.raises(PermissionError, match="no policy"):
        XS.stream_key("policy", (S0, "H"), "confirm", auth)
    w = E.World(runs.fr, "positive", True, auth)
    with pytest.raises(PermissionError, match="nothing is fitted"):
        w.block(ds, 0)
    with pytest.raises(PermissionError):
        E.fit(w, C.Ctx(out=tmp_path / "f", scale=None), E.confirm_fits(runs.fr, "C1", E.points_of(
            json.loads(args.selection.read_text()), runs.fr, "C1"))[0], "m", dict(launch_id="a", reservation=None))
    change(old)  # with the opening's code back, too
    with pytest.raises(PermissionError, match="only the stages that read results"):
        XS.rehearsal_auth(args.ledger)


def test_a_repair_is_refused_on_changed_files_or_another_freeze(runs, merge, worlds, tmp_path, monkeypatch, restored):
    args, change, _ = repair_setup(runs, merge, tmp_path, monkeypatch, worlds, closed=("C1", "C2", "C3"))
    n = len(LG.read(args.ledger))
    with pytest.raises(PermissionError, match="nothing to repair"):
        E.repair(args, runs.fr)
    change("a" * 64)
    with pytest.raises(PermissionError, match="C4: no closing row"):
        E.repair(args, runs.fr)
    r = LG.reserve("exec-C4", "C4", 0.1, config=dict(job="C4"), seeds=[], data={}, commit="x", path=args.ledger)
    LG.close(r["row_id"], "ok", gpu_hours=0.0, usd=0.0, outcome=dict(E.status(runs.d / "C4", None), fits_done=30), path=args.ledger)
    n = len(LG.read(args.ledger))
    with pytest.raises(SystemExit, match="C4: no run"):
        E.repair(SimpleNamespace(**dict(vars(args), runs=args.runs[:3])), runs.fr)
    bad = tmp_path / "C2"
    shutil.copytree(runs.d / "C2", bad)
    f = fit_file(bad, S1, "H")
    x = C.load(f)
    x["meta"]["train_s"] += 1.0
    C.save(x, f)
    changed = [bad if d.name == "C2" else d for d in args.runs]
    with pytest.raises(PermissionError, match="C2: the files"):
        E.repair(SimpleNamespace(**dict(vars(args), runs=changed)), runs.fr)
    good = args.freeze.read_text()
    args.freeze.write_text(good.replace('"alpha": 0.05', '"alpha": 0.10'))
    with pytest.raises(PermissionError, match="more than its two digests"):
        E.repair(args, runs.fr)
    args.freeze.write_text(good)
    assert len(LG.read(args.ledger)) == n
    E.repair(args, runs.fr)
    sha = E.XF.sha256(args.freeze)
    with pytest.raises(SystemExit, match="not those the repair names"):  # a fit file that changed after the row
        E.merge(SimpleNamespace(**dict(vars(args), runs=changed)), runs.fr, sha, None)
    change("c" * 64)  # a third code
    with pytest.raises(PermissionError):
        E.merge(args, runs.fr, E.XF.sha256(args.freeze), None)
    assert not args.out.exists()


def test_without_c1_the_attribution_arms_have_no_comparison(runs, merge, monkeypatch):
    give_up(merge.ledger, "C1")
    ps, said = merge(C1=None)
    accepted(ps, runs.fr, monkeypatch)
    assert ps["jobs"]["C4"] == "incomplete" and ps["attribution"] is None and set(ps["environments"]) == {"negative", "default"}
    assert sum("values" in x for x in said["fits"]) == 6


def test_an_interrupted_diverged_fit_goes_on_as_before(runs, tmp_path, monkeypatch):
    """The checkpoint comes after the divergence: the resumed fit must know of it."""
    auth = XS.rehearsal_auth(runs.ledger)
    w = broken(E.World(runs.fr, "positive", True, auth), *LOST)
    man = json.loads((runs.d / "C1" / "manifest.json").read_text())
    f = next(x for x in E.confirm_fits(runs.fr, "C1", man["points"]) if (x["seed"], x["arm"]) == LOST)
    ctx, save, md = C.Ctx(out=tmp_path, scale=None), E.R.save, E.R.jdigest(man)

    def stop(obj, path):
        save(obj, path)
        raise KeyboardInterrupt
    monkeypatch.setattr(E.R, "save", stop)
    with pytest.raises(KeyboardInterrupt):
        E.fit(w, ctx, f, md, dict(launch_id="a", reservation=None))
    monkeypatch.setattr(E.R, "save", save)
    E.fit(w, ctx, f, md, dict(launch_id="b", reservation=None))
    a, b = C.load(fit_file(runs.d / "C1", *LOST)), C.load(fit_file(tmp_path, *LOST))
    assert b.pop("meta")["infrastructure_retries"] == 1 and a.pop("meta")["infrastructure_retries"] == 0
    (la, ta), (lb, tb) = map(jax.tree_util.tree_flatten, (a, b))
    assert ta == tb and all(np.array_equal(x, y, equal_nan=np.asarray(x).dtype.kind == "f") for x, y in zip(la, lb))


def test_a_policy_that_fails_in_the_evaluation_has_diverged(worlds, monkeypatch):
    """Also if only the evaluation with the other signal shows it: a non-finite action is a divergence (section 6)."""
    ok = dict(bad=0, parents=None)
    monkeypatch.setattr(E, "is_bp", lambda x: 1.0)
    assert E.evaluation_divergence([ok, ok], 2) == {}
    assert E.evaluation_divergence([ok, dict(bad=3, parents=None)], 2) == dict(evaluation_nonfinite=3, update=2)


def test_the_closing_outcome_counts_the_fits_of_a_dropped_arm_once(runs, tmp_path):
    s = E.status(runs.d / "C4", None)
    assert (s["job"], s["fits_done"]) == ("C4", 6) and s["files_sha256"] == XS.files_digest(XS.result_files(runs.d / "C4"))
    t = tmp_path / "C4"
    shutil.copytree(runs.d / "C4", t)
    man = json.loads((t / "manifest.json").read_text())
    (t / "manifest.json").write_text(json.dumps(dict(man, fits_dropped=10)))
    assert E.status(t, None)["fits_done"] == 16 and E.status(t, "another row")["fits_done"] == 0
    assert T.EPISODE_HOURS == 168  # the smoke run keeps the study's episodes
