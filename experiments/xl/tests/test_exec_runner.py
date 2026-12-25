"""Runner of the execution study: tuning and selection (docs/exec-study-plan.md, step 6). Smoke scale, test root;
no trained arm is compared: outcomes are made up, or read only to see that no log holds them."""
from __future__ import annotations

import copy
import itertools
import json
import re
import shutil
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import exec_budget as BU  # noqa: E402
import run_exec as E  # noqa: E402
from xl import campaign as C  # noqa: E402
from xl import exec_analysis as EA  # noqa: E402
from xl import exec_arms as AR  # noqa: E402
from xl import exec_env as X  # noqa: E402
from xl import exec_freeze as XF  # noqa: E402
from xl import exec_ledger as EL  # noqa: E402
from xl import exec_streams as XS  # noqa: E402
from xl import marms as MA  # noqa: E402

HF = ("H", "F")


@pytest.fixture(scope="module")
def draft():
    return E.draft_freeze(BU.make_plan("initial", []))


# ------------------------------------------------------------------------------------------------
# Selection, on made-up records
# ------------------------------------------------------------------------------------------------
def recs(fr, env="positive", arm="H", value=lambda lr, h, s: 60.0):
    """All 18 records of an arm; a value of None is a diverged fit."""
    return [dict(env=env, arm=arm, learning_rate=lr, horizon=h, seed=s, is_bp=(v := value(lr, h, s)), diverged=v is None)
            for lr in fr["tuning"]["learning_rates"] for h in fr["tuning"]["horizons_h"] for s in fr["seeds"]["tune"]]


def picked(p):
    return p and (p["learning_rate"], p["horizon"])


def test_the_lowest_mean_over_the_seeds_wins(draft):
    s0, s1 = draft["seeds"]["tune"]
    # (3e-4, 5.6): mean 50; (1e-3, 1.6): one seed at 45, mean 52.5
    v = {(3e-4, "5.6", s0): 48.0, (3e-4, "5.6", s1): 52.0, (1e-3, "1.6", s0): 45.0}
    p = E.select_point(recs(draft, value=lambda *k: v.get(k, 60.0)), draft)
    assert picked(p) == (3e-4, "5.6") and p["mean_is_bp"] == 50.0 and p["at_edge"] == []
    p = E.select_point(recs(draft, value=lambda lr, h, s: 1.0 if (lr, h) == (1e-3, "5.6") else 60.0), draft)
    assert p["at_edge"] == ["learning_rate"]


def test_ties_go_to_the_smaller_rate_then_the_shorter_horizon(draft):
    assert picked(E.select_point(recs(draft), draft)) == (1e-4, "1.6")
    low = {(3e-4, "1.6"), (1e-4, "19.5"), (1e-4, "5.6")}
    r = recs(draft, value=lambda lr, h, s: 50.0 if (lr, h) in low else 60.0)
    for order in (r, r[::-1]):  # whatever the order of the records
        assert picked(E.select_point(order, draft)) == (1e-4, "5.6")


def test_a_point_with_a_diverged_fit_is_not_eligible(draft):
    s1 = draft["seeds"]["tune"][1]
    best = lambda lr, h, s: None if (lr, h, s) == (1e-4, "1.6", s1) else 10.0 if (lr, h) == (1e-4, "1.6") else 60.0  # noqa: E731
    assert picked(E.select_point(recs(draft, value=best), draft)) == (1e-4, "5.6")
    every = recs(draft, value=lambda lr, h, s: None if s == s1 else 60.0)
    assert E.select_point(every, draft) is None


def test_a_grid_that_is_not_the_freezes_is_refused(draft):
    r = recs(draft)
    bad = {
        "missing": r[:-1], "twice": r + r[:1], "extra rate": r + [dict(r[0], learning_rate=3e-3)],
        "extra horizon": r + [dict(r[0], horizon="40")], "another seed": r[1:] + [dict(r[0], seed=2_100_000)],
        "two arms": r + recs(draft, arm="F"), "no records": [], "not tuned": recs(draft, "negative"),
        "nan": r[1:] + [dict(r[0], is_bp=float("nan"))], "null, not diverged": r[1:] + [dict(r[0], is_bp=None)],
        "diverged with a value": r[1:] + [dict(r[0], diverged=True)], "field": r[1:] + [dict(r[0], note="x")]}
    for what, x in bad.items():
        with pytest.raises(ValueError):
            print(what, E.select_point(x, draft))


VAL = dict(passive_first=66.0, belief=50.0)  # a gain of 16 bp: the bar is 4 bp, an IS of 62


@pytest.mark.parametrize("h,f,futile", [(62.5, 62.25, True), (62.0, 63.0, False), (63.0, 62.0, False), (61.5, 61.5, False),
                                        (70.0, 70.0, True), (62.0625, 66.0, True), (61.9375, 90.0, False)])
def test_futility_on_each_side_of_a_quarter(draft, h, f, futile):
    s = E.make_selection({"E1a": recs(draft, arm="H", value=lambda *_: h) + recs(draft, arm="F", value=lambda *_: f)},
                         VAL, draft)
    assert s["futility"]["bar_bp"] == 4.0 and s["futility"]["futile"] is futile
    assert s["stop"] == ("futility" if futile else None)


def e1a(fr, h=55.0, f=57.0):
    return {"E1a": recs(fr, arm="H", value=lambda *_: h) + recs(fr, arm="F", value=lambda *_: f)}


def job(fr, name, value=lambda *_: 58.0):
    j = fr["budget"]["jobs"][name]
    return {name: [r for a in j["arms"] for r in recs(fr, j["env"], a, value)]}


def test_the_futility_check_comes_once_right_after_e1a(draft):
    for jobs in ({**e1a(draft), **job(draft, "E2")}, job(draft, "E2"), {}):
        with pytest.raises(ValueError, match="first and alone"):
            E.make_selection(jobs, VAL, draft)
    first = E.make_selection(e1a(draft), VAL, draft)
    kept = copy.deepcopy(first)
    with pytest.raises(ValueError, match="already"):
        E.make_selection(e1a(draft, 90.0, 90.0), VAL, draft, first)
    # later jobs and other numbers do not touch it
    both = E.make_selection({**job(draft, "E1b"), **job(draft, "E2")}, dict(passive_first=0.0, belief=-99.0), draft, first)
    assert first == kept and both["futility"] == first["futility"] and both["tuning"]["validation"] == VAL
    assert both["jobs"] == ["E1a", "E2", "E1b"] and both["tuning"]["points"][:36] == first["tuning"]["points"]
    one = E.make_selection(job(draft, "E1b"), None, draft, E.make_selection(job(draft, "E2"), None, draft, first))
    assert one == both
    stopped = E.make_selection(e1a(draft, 66.0, 66.0), VAL, draft)
    with pytest.raises(ValueError, match="stopped: futility"):
        E.make_selection(job(draft, "E2"), None, draft, stopped)
    with pytest.raises(ValueError, match="other arms"):
        E.make_selection({"E2": job(draft, "E1b")["E1b"]}, None, draft, first)


def test_no_eligible_point(draft):
    r = {"E1a": recs(draft, arm="H", value=lambda *_: None) + recs(draft, arm="F")}
    s = E.make_selection(r, VAL, draft)
    assert s["stop"] == "no_eligible_point" and s["futility"] is None and [x["arm"] for x in s["tuning"]["selected"]] == ["F"]
    # elsewhere it stops nothing: that arm has no point
    ok = E.make_selection(e1a(draft), VAL, draft)
    s = E.make_selection(job(draft, "E2", lambda lr, h, s: None), None, draft, ok)
    assert s["stop"] is None and E.point_of(s, draft, "default", "H") is None


def test_the_points_of_the_arms_that_are_not_tuned(draft):
    def v(lr, h, s):
        return 50.0 if (lr, h) == (1e-3, "19.5") else 58.0
    s = E.make_selection({"E1a": recs(draft, arm="H", value=v) + recs(draft, arm="F")}, VAL, draft)
    best = dict(learning_rate=1e-3, horizon="19.5")
    assert [E.point_of(s, draft, e, a) for e, a in (("positive", "H"), ("negative", "H"), ("positive", "H-free"))] == [best] * 3
    with pytest.raises(ValueError, match="not been selected"):
        E.point_of(s, draft, "default", "H")


def test_the_analysis_accepts_the_tuning_record(draft):
    """`exec_analysis` recomputes the points and the futility check from the same fields."""
    s = E.make_selection(e1a(draft), VAL, draft)
    s = E.make_selection({**job(draft, "E2"), **job(draft, "E1b")}, None, draft, s)
    jobs = dict(C1="complete", C2="complete", C3="complete", C4="complete")
    EA._tuning(json.loads(json.dumps(s["tuning"])), draft, dict(stop=None, jobs=jobs, dropped_arms=[]))
    f = E.make_selection(e1a(draft, 66.0, 65.0), VAL, draft)
    EA._tuning(f["tuning"], draft, dict(stop=f["stop"], jobs=dict.fromkeys(jobs, "not_opened"), dropped_arms=[]))


# ------------------------------------------------------------------------------------------------
# The freeze, the jobs and the order
# ------------------------------------------------------------------------------------------------
def test_the_freeze_is_the_only_source(draft, tmp_path):
    f = tmp_path / "freeze.json"
    E.put_json(f, draft)
    with pytest.raises(PermissionError, match="draft"):
        E.load_freeze(f)
    small = E.load_freeze(f, smoke=True)
    assert small["seeds"]["tune"] == [XS.SMOKE_SEED_LO] and small["fit"]["updates"] == 2
    for change in (dict(protocol_sha256="0" * 64), dict(code_sha256="0" * 64), dict(fit=dict(draft["fit"], updates=2))):
        E.put_json(f, dict(draft, **change))
        with pytest.raises((PermissionError, ValueError)):
            E.load_freeze(f, smoke=True)
    assert tuple(draft["tuning"]["horizons_h"].values()) == AR.HORIZONS_H
    assert draft["tuning"]["upper_horizon_h"] == MA.UPPER_HORIZON_H


def test_the_jobs_are_the_ledgers(draft):
    assert E.tuning_jobs(draft) == ["E1a", "E2", "E1b"] and E.futility_job(draft) == "E1a"
    for j in E.tuning_jobs(draft):
        fits = E.job_fits(draft, j)
        assert fits == EL.BY_NAME[j].fits() and len({E.label_of(f) for f in fits}) == 36
    for j in ("C1", "E0", "futility_check", None):
        with pytest.raises(SystemExit):
            E.job_fits(draft, j)


def bare_world(purpose="tune"):
    w = object.__new__(E.World)
    w.purpose, w.smoke, w.auth, w.n_updates, w.n_envs = purpose, purpose == "smoke", None, 465, 128
    return w


def test_a_fit_uses_the_streams_of_its_own_seed_only(draft):
    w = bare_world()
    w.fr = draft
    for s in XS.TUNE_SEEDS:
        i = w.pool(s).ident()
        assert (i["stream"], i["sub"], i["n_eps"], i["chunk"]) == ("tune_train", s, 465 * 128, 128)
        assert np.array_equal(w.policy_key(s, "H"), XS.stream_key("policy", (s, "H"), "tune"))
    i = w.evaluation_set().ident()
    assert (i["stream"], i["sub"], i["n_eps"]) == ("validation", None, 256)
    for s in (XS.CONFIRM_SEEDS[0], XS.SMOKE_SEED_LO, 0):  # refused before a key exists
        with pytest.raises(PermissionError):
            w.pool(s)
        with pytest.raises(PermissionError):
            w.policy_key(s, "H")


def test_a_confirmation_seed_is_refused_in_tune(draft, tmp_path, monkeypatch):
    fr = copy.deepcopy(draft)
    fr["seeds"]["tune"] = list(XS.CONFIRM_SEEDS[:2])
    monkeypatch.setattr(E.EL, "BY_NAME", {"E1a": type("J", (), {"fits": lambda self: E.job_fits(fr, "E1a")})()})
    args = type("A", (), dict(job="E1a", out=tmp_path / "x", smoke=False, dead_launch=None))
    with pytest.raises(PermissionError, match="not seeds of the purpose 'tune'"):
        E.tune(args, fr, "0" * 64, dict(launch_id="a", reservation=None), 0, 1)
    assert not (tmp_path / "x").exists()


def test_the_protocols_order(draft):
    sel = dict(kind="study", freeze_sha256="a", stop=None)
    E.check_order(draft, "E1a", None, "a")
    E.check_order(draft, "E2", sel, "a")
    for s in (None, dict(sel, stop="futility"), dict(sel, freeze_sha256="b"), dict(sel, kind="smoke")):
        with pytest.raises(SystemExit):
            E.check_order(draft, "E2", s, "a")
    cut = dict(draft, plan=dict(draft["plan"], cuts_made=["C4"]))
    E.check_order(cut, "E2", sel, "a")
    with pytest.raises(SystemExit, match="cut"):
        E.check_order(cut, "E1b", sel, "a")


def test_a_run_needs_its_own_reservation(tmp_path):
    p, plan = tmp_path / "ledger.jsonl", BU.make_plan("initial", [])
    row = EL.reserve_job(plan, "E1a", commit="abc", path=p)
    assert E.check_reservation(row["row_id"], "E1a", plan, 3, p)["row_id"] == row["row_id"]
    other = BU.make_plan("after-E0", [], dict(usd_per_gpu_hour=0.9, sim_hours_per_s=dict.fromkeys(
        ("H", "F", "H-fixed", "F-belief"), 7000.0)))
    for rid, j, pl, n in ((None, "E1a", plan, 3), ("nope", "E1a", plan, 3), (row["row_id"], "E2", plan, 3),
                          (row["row_id"], "E1a", other, 3), (row["row_id"], "E1a", plan, 1)):
        with pytest.raises(SystemExit):
            E.check_reservation(rid, j, pl, n, p)


def test_a_dead_launchs_leases_are_taken_over_only_by_name(tmp_path):
    raw = tmp_path / "raw"
    for k in (0, 1):
        E.R.acquire_lease(raw, k, 2, "old")
    for dead in (None, "another"):
        with pytest.raises(SystemExit, match="--dead-launch old"):
            E.take_over(raw, "new", dead)
    E.take_over(raw, "new", "old")
    E.R.acquire_lease(raw, 0, 1, "new")
    E.take_over(raw, "new", None)  # the launch's other shards see its own lease
    assert len(list(raw.glob("*.dead.json"))) == 2
    with pytest.raises(SystemExit):
        E.take_over(raw, "third", "old")


# ------------------------------------------------------------------------------------------------
# A smoke run
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def run(draft, tmp_path_factory):
    """One finished tuning run of E1a at smoke scale: (directory, freeze file, what it printed)."""
    import contextlib
    import io
    d = tmp_path_factory.mktemp("exec")
    f, text = d / "freeze.json", io.StringIO()
    E.put_json(f, draft)
    with contextlib.redirect_stdout(text):
        assert E.main(["--stage", "tune", "--smoke", "--job", "E1a", "--freeze", str(f), "--out", str(d / "run")]) == 0
    return d / "run", f, text.getvalue()


@pytest.fixture(scope="module")
def world(draft):
    return E.World(E.smoke_freeze(draft), "positive", True)


def fits_of(d):
    return {f.name: C.load(f) for f in sorted((d / "raw").glob("fit_*.pkl"))}


def select(d, f, out):
    return E.main(["--stage", "select", "--smoke", "--freeze", str(f), "--runs", str(d), "--out", str(out)])


def test_a_run_makes_the_planned_fits_and_says_nothing_of_their_outcome(run):
    d, _, printed = run
    fits = fits_of(d)
    assert len(fits) == 4 and not any(r["diverged"] or r["problems"] for r in fits.values())
    small = "".join(p.read_text() for p in [*d.glob("*.json"), *(d / "logs").glob("*")])
    values = [E.is_bp(r["evaluation"]) for r in fits.values()]
    values += [float(lg["train_is_bp"]) for r in fits.values() for lg in r["logs"]]
    values += [E.is_bp(x) for x in C.load(d / "raw" / "references.pkl")["results"].values()]
    evals = values[:4]
    values += [a - b for a, b in itertools.permutations(evals, 2)]
    for v in values:
        for x in (repr(v), *(f"{v:.{n}f}" for n in (2, 3, 4, 5))):
            assert not re.search(rf"(?<![\d.]){re.escape(x)}(?!\d)", printed + small), "an outcome is in a log"
    words = (printed + "".join(p.read_text() for p in (d / "logs").glob("*"))).lower()
    assert not any(w in words for w in ("diverg", " bp", "is_bp", "nonfinite", "flag"))
    s = E.status(d, None)
    assert s == dict(job="E1a", fits_done=4, files_sha256=XS.files_digest(XS.result_files(d))) and E.status(d, "row")["fits_done"] == 0


def test_a_finished_run_can_be_started_again_and_does_nothing(run, monkeypatch):
    d, f, _ = run
    before = {p.name: p.stat().st_mtime_ns for p in (d / "raw").glob("*.pkl")}
    monkeypatch.setenv("LAUNCH_ID", "again")
    monkeypatch.setattr(E, "fit", None)
    assert E.main(["--stage", "tune", "--smoke", "--job", "E1a", "--freeze", str(f), "--out", str(d)]) == 0
    assert {p.name: p.stat().st_mtime_ns for p in (d / "raw").glob("*.pkl")} == before


def test_select_writes_a_file_and_prints_no_number(run, tmp_path, capsys):
    d, f, _ = run
    out = tmp_path / "selection.json"
    assert select(d, f, out) == 0
    s = json.loads(out.read_text())
    assert s["kind"] == "smoke" and s["note"] == E.NOTE and s["jobs"] == ["E1a"] and len(s["tuning"]["points"]) == 4
    assert s["freeze_sha256"] == XF.sha256(f)
    assert s["inputs"]["E1a"]["references.pkl"] == XF.sha256(d / "raw" / "references.pkl") and len(s["inputs"]["E1a"]) == 6
    said = capsys.readouterr().out
    assert "NOT A RESULT" in said and not any(f"{p['is_bp']:.2f}" in said for p in s["tuning"]["points"])
    with pytest.raises(SystemExit, match="already"):  # once
        select(d, f, out)


def test_select_refuses_a_run_that_is_not_whole_or_was_changed(run, tmp_path):
    d, f, _ = run

    def tampered(name, change):
        t = tmp_path / name
        shutil.copytree(d, t)
        p = sorted((t / "raw").glob("fit_*.pkl"))[0]
        r = C.load(p)
        change(t, p, r)
        with pytest.raises(SystemExit) as e:
            select(t, f, tmp_path / f"{name}.json")
        assert not (tmp_path / f"{name}.json").exists()
        return str(e.value)

    def put(edit):
        def g(t, p, r):
            edit(r)
            C.save(r, p)
        return g
    assert "missing" in tampered("gone", lambda t, p, r: p.unlink())
    assert "missing" in tampered("refs", lambda t, p, r: (t / "raw" / "references.pkl").unlink())
    assert "not planned" in tampered("extra", lambda t, p, r: shutil.copy(p, p.with_name("fit_x.pkl")))
    assert "another fit" in tampered("ident", put(lambda r: r["ident"].update(seed=1)))
    assert "one tape" in tampered("tape", put(lambda r: r["tape"].update(y="0" * 64)))
    assert "diverged = True" in tampered("flag", put(lambda r: r.update(diverged=True, divergence=dict(update=1))))
    assert "parts check" in tampered("cost", put(lambda r: r["evaluation"]["parents"].update(
        S=r["evaluation"]["parents"]["S"] + 100.0)))
    assert "keys" in tampered("keys", put(lambda r: r["evaluation"].update(keys=r["evaluation"]["keys"][::-1])))


def test_a_set_with_another_tape_stops_the_run(tmp_path):
    a = dict(blocks=1, q="1", B="2", y="3")
    E.claim_tape(tmp_path, "s1", a)
    E.claim_tape(tmp_path, "s1", dict(a))
    with pytest.raises(SystemExit, match=r"\['y'\]"):
        E.claim_tape(tmp_path, "s1", dict(a, y="4"))
    assert len(list(tmp_path.iterdir())) == 1


def test_the_digested_tape_is_the_one_the_arms_trade(run, world):
    val = world.evaluation_set()
    q, B, y = map(np.asarray, world._tape(world.block(val, 0)))
    for r in fits_of(run[0]).values():  # H's and F's programs
        p = r["evaluation"]["parents"]
        np.testing.assert_allclose(q, p["q"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(B, p["B"], rtol=1e-6)
        near = dict(parents=dict(p, q=p["q"] * np.float32(1 + 2e-6)))
        assert E._same_tape(dict(parents=p), near)
        assert not E._same_tape(dict(parents=p), dict(parents=dict(p, q=p["q"][::-1])))
        assert not E._same_tape(dict(parents=p), dict(parents=dict(p, B=p["B"] * np.float32(1.001))))
    H = world.rc.horizon
    for i, k in enumerate(val.block(0)[0]):
        arm = world.arm("H", "1.6")
        assert np.array_equal(y[i], AR.shown(arm, X.observe(world.env, k, H))[:, 0])


def test_flagged_episodes_are_counted_and_kept(run, world):
    val = world.evaluation_set()
    keys, x = E.R.planned_keys(val), next(iter(fits_of(run[0]).values()))["evaluation"]
    assert E.check_eval(world, x, keys, "x") == []

    def flagged(px=None, **ep):
        y = copy.deepcopy(x)
        for k, v in ep.items():
            y["episode"][k][1] = v
        y.update(gross_bound=int(y["episode"]["gross_bound"].sum()), px_bad=int(y["episode"]["px_bad"].sum()),
                 gross_legs=float(y["episode"]["gross_legs"].sum()))
        if px is not None:
            y["parents"]["min_px"][px] = -0.5
        return y
    for y in (flagged(gross_bound=True, gross_legs=3.0), flagged(gross_bound=True, settle_cap=True),
              flagged(px=(1, 0, 0), px_bad=True)):
        assert E.check_eval(world, y, keys, "y") == [] and E.finite(y)
        assert E.R.check_result(y, keys, 7, world.be.n, world.be.L, "y", surcharge=True)  # the search refuses it
    for y in (flagged(gross_bound=True), flagged(px=(0, 0, 0), px_bad=True), dict(flagged(), px_bad=1)):  # inconsistent
        assert E.check_eval(world, y, keys, "y")


@pytest.mark.parametrize("what", ["nonfinite_update", "bad", "train_is_bp", "evaluation"])
def test_a_divergence_ends_the_fit_and_is_not_an_error(world, tmp_path, monkeypatch, what):
    f = dict(env="positive", arm="F", seed=XS.SMOKE_SEED_LO, learning_rate=1e-4, horizon="1.6")
    arm = world.arm("F", "1.6")
    calls = []

    def update(params, opt, ep, key, u, lr):
        calls.append(int(u))
        log = dict(train_is_bp=jnp.float32(1.0), bad=jnp.float32(0), gross_bound=jnp.float32(2), px_bad=jnp.float32(1),
                   nonfinite_update=jnp.float32(0))
        return params, opt, log if what == "evaluation" else dict(log, **{what: jnp.float32(np.nan if "is" in what else 1)})
    monkeypatch.setattr(world, "update", lambda name, h: update)
    monkeypatch.setattr(E, "evaluate", lambda w, fn, ds: dict(bad=1, gross_bound=0, px_bad=0, parents=None))
    ctx = C.Ctx(out=tmp_path, scale=None)
    assert MA.count(arm.init) == 141_531
    E.fit(world, ctx, f, "m", dict(launch_id="a", reservation=None))
    r = C.load(tmp_path / "raw" / f"fit_{E.label_of(f)}.pkl")
    late = what == "evaluation"
    assert r["diverged"] and calls == ([0, 1] if late else [0]) and r["divergence"]["update"] == (2 if late else 0)
    n = len(calls)  # the three causes are apart
    assert r["simulator"] == dict(train_gross_cap_episodes=2 * n, train_bad_price_episodes=n, gross_cap_episodes=0,
                                  bad_price_episodes=0)
    assert r["meta"]["infrastructure_retries"] == 0 and "diverg" not in (tmp_path / "logs" / "xl_shard0.log").read_text()


def test_a_fit_cut_short_goes_on_from_its_checkpoint(run, world, tmp_path, monkeypatch):
    """An interrupt after the checkpoint; the resumed fit's record is the whole run's (test: also after SIGKILL in
    checks/exec_runner_smoke.py)."""
    md = E.R.jdigest(json.loads((run[0] / "manifest.json").read_text()))
    f = dict(env="positive", arm="H", seed=XS.SMOKE_SEED_LO, learning_rate=1e-4, horizon="1.6")
    ctx, save = C.Ctx(out=tmp_path, scale=None), E.R.save

    def stop(obj, path):
        save(obj, path)
        raise KeyboardInterrupt
    monkeypatch.setattr(E.R, "save", stop)
    with pytest.raises(KeyboardInterrupt):
        E.fit(world, ctx, f, md, dict(launch_id="a", reservation=None))
    monkeypatch.setattr(E.R, "save", save)
    with pytest.raises(SystemExit, match="another fit"):
        E.fit(world, ctx, f, "another manifest", dict(launch_id="b", reservation=None))
    E.fit(world, ctx, f, md, dict(launch_id="b", reservation=None))
    name = f"fit_{E.label_of(f)}.pkl"
    a, b = C.load(run[0] / "raw" / name), C.load(tmp_path / "raw" / name)
    assert b.pop("meta")["infrastructure_retries"] == 2 and a.pop("meta")["infrastructure_retries"] == 0
    la, ta = jax.tree_util.tree_flatten(a)
    lb, tb = jax.tree_util.tree_flatten(b)
    assert ta == tb and all(np.array_equal(x, y) for x, y in zip(la, lb))
    assert not list((tmp_path / "raw").glob("ckpt_*"))


def test_parity(world):
    fits = E.job_fits(world.fr, "E1a")
    rows = E.parity(world, fits)
    E.check_parity(rows)
    assert {r["what"]: r["matched"] for r in rows}["parameters"] is True
    text = "\n".join(E.parity_lines(rows, HF))
    assert "142574" in text and "141531" in text
    bad = copy.deepcopy(world.fr)
    bad["fit"]["simulated_h"] += 1
    w = copy.copy(world)
    w.fr = bad
    with pytest.raises(SystemExit, match="simulated hours"):
        E.check_parity(E.parity(w, fits))


def test_bench_writes_what_the_budget_script_reads(run, tmp_path, monkeypatch, capsys):
    args = ["--stage", "bench", "--freeze", str(run[1]), "--usd-per-gpu-hour", "0.9", "--bench-envs", "4", "--bench-reps", "1"]
    keep = copy.deepcopy(XF.constants())
    keep["tuning"]["tuned"]["positive"] = ["H-fixed"]
    monkeypatch.setattr(E.XF, "load", lambda *a, **k: dict(keep, start=json.loads(run[1].read_text())["start"]))
    assert E.main([*args, "--out", str(tmp_path / "cpu")]) == 0
    assert not (tmp_path / "cpu" / "rates.json").exists() and "not a rate" in capsys.readouterr().out
    b = json.loads((tmp_path / "cpu" / "bench.json").read_text())
    assert b["arms"]["H-fixed"]["sim_hours_per_s"] > 0 and b["note"]
    rates = dict(usd_per_gpu_hour=0.9, sim_hours_per_s={a: b["arms"]["H-fixed"]["sim_hours_per_s"]
                                                        for a in ("H", "F", "H-fixed", "F-belief")})
    assert BU.make_plan("after-E0", [], rates)["rates"]["source"] == "E0 bench"
