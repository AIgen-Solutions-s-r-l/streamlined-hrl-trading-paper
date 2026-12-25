"""Execution study, step 8: analysis and decision table. Simulated values only; no learned arm."""
import copy
import importlib.util
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from xl import exec_analysis as EA
from xl import exec_freeze as FZ
from xl import exec_report as RP
from xl import exec_streams as XS

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


PW = _module("exec_power", HERE.parent / "tools" / "exec_power.py")
CK = _module("exec_results", REPO / "checks" / "exec_results.py")
N = 20
Z = stats.norm.ppf((np.arange(N) + 0.5) / N)
Z = (Z - Z.mean()) / Z.std(ddof=1)
ROLL = {"positive": 0, "negative": 7, "default": 13}


@pytest.fixture(scope="module")
def fr():
    return PW.draft()


def study(fr, D=(0.0, 0.0, 0.0), sd=1.5, share=0.75, div=(), **kw):
    """One study whose D has exactly the given means and SD. `div`: (env, arm, seed index) that diverged."""
    x = dict(rule=(PW.G + 0.9 * np.roll(Z, 3))[None], immediate=(PW.IMM + 0.8 * np.roll(Z, 5))[None], gain={}, diverged={})
    for e, d in zip(FZ.ENVS, D):
        f = 0.5 * np.roll(Z, 11) + (share * x["rule"][0] if e == "positive" else 0.0)
        for a, g in (("H", f + d + sd * np.roll(Z, ROLL[e])), ("F", f)):
            bad = np.array([(e, a, i) in div for i in range(N)])
            x["gain"][e, a] = np.where(bad, x["immediate"][0], g)[None]
            x["diverged"][e, a] = bad[None]
    return PW.per_seed(x, 0, fr, **kw)


def stopped(fr, reason):
    ps = study(fr)
    arms = [("positive", "H"), ("positive", "F")]
    ps.update(stop=reason, opening=None, environments={}, attribution=None, jobs={j: "not_opened" for j in ps["jobs"]},
              tuning=PW.tuning_record(fr, arms, no_point=arms[:1] if reason == "no_eligible_point" else ()))
    if reason == "futility":
        for p in ps["tuning"]["points"]:
            p["is_bp"] = 65.0
    return ps


def rows(res):
    return {e: res["verdict"][e]["row"] for e in FZ.ENVS if e in res["verdict"]}


def said(res, env="positive"):
    return " ".join(res["verdict"][env]["say"])


# ------------------------------------------------------------------------------------------------ freeze
def test_freeze_holds_the_protocols_numbers(fr):
    txt = " ".join((REPO / XS.PROTOCOL).read_text().split())
    an, b = fr["analysis"], fr["budget"]
    for s in ("0.05 / 4, / 4, / 4, / 3, / 2, / 1", "/ 3, / 3, / 2, / 1", "`E[g(A) - 0.5 G] <= 0`", "1.865 bp",
              "**Minimum relevant effect: 3.73 bp**", "**kappa = 80 bp", "**Cap: 150 USD in all**", "times 1.10",
              "at most 25 USD", "1.25 times its estimate", "at least 25 % of the hand-written", "A fit is 465 updates",
              "E0, E1a, futility check, E2, E1b, opening, C1, C2, C3, C4", "three or more distinct seeds"):
        assert s in txt, s
    assert an["divisors"] == dict(with_default=[4, 4, 4, 3, 2, 1], without_default=[3, 3, 2, 1])
    assert [an["nulls"][f"{e}_equivalence"]["margin_bp"] for e in FZ.ENVS] == [3.73, 1.865, 3.73]
    assert (an["alpha"], an["assay"]["share"], an["max_diverged_seeds"]) == (0.05, 0.5, 2)
    assert list(fr["tuning"]["horizons_h"].values()) == [1.625, 5.628, 19.496]
    assert fr["fit"]["updates"] * 128 * 168 == fr["fit"]["simulated_h"] == 9_999_360
    assert sum(j.get("fits", 0) for j in b["jobs"].values()) == 258
    assert set(b["order"]) - {"futility_check", "opening"} == set(b["jobs"])
    assert fr["protocol_sha256"] == FZ.sha256(REPO / XS.PROTOCOL) and fr["code_sha256"] == XS.code_digest()
    sizing = json.loads((REPO / "experiments/xl/tools/exec_sizing.json").read_text())
    e = fr["environments"]
    assert (sizing["period_h"], sizing["sigma"], sizing["kappa"], sizing["mre_bp"]) == (
        e["period_h"], e["signal_noise_sd"], e["positive"]["kappa_bp"], an["min_relevant_effect_bp"])


def test_shaffers_divisors_follow_from_the_nulls(fr):
    """The largest number of nulls that can be true at once when at least j are false, by enumeration."""
    m = [0.0, 1.0, 1.865, 3.73, 5.0]
    m = sorted({s * x for x in m for s in (-1, 1)})
    for kind in ("with_default", "without_default"):
        nulls = [h for h in fr["analysis"]["nulls"].values() if kind == "with_default" or h["env"] != "default"]
        counts = set()
        for D in itertools.product(m, repeat=3):
            d = dict(zip(FZ.ENVS, D))
            counts.add(sum((d[h["env"]] - (d[h["minus"]] if "minus" in h else 0) == 0) if h["kind"] == "superiority"
                           else abs(d[h["env"]]) >= h["margin_bp"] for h in nulls))
        want = [max(c for c in counts if c <= len(nulls) - j) for j in range(len(nulls))]
        assert want == fr["analysis"]["divisors"][kind]


def test_freeze_refuses_what_is_not_the_protocols(fr, tmp_path, monkeypatch):
    f = tmp_path / "freeze.json"
    f.write_text(json.dumps(fr))
    assert FZ.load(f, test=True) == fr
    with pytest.raises(PermissionError, match="draft"):
        FZ.load(f)
    for path, v in ((("analysis", "alpha"), 0.1), (("analysis", "divisors", "with_default"), [1] * 6),
                    (("seeds", "confirmation"), fr["seeds"]["confirmation"][:19]), (("budget", "cap_usd"), 200.0),
                    (("start", "applies"), "other"), (("plan", "cuts_made"), ["C3"]), (("code_sha256",), "x"),
                    (("extra",), 1), (("status",), "final")):
        bad = copy.deepcopy(fr)
        d = bad
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = v
        with pytest.raises(ValueError):
            FZ.check(bad)
    monkeypatch.setattr(XS, "code_digest", lambda: "0" * 64)
    with pytest.raises(PermissionError, match="code_sha256"):
        FZ.load(f, test=True)
    assert FZ.load(f, test=True, allow_changed=True) == fr


# ------------------------------------------------------------------------------------------------ tests
def test_p_values_against_scipy():
    rng = np.random.default_rng(3)
    for mu, sd in ((0.0, 1.0), (2.0, 3.0), (-1.5, 2.0), (4.0, 0.5)):
        x = mu + sd * rng.standard_normal((5, N))
        for i in range(5):
            assert EA.p_two_sided(x)[i] == pytest.approx(stats.ttest_1samp(x[i], 0).pvalue, rel=1e-9)
            assert EA.p_greater(x)[i] == pytest.approx(stats.ttest_1samp(x[i], 0, alternative="greater").pvalue, rel=1e-9)
            for m in (1.865, 3.73):
                both = [stats.ttest_1samp(x[i], -m, alternative="greater").pvalue,
                        stats.ttest_1samp(x[i], m, alternative="less").pvalue]
                assert EA.p_equivalence(x, m)[i] == pytest.approx(max(both), rel=1e-9)
        ci = stats.ttest_1samp(x[0], 0).confidence_interval(0.95)
        got = EA.interval(x[0])
        assert (got["low"], got["high"]) == pytest.approx((ci.low, ci.high))
    with pytest.raises(ValueError):
        EA.p_two_sided(np.r_[np.nan, np.arange(19.0)])
    for v in (0.0, 2.0):  # no spread: undefined, never rejected
        x = np.full(N, v)
        assert EA.p_two_sided(x) == EA.p_greater(x) == EA.p_equivalence(x, 3.73) == 1.0


def test_step_down():
    d = [4, 4, 4, 3, 2, 1]
    rej, at = EA.step_down([0.012, 0.3, 0.001, 0.0168, 0.9, 0.0001], d, 0.05)
    assert rej.tolist() == [True, False, True, False, False, True]
    assert at.tolist() == pytest.approx([0.0125, 0.05 / 3, 0.0125, 0.05 / 3, 0.05 / 3, 0.0125])
    assert not EA.step_down([0.0125] * 6, d, 0.05)[0].any()  # not below: stop at the first
    assert EA.step_down([0.049, 0.02, 0.01, 0.001, 0.001, 0.001], d, 0.05)[0].all()
    assert EA.step_down([[0.03, 0.02], [0.03, 0.04]], [2, 1], 0.05)[0].tolist() == [[True, True], [False, False]]


def test_power_equals_the_design_file(fr):
    rng, reps = np.random.default_rng(8), 40000
    a = fr["analysis"]["alpha"]
    txt = (HERE.parent / "tools" / "exec_design.txt").read_text()

    def table(label):
        line = next(x for x in txt.splitlines() if x.strip().startswith(f"n {N}  {label}"))
        return [float(v) for v in re.findall(r"(?<= )\d\.\d\d(?=  )", line)][:7]
    sds = [1.0, 1.5, 2.0, 2.87, 4.0, 5.0, 6.0]
    for label, sd, mu, p in (
            ("primary: D = MRE, two-sided, alpha/4", 4.0, 3.73, lambda x: EA.p_two_sided(x) < a / 4),
            ("no relevant difference: TOST", 4.0, 0.0, lambda x: EA.p_equivalence(x, 3.73) < a / 4),
            ("negative control: TOST +-1.865, D = 0,", 2.87, 0.0, lambda x: EA.p_equivalence(x, 1.865) < a / 4),
            ("assay", 5.0, 0.25 * PW.G, lambda x: EA.p_greater(x) < a / 2)):
        got = p(mu + sd * rng.standard_normal((reps, N))).mean()
        assert got == pytest.approx(table(label)[sds.index(sd)], abs=0.013), label


@pytest.mark.parametrize("default", [True, False])
def test_familywise_error_at_the_corners(fr, default):
    """At most 0.05 within Monte Carlo error, with the gate open: D = 0, each margin, D+ = D-, mixtures."""
    rng, reps = np.random.default_rng(5), 8000
    m, h = 3.73, 1.865
    worst = 0.0
    for D in ((0, 0, 0), (m, h, m), (-m, h, 0), (0, -h, m), (m, m, 0), (h, h, 0), (6.0, 6.0, 0), (0, 6.0, 0), (6.0, 0, 0),
              (m, h, 0)):
        for sd, rho in ((0.5, 0.0), (1.5, 0.9), (2.87, 0.5)):
            c = PW.Cell(D=tuple(map(float, D)), sd=sd, rho=rho, share=1.5, default=default)
            r = PW.decide(PW.draw(c, reps, N, rng), fr, default)
            worst = max(worst, PW.error(c, r, fr).mean())
    assert 0.03 < worst <= 0.05 + 4 * np.sqrt(0.05 * 0.95 / reps)


def test_the_whole_analysis_agrees_with_the_simulator(fr):
    rng = np.random.default_rng(1)
    for c in (PW.Cell(D=(3.73, 0.0, 0.0)), PW.Cell(sd=1.5, q=0.05), PW.Cell(share=0.5, default=False)):
        assert PW.cross_check(c, fr, rng, 6) == 6


# ------------------------------------------------------------------------------------------------ Section 9
def test_hierarchy_better_with_and_without_its_additions(fr):
    res = EA.analyse(study(fr, (7.0, 0.0, 0.0)), fr)
    assert rows(res) == dict(positive="hierarchy_better", negative="equivalent", default="no_relevant_difference")
    assert "larger than where the signal carries no information" in said(res) and "relevant amount" in said(res)
    assert "common moderate pace" in said(res) and "is above 3.73 bp" in said(res)
    # no contrast (the same D without information), and an estimate below the relevant effect
    res = EA.analyse(study(fr, (3.6, 3.6, 0.0), sd=1.5), fr)
    v = res["verdict"]["positive"]
    assert v["row"] == "hierarchy_better" and "is not above 3.73 bp" in said(res)
    assert {"by a relevant amount", "that the slow information is the reason"} <= set(v["may_not_say"])
    assert rows(res)["negative"] == "equivalence_not_found" and "not excluded" in said(res, "negative")
    # F misses the bar
    res = EA.analyse(study(fr, (7.0, 0.0, 0.0), share=0.3), fr)
    assert "The flat agent reached 30 % of the hand-written rule's gain" in said(res)
    assert res["assay"]["arms"]["H"]["rejected"] and not res["assay"]["arms"]["F"]["rejected"]


def test_flat_better_mirrors(fr):
    res = EA.analyse(study(fr, (-7.0, 0.0, -7.0)), fr)
    assert rows(res)["positive"] == rows(res)["default"] == "flat_better"
    assert "the flat agent executed the same orders at a lower shortfall" in said(res) and "H-free minus H" in said(res)
    assert "larger than where the signal carries no information" in said(res)
    assert "The hierarchy reached" in said(res) and "relevant amount" in said(res)
    assert "H-free" not in said(res, "default") and "reached" not in said(res, "default")
    assert any("H's start is a known handicap" in x for x in res["verdict"]["positive"]["may_not_say"])
    assert "was not run" in said(EA.analyse(study(fr, (-7.0, 0.0, 0.0), attribution=False), fr))


def test_no_relevant_difference_and_inconclusive(fr):
    res = EA.analyse(study(fr), fr)
    assert rows(res) == dict(positive="no_relevant_difference", negative="equivalent", default="no_relevant_difference")
    assert "Share of the hand-written rule's gain reached" in said(res) and "cheaper by" not in said(res)
    assert "Neither is a good executor" not in said(res, "default")
    # D+ = 0 rejected as well: the same row, with sign and size
    res = EA.analyse(study(fr, (1.5, 0.0, -1.5), sd=1.0), fr)
    assert rows(res)["positive"] == "no_relevant_difference"
    assert "The hierarchy was cheaper by a small amount, 1.50 bp" in said(res)
    assert "The flat agent was cheaper by a small amount, 1.50 bp" in said(res, "default")
    res = EA.analyse(study(fr, (2.0, 0.0, 2.0), sd=6.0), fr)
    assert rows(res) == dict(positive="inconclusive", negative="equivalence_not_found", default="inconclusive")


def test_equivalence_intervals_lie_inside_the_margins_exactly_when_rejected(fr):
    rng = np.random.default_rng(2)
    seen = set()
    for _ in range(40):
        D, sd = tuple(rng.uniform(-4, 4, 3)), rng.uniform(0.5, 4)
        f = EA.family(study(fr, D, sd=sd), fr)["nulls"]
        for h in f.values():
            if h["kind"] == "equivalence":
                inside = -h["margin_bp"] < h["interval"]["low"] and h["interval"]["high"] < h["margin_bp"]
                assert inside == h["rejected"]
                seen.add(inside)
    assert seen == {True, False}


def test_neither_recipe_beats_the_passive_rule(fr):
    ps = study(fr)
    for a in ("H", "F"):
        r = ps["environments"]["default"]["arms"][a]
        for k in ("is_bp", "cost_bp"):
            r[k] = [x + 5 for x in r[k]]
    assert "Neither is a good executor there" in said(EA.analyse(ps, fr), "default")


def test_uninformative_studies_say_nothing_of_D(fr):
    weak = study(fr, (3.0, 0.0, 7.0), share=0.1)
    lost = study(fr, (7.0, 0.0, 7.0), div={("positive", "H", 1), ("positive", "F", 2), ("positive", "F", 3)})
    short = study(fr, (7.0, 0.0, 0.0))
    short["jobs"].update(C2="incomplete", C3="incomplete", C4="incomplete")  # opened, so still in the opening
    del short["environments"]["negative"], short["environments"]["default"]
    short["attribution"] = None
    cases = {"assay_failed": weak, "diverged_seeds": lost, "incomplete": short, "futility": stopped(fr, "futility"),
             "no_eligible_point": stopped(fr, "no_eligible_point"), "not_paid": stopped(fr, "not_paid")}
    for reason, ps in cases.items():
        res = EA.analyse(ps, fr)
        v = res["verdict"]
        assert v["reason"] == reason and res["family"] is None and set(rows(res)) == {"positive"}
        assert v["study"] == ("not_run" if reason == "not_paid" else "uninformative") == v["positive"]["row"]
        assert "anything about D, in any environment" in v["positive"]["may_not_say"] and "F minus H" not in said(res)
    assert "neither agent was shown to reach half the gain" in said(EA.analyse(weak, fr))


# ------------------------------------------------------------------------------------------------ Section 6
def test_diverged_seeds(fr):
    two = {("negative", "H", 0), ("negative", "F", 0), ("negative", "F", 5)}  # two seeds, one of them twice
    res = EA.analyse(study(fr, (7.0, 0.0, 0.0), div=two), fr)
    assert res["family"]["nulls"]["negative_equivalence"]["tested"]
    ps = study(fr, (7.0, 0.0, 0.0), div=two | {("negative", "H", 9)})
    res = EA.analyse(ps, fr)
    f = res["family"]["nulls"]
    assert rows(res)["negative"] == "uninformative" and rows(res)["positive"] == "hierarchy_better"
    assert len(f) == 6 and f["negative_equivalence"]["p"] == f["contrast"]["p"] == 1.0
    assert not f["contrast"]["rejected"] and f["default_equivalence"]["rejected"]
    three = {("default", "F", i) for i in range(3)}
    res = EA.analyse(study(fr, (7.0, 0.0, 0.0), div=three), fr)
    f = res["family"]["nulls"]
    assert rows(res)["default"] == "uninformative" and rows(res)["negative"] == "equivalent"
    assert f["default_equivalence"]["p"] == f["default_superiority"]["p"] == 1.0 and f["contrast"]["rejected"]
    bad = study(fr, div={("positive", "H", 0)})
    bad["environments"]["positive"]["arms"]["H"]["is_bp"][0] += 1.0
    with pytest.raises(EA.PerSeedError, match="immediate"):
        EA.analyse(bad, fr)


def test_default_market_cut_lost_or_incomplete(fr):
    cut = study(fr, (7.0, 0.0, 0.0), default=False, attribution=False)
    res = EA.analyse(cut, fr)
    assert res["family"]["divisors"] == [3, 3, 2, 1] and len(res["family"]["nulls"]) == 4
    assert rows(res)["default"] == "not_run" and "cut before the opening" in said(res, "default")
    lost = study(fr, (7.0, 0.0, 0.0), default=False)
    lost["jobs"]["C3"] = "no_eligible_point"
    lost["tuning"] = PW.tuning_record(fr, [("positive", a) for a in fr["tuning"]["tuned"]["positive"]]
                                      + [("default", "H"), ("default", "F")], no_point=[("default", "F")])
    assert len(EA.analyse(lost, fr)["family"]["nulls"]) == 4
    late = study(fr, (7.0, 0.0, 0.0))
    late["jobs"]["C3"] = "incomplete"
    del late["environments"]["default"]
    relabelled = copy.deepcopy(late)  # nothing is cut after the opening: the family would shrink
    relabelled["jobs"]["C3"] = relabelled["jobs"]["C4"] = "cut"
    relabelled["attribution"] = None
    with pytest.raises(EA.PerSeedError, match="opening"):
        EA.analyse(relabelled, fr)
    f = EA.analyse(late, fr)["family"]
    assert len(f["nulls"]) == 6 and f["nulls"]["default_superiority"]["p"] == 1.0 and f["divisors"][0] == 4
    with pytest.raises(EA.PerSeedError, match="order"):  # C4 is cut first
        EA.analyse(study(fr, default=False), fr)
    with pytest.raises(EA.PerSeedError, match="cut"):  # cut at the freeze, run nevertheless
        EA.analyse(study(fr), PW.draft(cuts=["C4"]))
    assert EA.analyse(study(fr, attribution=False), PW.draft(cuts=["C4"]))["descriptive"]["attribution"] == {}


def test_attribution_arms(fr):
    ps = study(fr, (7.0, 0.0, 0.0))
    ps["dropped_arms"] = ["H-fixed"]
    del ps["attribution"]["arms"]["H-fixed"]
    ps["tuning"] = PW.tuning_record(fr, [("positive", a) for a in fr["tuning"]["tuned"]["positive"]]
                                    + [("default", "H"), ("default", "F")], no_point=[("positive", "H-fixed")])
    imm = ps["environments"]["positive"]["references"]["immediate"]
    r = ps["attribution"]["arms"]["H-free"]
    ps["attribution"]["arms"]["H-free"] = PW.arm_record(
        [imm[i] if i < 3 else x for i, x in enumerate(r["is_bp"])], [i < 3 for i in range(10)], "H-free", "positive")
    res = EA.analyse(ps, fr)
    at = res["descriptive"]["attribution"]
    assert set(at) == {"F-belief", "H-free"} and at["H-free"]["difference"] is None and at["H-free"]["diverged"] == 3
    arms = res["descriptive"]["environments"]["positive"]["arms"]  # reported, no comparison
    assert arms["H-free"]["gain"] is None and "share_of_rule" not in arms["H-free"] and arms["F-belief"]["gain"]
    assert "no comparison" in RP.report(res, ps, fr)
    assert at["F-belief"]["difference"]["mean"] == pytest.approx(1.0) and at["F-belief"]["base"] == "F"
    assert rows(res)["positive"] == "hierarchy_better"
    ps["dropped_arms"] = []
    with pytest.raises(EA.PerSeedError):
        EA.analyse(ps, fr)


# ------------------------------------------------------------------------------------------------ input
def _put(path, v):
    def f(ps):
        d = ps
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = v
    return f


POS = ("environments", "positive")


@pytest.mark.parametrize("edit", [
    _put((*POS, "arms", "H", "is_bp", 4), float("nan")),
    _put((*POS, "arms", "H", "is_bp", 4), None),
    _put((*POS, "references", "belief", 0), float("inf")),
    lambda ps: [v.pop() for v in ps["environments"]["positive"]["arms"]["F"].values() if isinstance(v, list)],
    lambda ps: ps["environments"]["positive"]["seeds"].pop(),
    lambda ps: ps["environments"]["default"]["seeds"].reverse(),
    _put((*POS, "seeds", 0), 2_100_020),
    _put((*POS, "arms", "H", "cost_bp", 3), 0.0),
    _put((*POS, "arms", "H", "diverged", 3), 1),
    _put((*POS, "references", "twap", 3), 0.0),
    _put((*POS, "arms", "F", "expensive_share", 3), 0.5),
    _put((*POS, "arms", "H", "upper_share_b_above", 3), 1.5),
    _put(("tuning", "validation", "belief"), None),
    _put(("jobs", "C2"), "incomplete"),
    _put(("jobs", "C1"), "cut"),
    _put(("stop",), "futility"),
    _put(("kind",), "result"),
    _put(("alpha",), 0.1),
    lambda ps: ps["environments"].pop("negative"),
    lambda ps: ps["tuning"]["points"].pop(),
    lambda ps: ps["tuning"]["selected"].pop(0),
    _put(("tuning", "points", 0, "learning_rate"), 1e-2),
])
def test_bad_input_is_refused(fr, edit):
    ps = study(fr)
    edit(ps)
    with pytest.raises(EA.PerSeedError):
        EA.analyse(ps, fr)


def test_smoke_and_drafts_are_refused(fr):
    ps = study(fr)
    ps["kind"] = "smoke"
    with pytest.raises(PermissionError, match="smoke"):
        EA.analyse(ps, fr)
    ps["kind"] = "confirmation"
    with pytest.raises(PermissionError, match="frozen"):
        EA.analyse(ps, fr)


def test_constants_come_from_the_freeze(fr, monkeypatch):
    """`assay` and `family` read margins, levels and divisors from the freeze they are given."""
    ps = study(fr, (0.0, 0.0, 0.0))
    f2 = copy.deepcopy(fr)
    f2["analysis"]["nulls"]["positive_equivalence"]["margin_bp"] = 0.5
    f2["analysis"]["divisors"]["with_default"] = [8] * 6
    f2["analysis"]["assay"]["share"] = 0.99
    a, b = EA.family(ps, fr)["nulls"], EA.family(ps, f2)["nulls"]
    assert a["positive_equivalence"]["rejected"] and not b["positive_equivalence"]["rejected"]
    assert b["contrast"]["level"] == pytest.approx(0.05 / 8)
    assert EA.assay(ps, fr)["passed"] and not EA.assay(ps, f2)["passed"]


# ------------------------------------------------------------------------------------------------ files
@pytest.mark.parametrize("make", [
    lambda fr: study(fr, (7.0, 0.0, 0.0), div={("negative", "F", 2)}), lambda fr: study(fr, (-7.0, 1.0, 2.0), sd=3.0),
    lambda fr: study(fr, share=0.1), lambda fr: study(fr, div={("negative", "H", i) for i in range(3)}),
    lambda fr: study(fr, (3.0, 3.0, 0.0), default=False, attribution=False), lambda fr: stopped(fr, "futility"),
    lambda fr: stopped(fr, "not_paid")])
def test_command_and_independent_check(fr, tmp_path, make, capsys):
    ps, fz, out = make(fr), tmp_path / "freeze.json", tmp_path / "per_seed.json"
    fz.write_text(json.dumps(fr))
    ps["freeze_sha256"] = FZ.sha256(fz)
    out.write_text(json.dumps(ps))
    assert EA.main([str(out), str(fz), str(tmp_path)]) == 0
    md = (tmp_path / "report.md").read_text()
    assert "NOT A RESULT: the input is simulated" in md and "nan" not in md.lower().replace("nano", "")
    assert CK.main([str(tmp_path)]) == 0 and "analysis.json agrees" in capsys.readouterr().out
    if ps["environments"]:
        svg = (tmp_path / "per_seed.svg").read_text()
        assert svg.count("<circle") == N * (len(ps["environments"]) + 1) and "NOT A RESULT" in svg
        assert all(str(s) in md for s in fr["seeds"]["confirmation"])
    an = json.loads((tmp_path / "analysis.json").read_text())
    an["verdict"]["positive"]["row"] = "hierarchy_better" if an["verdict"]["positive"]["row"] != "hierarchy_better" else "inconclusive"
    (tmp_path / "analysis.json").write_text(json.dumps(an))
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        CK.main([str(tmp_path)])
    out.write_text(json.dumps(dict(ps, freeze_sha256="0" * 64)))
    with pytest.raises(EA.PerSeedError, match="another freeze"):
        EA.main([str(out), str(fz), str(tmp_path)])
    assert EA.main([str(out), str(fz)]) == 2  # no other option


def test_check_without_a_result(tmp_path, capsys):
    assert CK.main([str(tmp_path)]) == 1 and "NOT RUN" in capsys.readouterr().out


def test_report_names_the_grids_edge(fr):
    ps = study(fr)
    for p in ps["tuning"]["points"][-3 * 2:]:  # F, default: rate 1e-3, T 19.5 is best
        p["is_bp"] = 50.0 if p["horizon"] == "19.5" else 60.0
    ps["tuning"]["selected"][-1].update(learning_rate=1e-3, horizon="19.5")
    md = RP.report(EA.analyse(ps, fr), ps, fr)
    assert "selected, at the grid's edge in learning rate and horizon" in md
    # the order of the keys in the file does not matter
    f2 = json.loads(json.dumps(fr, sort_keys=True))
    assert EA.at_edge(dict(learning_rate=3e-4, horizon="19.5"), f2) == ["horizon"]
    assert EA.at_edge(dict(learning_rate=3e-4, horizon="5.6"), f2) == []


def test_selection_rule_and_futility_are_recomputed(fr):
    grid = list(itertools.product(fr["tuning"]["learning_rates"], ("1.6", "5.6", "19.5"), fr["seeds"]["tune"]))
    cell = {k: 60.0 for k in grid}
    assert EA.best_point(cell, fr)[1:] == (1e-4, "1.6")
    cell |= {(1e-4, "1.6", 2_000_000): None, (3e-4, "1.6", 2_000_000): 58.0, (1e-4, "19.5", 2_000_001): 58.0}
    assert EA.best_point(cell, fr) == (59.0, 1e-4, "19.5")  # tie: the smaller rate; a diverged point is out
    assert EA.best_point({k: None if k[2] == 2_000_001 else 1.0 for k in grid}, fr) is None
    ps = study(fr)
    ps["tuning"]["selected"][0]["horizon"] = "5.6"
    with pytest.raises(EA.PerSeedError, match="rule"):
        EA.analyse(ps, fr)
    ps = study(fr)
    for p in ps["tuning"]["points"]:
        p["is_bp"] = 65.0
    with pytest.raises(EA.PerSeedError, match="futility"):  # the study should have stopped
        EA.analyse(ps, fr)
    ps = stopped(fr, "futility")
    for p in ps["tuning"]["points"]:
        p["is_bp"] = 60.0
    with pytest.raises(EA.PerSeedError, match="futility"):
        EA.analyse(ps, fr)


def test_the_opening_row_fixes_the_jobs(fr):
    ps = study(fr)
    row = dict(kind="confirmation_open", row_id="simulated", config=dict(jobs=["C1", "C2", "C3", "C4"]),
               freeze_sha256=ps["freeze_sha256"], selection_sha256=ps["selection_sha256"])
    EA.check_opening(ps, [dict(kind="run"), row])
    for rows_ in ([], [row, row], [dict(row, config=dict(jobs=["C1", "C2"]))], [dict(row, row_id="x")],
                  [dict(row, selection_sha256="1" * 64)]):
        with pytest.raises(EA.PerSeedError):
            EA.check_opening(ps, rows_)
    ps = stopped(fr, "futility")
    EA.check_opening(ps, [])
    with pytest.raises(EA.PerSeedError):
        EA.check_opening(ps, [row])


def test_a_confirmation_is_read_under_its_freeze_or_its_repair(tmp_path, monkeypatch):
    """The command on a confirmation (simulated values, a made-up ledger): the last merge's file, unchanged code or a repair."""
    frozen = PW.draft(status="frozen")
    fz, f = tmp_path / "freeze.json", tmp_path / "per_seed.json"
    fz.write_text(json.dumps(frozen, indent=1))
    old = dict(freeze_sha256=FZ.sha256(fz), **{k: frozen[k] for k in ("protocol_sha256", "code_sha256")})
    ps = dict(study(frozen, (7.0, 0.0, 0.0)), kind="confirmation", freeze_sha256=old["freeze_sha256"])
    f.write_text(json.dumps(ps))
    rows = [dict(kind="confirmation_open", row_id="simulated", config=dict(jobs=["C1", "C2", "C3", "C4"]), selection_sha256=PW.SHA, **old)]
    merged = lambda fix=None: dict(kind="confirmation_result", row_id=str(len(rows)), repair=fix, outcome=dict(per_seed_sha256=FZ.sha256(f)))  # noqa: E731
    monkeypatch.setattr(XS, "_rows", lambda: list(rows))
    monkeypatch.setattr(XS.LG, "budget_rows", lambda p=None: list(rows))
    monkeypatch.setattr(XS, "study_repair", lambda r: None)  # tests/test_exec_streams.py
    go = lambda: EA.main([str(f), str(fz), str(tmp_path)])  # noqa: E731
    with pytest.raises(EA.PerSeedError, match="last merge"):
        go()
    rows.append(merged())
    assert go() == 0
    first = (tmp_path / "analysis.json").read_text()
    monkeypatch.setattr(XS, "code_digest", lambda: "a" * 64)
    with pytest.raises(PermissionError, match="repair row"):  # a changed analysis without its amendment
        go()
    fz.write_text(fz.read_text().replace(old["code_sha256"], "a" * 64))
    with pytest.raises(EA.PerSeedError, match="another freeze"):
        go()
    rows.append(dict(kind="merge_repair", row_id="r" * 32, opens="simulated", replaced=old, files={"C1": {"a": "b"}},
                     repaired=dict(old, code_sha256="a" * 64, freeze_sha256=FZ.sha256(fz))))
    with pytest.raises(EA.PerSeedError, match="merge runs again first"):
        go()
    rows.append(merged("r" * 32))
    assert go() == 0
    assert json.loads((tmp_path / "analysis.json").read_text())["digests"]["repair"] == "r" * 32
    assert (tmp_path / "analysis-before-rrrrrrrr.json").read_text() == first and (tmp_path / "report-before-rrrrrrrr.md").exists()


def test_a_budget_stop_before_any_tuning(fr):
    ps = stopped(fr, "not_paid")
    ps["tuning"] = dict(points=[], selected=[], validation=None)
    assert EA.analyse(ps, fr)["verdict"]["study"] == "not_run"
    ps["stop"] = "futility"
    with pytest.raises(EA.PerSeedError):
        EA.analyse(ps, fr)


def test_the_order_of_the_freezes_keys_changes_nothing(fr):
    ps = study(fr, (2.5, 2.5, 2.5), sd=1.0)
    for a in ("H", "F"):  # the same D in every environment: tied p-values
        for e in ("negative", "default"):
            arm, src = ps["environments"][e]["arms"][a], ps["environments"]["positive"]["arms"][a]
            shift = 20.0 if e == "default" else 0.0
            arm["is_bp"] = [x - shift for x in src["is_bp"]]
            arm["cost_bp"] = [x - 0.5 - s for x, s in zip(arm["is_bp"], arm["surcharge_bp"])]
    f2 = json.loads(json.dumps(fr, sort_keys=True))
    a, b = EA.analyse(ps, fr), EA.analyse(ps, f2)
    assert a["family"]["nulls"] == b["family"]["nulls"] and a["verdict"] == b["verdict"]


def test_identical_arms_do_not_stop_the_analysis(fr):
    ps = study(fr, (7.0, 0.0, 0.0))
    ps["environments"]["default"]["arms"]["H"] = copy.deepcopy(ps["environments"]["default"]["arms"]["F"])
    res = EA.analyse(ps, fr)
    f = res["family"]["nulls"]
    assert f["default_superiority"]["p"] == f["default_equivalence"]["p"] == 1.0
    assert "interval" not in f["default_equivalence"]
    assert rows(res)["positive"] == "hierarchy_better" and rows(res)["default"] == "inconclusive"
