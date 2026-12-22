"""Amendment A5 (docs/hrl-search.md): a common reference pace for both arms and a non-degeneracy
check. The predeclared acceptance failed in every configuration, so "common" is built, measured and
refused, and A3's "matched" stays the default. Each test fails on the code before A5 (no "common"
setting, no `xl/pace_common.json`, no non-degeneracy measure) and passes after."""
from __future__ import annotations

import dataclasses
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xl import marms as MA
from xl import pace as PC

CONFIGS = {"default": {}, "passive_off": {"shared": {"passive": False}},
           "queue_reset": {"shared": {"queue_reset": True}}, "split_f": {"f": {"embedding": "split"}}}


def _rows():
    return {r["name"]: r for r in json.loads(MA.PACE_COMMON_FILE.read_text())["calibrations"]}


def _bias(p, lv):
    return np.asarray(p[lv]["a"]["b"], np.float64)


def _passing(tmp_path, monkeypatch, fn=None, name="pace_common.json"):
    """A copy of the committed file in which every record is replaced by internally consistent
    synthetic evidence of a pass at rung 0 (the reported offsets kept), to test the mechanics of
    a passing calibration. Not a result. `fn` then tampers with the default record."""
    d = json.loads(MA.PACE_COMMON_FILE.read_text())
    for r in d["calibrations"]:
        passive = CONFIGS[r["name"]].get("shared", {}).get("passive", True)
        cp = lambda x: json.loads(json.dumps(x))  # noqa: E731 (no shared objects: tampering is local)
        oh = r["reported_h_offsets"]
        g = dict(cells={c: dict(mkt=0.001, pas=0.0) for c in PC.CELL_NAMES}, all_mkt=0.001, all_pas=0.0,
                 max_abs_mkt=0.001, max_abs_pas=0.0)
        r.update(passed=True, h_offsets=cp(oh), rung=0.0)
        r["check"].update(passed=True, f_offsets=cp(r["f_offsets"]), h_offsets=cp(oh), f_vs_reference=g,
                          h_vs_reference=cp(g), h_vs_f=cp(g))
        r["residual"].update(passed=True, check_stochastic_bp=0.1)
        r["nondegenerate"]["heads"]["common"] = {k: 0.05 for k in PC.head_names(1, passive)}
        r["nondegenerate"]["passed"] = True
        r["tried"] = [dict(rung=0.0, h_offsets=cp(oh), accepted=dict(f_vs_reference=True, h_vs_reference=True,
                                                                  h_vs_f=True, residual=True))]
        if fn and r["name"] == "default":
            fn(r)
    p = tmp_path / name
    p.write_text(json.dumps(d))
    if fn is None:
        monkeypatch.setattr(MA, "PACE_COMMON_FILE", p)
    return p


def _flags_only(tmp_path):
    """The committed records with only their pass flags, rung and offsets flipped (the review's
    fixture): their numbers still fail, so the loader must refuse them."""
    d = json.loads(MA.PACE_COMMON_FILE.read_text())
    for r in d["calibrations"]:
        r.update(passed=True, h_offsets=r["reported_h_offsets"], rung=r["reported_rung"])
        r["check"]["h_offsets"] = r["reported_h_offsets"]
        for k in ("check", "residual", "nondegenerate"):
            r[k]["passed"] = True
    p = tmp_path / "flags_only.json"
    p.write_text(json.dumps(d))
    return p


def test_common_pace_is_refused_while_no_calibration_passes(tmp_path):
    """The committed calibration records a failure in every configuration: "common" is refused
    (fail-closed), and the default stays A3's "matched"."""
    assert MA.ArmsCfg().shared.init_pace == "matched"
    rows = _rows()
    assert set(rows) == set(CONFIGS) and not any(r["passed"] for r in rows.values())
    flags = _flags_only(tmp_path)
    for name, over in CONFIGS.items():
        cfg = MA.cfg_from_dict(dict(over, shared=dict(over.get("shared", {}), init_pace="common")))
        r = rows[name]
        assert r["key"] == MA.pace_key(cfg, 20) and r["protocol"] == PC.PROTOCOL
        assert r["episodes"] == r["check"]["episodes"] == PC.PRODUCTION["episodes"]
        assert r["nondegenerate"]["replicates"] == PC.PRODUCTION["nd_replicates"]
        assert r["nondegenerate"]["episodes"] == PC.PRODUCTION["nd_episodes"]
        assert r["h_offsets"] is None and r["rung"] is None
        assert set(r["check"]["f_vs_reference"]["cells"]) == set(PC.CELL_NAMES)
        with pytest.raises(ValueError):
            MA.make_arms(cfg, 20)
        with pytest.raises(ValueError):
            MA.common_offsets(cfg, 20)
        # flipping the flags does not make a failing record pass: the numbers are rechecked
        with pytest.raises(ValueError, match="not a passing calibration"):
            MA.common_offsets(cfg, 20, flags)
        why = PC.check_common_record(json.loads(flags.read_text())["calibrations"][list(CONFIGS).index(name)],
                                     1, cfg.shared.passive)
        assert any("f_vs_reference" in w for w in why), why


def test_a_passing_common_calibration_is_used_and_bound_to_its_key(tmp_path, monkeypatch):
    """With a passing record (constructed here, not a result): both arms get its offsets, F is
    no longer at zero, H's upper level is at its rung; any other key, reference, rung or failed
    check is refused."""
    path = _passing(tmp_path, monkeypatch)
    cfg = MA.cfg_from_dict(dict(shared=dict(init_pace="common")))
    h, f, _ = MA.make_arms(cfg, 20)
    c = MA.common_offsets(cfg, 20)
    row = _rows()["default"]
    assert c["H"] == row["reported_h_offsets"] and c["F"] == row["f_offsets"] and c["rung"] == 0.0
    k = jax.random.PRNGKey(0)
    gh, gf = h.init(k), f.init(k)
    bh, bf = MA.init_h(k, cfg, 20), MA.init_f(k, cfg, 20, f.f_hidden)
    np.testing.assert_allclose(_bias(gh, "up0") - _bias(bh, "up0"), c["H"]["up0"][0], atol=1e-6)
    np.testing.assert_allclose(_bias(gh, "lo") - _bias(bh, "lo"), c["H"]["lo"], atol=1e-6)
    np.testing.assert_allclose(_bias(gf, "f") - _bias(bf, "f"), c["F"]["f"], atol=1e-6)
    assert min(abs(x) for x in c["F"]["f"]) > 0.5, c["F"]  # F is no longer at zero offsets
    assert c["rung"] in MA.UPPER_RUNGS and c["H"]["up0"] == [c["rung"]]
    for over in (dict(h=dict(cadences=[6, 1], upper_hidden=[64, 64])), dict(shared=dict(net="mlp")),
                 dict(shared=dict(inputs="none"))):
        over = dict(over, shared=dict(over.get("shared", {}), init_pace="common"))
        with pytest.raises(ValueError, match="no common-pace calibration"):
            MA.make_arms(MA.cfg_from_dict(over), 20)
    with pytest.raises(ValueError, match="no common-pace calibration"):
        MA.make_arms(cfg, 4)
    # the compute-matched F has the default's key (its structure and width are the joint F's)
    cm = MA.cfg_from_dict(dict(shared=dict(init_pace="common"), f=dict(compute_matched=True)))
    assert MA.pace_key(cm, 20) == MA.pace_key(cfg, 20) and MA.common_offsets(cm, 20) == c
    keys = {json.dumps(MA.pace_key(MA.cfg_from_dict(o), 20), sort_keys=True) for o in CONFIGS.values()}
    assert len(keys) == len(CONFIGS)
    for fn in (lambda r: r["reference"].update(shares=[0.05, 0.05]),
               lambda r: r["check"].update(passed=False), lambda r: r["residual"].update(passed=False),
               lambda r: r["nondegenerate"].update(passed=False), lambda r: r.update(passed=False),
               lambda r: r.update(rung=8.0) or r["h_offsets"].update(up0=[8.0]),
               lambda r: r["h_offsets"].update(up0=[r["rung"] + 0.5]),
               lambda r: r["f_offsets"].update(f=[0.0]), lambda r: r["f_offsets"].update(f=[float("nan"), 0.0]),
               lambda r: r["check"]["h_vs_f"]["cells"]["D2_t0"].update(mkt=0.011),
               lambda r: r["check"]["h_vs_f"]["cells"].pop("D24_t2"),
               lambda r: r["check"]["f_vs_reference"].update(all_pas=0.003),
               lambda r: r["check"]["f_vs_reference"]["cells"]["D6_t1"].update(pas=float("nan")),
               lambda r: r["residual"].update(check_stochastic_bp=0.95),
               lambda r: r["nondegenerate"]["heads"]["common"].update({"H:lo.passive": 0.009}),
               lambda r: r["nondegenerate"]["heads"]["common"].pop("F:f.passive"),
               lambda r: r["nondegenerate"].update(replicates=4), lambda r: r.update(episodes=8),
               lambda r: r["check"].update(episodes=8), lambda r: r.update(protocol="A5-v0"),
               lambda r: r["check"].update(accept_cell=0.02),
               lambda r: r["f_offsets"].update(f=[-3.0, -3.0]),
               lambda r: r["h_offsets"].update(lo=[-2.0, -2.0]),
               lambda r: r.update(tried=[dict(r["tried"][0], accepted=dict(r["tried"][0]["accepted"], residual=False))]),
               lambda r: r.update(tried=[dict(rung=0.0, h_offsets=r["h_offsets"], accepted={"x": True})] + r["tried"])):
        p = _passing(tmp_path, monkeypatch, fn, name="tampered.json")
        with pytest.raises(ValueError):
            MA.common_offsets(cfg, 20, p)
    assert MA.common_offsets(cfg, 20, path) == c


def test_the_named_settings_remain():
    m = MA.ArmsCfg()
    assert m.shared.init_pace == "matched"
    h, f, _ = MA.make_arms(m, 20)
    k = jax.random.PRNGKey(1)
    assert MA.init_offsets(m, 20, "F") is None and MA.init_offsets(m, 20, "H") == MA.pace_offsets(m, 20)
    np.testing.assert_array_equal(_bias(f.init(k), "f"), _bias(MA.init_f(k, m, 20, f.f_hidden), "f"))
    d = MA.cfg_from_dict(dict(shared=dict(init_pace="default")))
    assert MA.init_offsets(d, 20, "H") is None and MA.init_offsets(d, 20, "F") is None
    with pytest.raises(ValueError):
        MA.cfg_from_dict(dict(shared=dict(init_pace="reference")))


def test_the_check_stream_records_why_no_calibration_passes():
    """The committed checks (128 episodes of `pace_check`, initialisations 804-807): F against the
    reference fails A3's acceptance in every configuration, by more than the cell tolerance in
    the least liquid tercile; the residual at initialisation is within its acceptance; every rung
    was tried. Then live, on 8 other episodes of `pace_check` with seed 0's initialisation
    (neither the calibration's nor the check's), stochastic: with the reported offsets, F's
    first-hour market fill in the least liquid tercile is below the reference's by more than 1 pp,
    and its pooled legs are within 1.5 pp (the gap is in the cells, not in the pooled pace)."""
    for name, r in _rows().items():
        v = r["check"]["f_vs_reference"]
        assert not r["check"]["passed"] and v["max_abs_mkt"] > PC.ACCEPT_CELL, name
        assert r["residual"]["passed"] and abs(r["residual"]["check_stochastic_bp"]) <= PC.ACCEPT_RESIDUAL_BP
        assert PC.ACCEPT_RESIDUAL_BP == pytest.approx(0.9319778, abs=1e-6)
        assert [t["rung"] for t in r["tried"]] == list(PC.UPPER_RUNGS), name
        assert not any(all(t["accepted"].values()) for t in r["tried"]), name
        assert r["reference"]["shares"] == list(PC.REFERENCE)
    import run_mandate as R
    sc = R.SCALES["full"]
    rc, pe, be = R.setup(sc)
    norm = R.fit_normalizer(dataclasses.replace(sc, norm_episodes=4), rc, pe)
    ep = PC.episodes(rc, pe, "pace_check", 8, norm)
    keys = jax.random.split(jax.random.PRNGKey(11), 8)
    adv = np.asarray(pe.adv)
    fh, _ = PC.reference_fn(rc, be, pe)(ep, keys)
    ref = PC.cells(fh, adv)
    f = MA.make_arms(MA.cfg_from_dict(dict(shared=dict(init_pace="default"))), be.n)[1]
    out, _ = PC.rollout_fn(f, rc, be, pe, False)(PC.stack(PC.init_params(f, (0,), _rows()["default"]["f_offsets"])),
                                                 jax.tree_util.tree_map(lambda a: a[None], ep), keys[None])
    got = PC.cells(jax.tree_util.tree_map(lambda a: a[0], out), adv)
    for leg in ("mkt", "pas"):
        assert abs(got["all"][leg] - ref["all"][leg]) < 0.015, (leg, got["all"], ref["all"])
    t0 = [c for c in ref if c.endswith("_t0")]
    w = np.array([ref[c]["w"] for c in t0])
    gap_t0 = float(np.dot(w, [got[c]["mkt"] - ref[c]["mkt"] for c in t0]) / w.sum())
    assert gap_t0 < -0.01, gap_t0


def test_non_degeneracy_passes_for_common_and_fails_for_matched():
    """The committed measure: every head of both arms reaches the threshold with the common
    calibration's reported offsets in every configuration, and H's hour-share head falls short of
    it under A3's "matched" (so do the executing heads of both arms there). Then live,
    on 4 episodes of `pace_check` and 8 noise draws: H's hour-share head moves the first-hour fills
    by more than the threshold under "common" and by less than a tenth of it under "matched"."""
    for name, r in _rows().items():
        nd = r["nondegenerate"]
        assert nd["threshold"] == PC.ND_THRESHOLD == 0.01
        assert nd["passed"] and nd["passed_by_mode"]["common"], name
        assert all(v < PC.ND_THRESHOLD for v in nd["heads"]["matched"].values()), name
        assert all(v >= PC.ND_THRESHOLD for v in nd["heads"]["common"].values()), name
        want = {"H:up0.share", "H:lo.market", "F:f.market"} | (
            {"H:lo.passive", "F:f.passive"} if CONFIGS[name].get("shared", {}).get("passive", True) else set())
        assert set(nd["heads"]["common"]) == want, name
        assert not nd["passed_by_mode"]["matched"] and nd["heads"]["matched"]["H:up0.share"] < PC.ND_THRESHOLD, name
    import run_mandate as R
    sc = R.SCALES["full"]
    rc, pe, be = R.setup(sc)
    norm = R.fit_normalizer(dataclasses.replace(sc, norm_episodes=4), rc, pe)
    ep = PC.episodes(rc, pe, "pace_check", 4, norm)
    nR = 8
    h = MA.make_arms(MA.cfg_from_dict(dict(shared=dict(init_pace="default"))), be.n)[0]
    fn = PC.rollout_fn(h, rc, be, pe, False)
    keys = jax.random.split(jax.random.PRNGKey(3), nR * 4).reshape(nR, 4, -1)
    epR = jax.tree_util.tree_map(lambda a: jnp.stack([a] * nR), ep)
    got = {}
    for mode, off in (("common", _rows()["default"]["reported_h_offsets"]),
                      ("matched", MA.pace_offsets(MA.ArmsCfg(), be.n))):
        p = PC.isolate(PC.init_params(h, (804,), off)[0], ("up0", None))
        assert float(p["lo"]["log_std"].max()) == PC.LOG_STD_OFF and float(p["up0"]["log_std"].min()) == 0.0
        fh, _ = fn(PC.stack([p] * nR), epR, keys)
        got[mode] = PC.spread(fh)
    assert got["common"] > PC.ND_THRESHOLD and got["matched"] < PC.ND_THRESHOLD / 10, got


def test_the_spread_measure():
    """16th-84th percentile range over draws, per parent, weighted by |q| B; zero for identical
    draws; unscored parents left out."""
    draws = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    q = np.ones((5, 1, 2))
    B = np.array([1.0, 3.0]).reshape(1, 1, 2) * np.ones((5, 1, 2))
    mk = np.stack([np.array([[x, 2 * x]]) for x in draws])  # parent 1 twice as spread as parent 0
    fh = dict(q=q, B=B, mkt=mk, pas=np.zeros_like(mk))
    lo, hi = np.quantile(draws, (0.16, 0.84))
    assert PC.spread(fh) == pytest.approx((1 * (hi - lo) + 3 * 2 * (hi - lo)) / 4)
    fh["pas"] = -0.5 * mk  # market and passive add up: half the range
    assert PC.spread(fh) == pytest.approx(0.5 * (1 * (hi - lo) + 3 * 2 * (hi - lo)) / 4)
    fh = dict(q=q, B=B, mkt=np.stack([np.array([[0.2, 0.2]])] * 5), pas=np.zeros((5, 1, 2)))
    assert PC.spread(fh) == 0.0
    q2 = q.copy()
    q2[..., 0] = 0.0  # an unscored parent does not count
    fh = dict(q=q2, B=B, mkt=mk, pas=np.zeros_like(mk))
    assert PC.spread(fh) == pytest.approx(2 * (hi - lo))


def test_isolate_holds_every_other_head_at_its_mean():
    for over in (dict(), dict(shared=dict(passive=False))):
        cfg = MA.cfg_from_dict(dict(over, shared=dict(over.get("shared", {}), init_pace="default")))
        for arm in MA.make_arms(cfg, 20)[:2]:
            p = arm.init(jax.random.PRNGKey(0))
            hs = PC.heads(arm)
            assert {f"{arm.name}:{PC.head_name(h)}" for h in hs} <= PC.head_names(1, cfg.shared.passive)
            for hd in hs:
                q = PC.isolate(p, hd)
                for lv in p:
                    ls = np.asarray(q[lv]["log_std"])
                    keep = np.zeros(ls.shape, bool)
                    if lv == hd[0]:
                        keep[:] = hd[1] is None
                        if hd[1] is not None:
                            keep[hd[1]] = True
                    np.testing.assert_array_equal(ls[keep], np.asarray(p[lv]["log_std"])[keep])
                    assert np.all(ls[~keep] == PC.LOG_STD_OFF)
                    np.testing.assert_array_equal(np.asarray(q[lv]["a"]["b"]), np.asarray(p[lv]["a"]["b"]))


def test_eligibility_follows_the_default_of_every_cycle(tmp_path, monkeypatch):
    """A5 was not adopted: A3's "matched" is the default every eligibility rule encodes, and the
    two other settings are labelled departures (a passing "common" record would still be one,
    until an amendment adopts it)."""
    import run_mandate as R
    plan = dict(legacy_tuning=False, rate_check=True, scale="full")
    assert R.a3_departures(MA.ArmsCfg(), plan, 20) == []
    assert dict(R.CYCLE_DEFAULTS)["init_pace"] == MA.Shared().init_pace == "matched"
    for mode in ("common", "default"):
        cfg = MA.cfg_from_dict(dict(shared=dict(init_pace=mode)))
        assert R.a3_departures(cfg, plan, 20) == [f"shared.init_pace = {mode!r}"]
    # the manifest records both arms' offsets (and, under common, the rung and the reference)
    assert R.pace_identity(MA.ArmsCfg(), 20) == dict(mode="matched", H=MA.pace_offsets(MA.ArmsCfg(), 20), F=None)
    assert R.pace_identity(MA.cfg_from_dict(dict(shared=dict(init_pace="default"))), 20) is None
    with pytest.raises(ValueError):
        R.pace_identity(MA.cfg_from_dict(dict(shared=dict(init_pace="common"))), 20)
    _passing(tmp_path, monkeypatch)
    cfg = MA.cfg_from_dict(dict(shared=dict(init_pace="common")))
    c = MA.common_offsets(cfg, 20)
    assert R.pace_identity(cfg, 20) == dict(mode="common", H=c["H"], F=c["F"], rung=c["rung"],
                                            reference=list(MA.REFERENCE))
    rows = {r["field"]: r for r in MA.parity_list(MA.ArmsCfg(), 20)}
    assert rows["shared.init_pace"]["value"] == "matched" and not rows["shared.init_pace"]["changed"]


def test_the_reference_is_the_grids_central_member():
    from xl import mtask as T
    names = list(T.FIXED_PACE)
    assert PC.REFERENCE_NAME == names[len(names) // 2] == "fixed_m1_p1"
    assert PC.REFERENCE == (T.FIXED_MARKET[1], T.FIXED_PASSIVE[1]) == MA.REFERENCE
    assert PC.REFERENCE[0] == pytest.approx(1 - 0.5 ** (1 / 24))
