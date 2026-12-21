"""Amendment A5 (docs/hrl-search.md): a common reference pace for both arms and a non-degeneracy
check. Each test fails on the code before A5 (no "common" setting, no `xl/pace_common.json`, A3's
matched pace the default) and passes after."""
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


def test_common_pace_is_the_default_and_is_bound_to_its_key(tmp_path):
    cfg = MA.ArmsCfg()
    assert cfg.shared.init_pace == "common"
    h, f, _ = MA.make_arms(cfg, 20)
    c = MA.common_offsets(cfg, 20)
    row = _rows()["default"]
    assert row["key"] == MA.pace_key(cfg, 20) and c["H"] == row["h_offsets"] and c["F"] == row["f_offsets"]
    k = jax.random.PRNGKey(0)
    gh, gf = h.init(k), f.init(k)
    bh, bf = MA.init_h(k, cfg, 20), MA.init_f(k, cfg, 20, f.f_hidden)
    np.testing.assert_allclose(_bias(gh, "up0") - _bias(bh, "up0"), c["H"]["up0"][0], atol=1e-6)
    np.testing.assert_allclose(_bias(gh, "lo") - _bias(bh, "lo"), c["H"]["lo"], atol=1e-6)
    np.testing.assert_allclose(_bias(gf, "f") - _bias(bf, "f"), c["F"]["f"], atol=1e-6)
    # F is no longer at zero offsets; H's upper level is at a rung of the ladder, never saturated
    assert min(abs(x) for x in c["F"]["f"]) > 0.5, c["F"]
    assert c["rung"] in MA.UPPER_RUNGS and c["rung"] <= 3.0 and c["H"]["up0"] == [c["rung"]]
    # another key: refused (no calibration), whatever the structure that changed
    for over in (dict(h=dict(cadences=[6, 1], upper_hidden=[64, 64])), dict(shared=dict(net="mlp")),
                 dict(shared=dict(inputs="none"))):
        with pytest.raises(ValueError, match="no common-pace calibration"):
            MA.make_arms(MA.cfg_from_dict(over), 20)
    with pytest.raises(ValueError, match="no common-pace calibration"):
        MA.make_arms(cfg, 4)
    # the compute-matched F has the default's key (its structure and width are the joint F's)
    cm = MA.cfg_from_dict(dict(f=dict(compute_matched=True)))
    assert MA.pace_key(cm, 20) == MA.pace_key(cfg, 20)
    assert MA.common_offsets(cm, 20) == c
    # each calibrated configuration has a key of its own
    keys = {json.dumps(MA.pace_key(MA.cfg_from_dict(o), 20), sort_keys=True) for o in CONFIGS.values()}
    assert len(keys) == len(CONFIGS)
    # a tampered file is refused: another reference, a failed check, an upper offset off the ladder
    base = json.loads(MA.PACE_COMMON_FILE.read_text())

    def tampered(fn):
        d = json.loads(json.dumps(base))
        r = next(r for r in d["calibrations"] if r["name"] == "default")
        fn(r)
        p = tmp_path / "pace_common.json"
        p.write_text(json.dumps(d))
        return p
    MA.common_offsets(cfg, 20, tampered(lambda r: None))
    for fn in (lambda r: r["reference"].update(shares=[0.05, 0.05]),
               lambda r: r["check"].update(passed=False), lambda r: r["residual"].update(passed=False),
               lambda r: r["nondegenerate"].update(passed=False), lambda r: r.update(passed=False),
               lambda r: r.update(rung=8.0) or r["h_offsets"].update(up0=[8.0]),
               lambda r: r["h_offsets"].update(up0=[r["rung"] + 0.5]),
               lambda r: r["f_offsets"].update(f=[0.0]), lambda r: r["f_offsets"].update(f=[float("nan"), 0.0])):
        with pytest.raises(ValueError):
            MA.common_offsets(cfg, 20, tampered(fn))


def test_the_named_settings_remain():
    m = MA.cfg_from_dict(dict(shared=dict(init_pace="matched")))
    h, f, _ = MA.make_arms(m, 20)
    k = jax.random.PRNGKey(1)
    assert MA.init_offsets(m, 20, "F") is None and MA.init_offsets(m, 20, "H") == MA.pace_offsets(m, 20)
    np.testing.assert_array_equal(_bias(f.init(k), "f"), _bias(MA.init_f(k, m, 20, f.f_hidden), "f"))
    d = MA.cfg_from_dict(dict(shared=dict(init_pace="default")))
    assert MA.init_offsets(d, 20, "H") is None and MA.init_offsets(d, 20, "F") is None
    with pytest.raises(ValueError):
        MA.cfg_from_dict(dict(shared=dict(init_pace="reference")))


def test_both_arms_meet_the_acceptance_on_the_check_stream():
    """The committed checks (128 episodes of `pace_check`, initialisations 804-807): F against the
    reference, H against the reference and H against F within A3's acceptance per leg, and the
    residual within a quarter of MRE_dev; then a live check on 8 other episodes of `pace_check`
    with seed 0's initialisation (neither the calibration's nor the check's), stochastic: each arm's
    pooled first-hour legs within 1.5 pp of the reference's (8 episodes: sampling noise)."""
    rows = _rows()
    assert set(rows) == set(CONFIGS)
    for name, over in CONFIGS.items():
        r = rows[name]
        assert r["passed"] and r["key"] == MA.pace_key(MA.cfg_from_dict(over), 20), name
        for g in ("f_vs_reference", "h_vs_reference", "h_vs_f"):
            v = r["check"][g]
            assert abs(v["all_mkt"]) <= PC.ACCEPT_POOLED and abs(v["all_pas"]) <= PC.ACCEPT_POOLED, (name, g)
            assert v["max_abs_mkt"] <= PC.ACCEPT_CELL and v["max_abs_pas"] <= PC.ACCEPT_CELL, (name, g)
        assert abs(r["residual"]["check_stochastic_bp"]) <= PC.ACCEPT_RESIDUAL_BP == pytest.approx(0.9319778, abs=1e-6)
        assert r["reference"]["shares"] == list(PC.REFERENCE)
    import run_mandate as R
    sc = R.SCALES["full"]
    rc, pe, be = R.setup(sc)
    norm = R.fit_normalizer(dataclasses.replace(sc, norm_episodes=4), rc, pe)
    ep = PC.episodes(rc, pe, "pace_check", 8, norm)
    keys = jax.random.split(jax.random.PRNGKey(11), 8)
    adv = np.asarray(pe.adv)
    fh, _ = PC.reference_fn(rc, be, pe)(ep, keys)
    ref = PC.cells(fh, adv)["all"]
    cfg = MA.ArmsCfg()
    h, f, _ = MA.make_arms(cfg, be.n)
    c = MA.common_offsets(cfg, be.n)
    ep1 = jax.tree_util.tree_map(lambda a: a[None], ep)
    for arm in (h, f):
        out, _ = PC.rollout_fn(arm, rc, be, pe, False)(PC.stack(PC.init_params(arm, (0,), c[arm.name])), ep1, keys[None])
        got = PC.cells(jax.tree_util.tree_map(lambda a: a[0], out), adv)["all"]
        for leg in ("mkt", "pas"):
            assert abs(got[leg] - ref[leg]) < 0.015, (arm.name, leg, got, ref)


def test_non_degeneracy_passes_for_common_and_fails_for_matched():
    """The committed measure: every head of both arms reaches the threshold under "common" in
    every configuration, and H's hour-share head falls short of it under A3's "matched". Then live,
    on 4 episodes of `pace_check` and 8 noise draws: H's hour-share head moves the first-hour fills
    by more than the threshold under "common" and by less than a tenth of it under "matched"."""
    for name, r in _rows().items():
        nd = r["nondegenerate"]
        assert nd["threshold"] == PC.ND_THRESHOLD == 0.01
        assert nd["passed"] and nd["passed_by_mode"]["common"], name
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
    h = MA.make_arms(MA.ArmsCfg(), be.n)[0]
    fn = PC.rollout_fn(h, rc, be, pe, False)
    keys = jax.random.split(jax.random.PRNGKey(3), nR * 4).reshape(nR, 4, -1)
    epR = jax.tree_util.tree_map(lambda a: jnp.stack([a] * nR), ep)
    got = {}
    for mode, off in (("common", MA.common_offsets(MA.ArmsCfg(), be.n)["H"]),
                      ("matched", MA.pace_offsets(MA.ArmsCfg(), be.n))):
        p = PC.isolate(PC.init_params(h, (804,), off)[0], ("up0", None))
        assert float(p["lo"]["log_std"].max()) == PC.LOG_STD_OFF and float(p["up0"]["log_std"].min()) == 0.0
        fh, _ = fn(PC.stack([p] * nR), epR, keys)
        got[mode] = PC.spread(fh)
    assert got["common"] > PC.ND_THRESHOLD and got["matched"] < PC.ND_THRESHOLD / 10, got


def test_the_spread_measure():
    """16th-84th percentile range over draws, per parent, notional-weighted; zero for identical draws."""
    q = np.ones((5, 1, 2))
    B = np.array([1.0, 3.0]).reshape(1, 1, 2) * np.ones((5, 1, 2))
    mk = np.stack([np.full((1, 2), x) for x in (0.1, 0.2, 0.3, 0.4, 0.5)])
    fh = dict(q=q, B=B, mkt=mk, pas=np.zeros_like(mk))
    lo, hi = np.quantile(np.array([0.1, 0.2, 0.3, 0.4, 0.5]), (0.16, 0.84))
    assert PC.spread(fh) == pytest.approx(hi - lo)
    fh["mkt"] = np.stack([np.array([[0.2, 0.2]])] * 5)
    assert PC.spread(fh) == 0.0
    q2 = q.copy()
    q2[..., 0] = 0.0  # an unscored parent does not count
    fh = dict(q=q2, B=B, mkt=mk * np.array([0.0, 1.0]), pas=np.zeros_like(mk))
    assert PC.spread(fh) == pytest.approx(hi - lo)


def test_eligibility_follows_the_new_default():
    import run_mandate as R
    plan = dict(legacy_tuning=False, rate_check=True, scale="full")
    assert R.a3_departures(MA.ArmsCfg(), plan, 20) == []
    for mode in ("matched", "default"):
        cfg = MA.cfg_from_dict(dict(shared=dict(init_pace=mode)))
        assert R.a3_departures(cfg, plan, 20) == [f"shared.init_pace = {mode!r}"]
    assert dict(R.CYCLE_DEFAULTS)["init_pace"] == MA.Shared().init_pace == "common"
    # the manifest records both arms' offsets and the rung
    pid = R.pace_identity(MA.ArmsCfg(), 20)
    c = MA.common_offsets(MA.ArmsCfg(), 20)
    assert pid == dict(mode="common", H=c["H"], F=c["F"], rung=c["rung"], reference=list(MA.REFERENCE))
    assert R.pace_identity(MA.cfg_from_dict(dict(shared=dict(init_pace="matched"))), 20)["F"] is None
    assert R.pace_identity(MA.cfg_from_dict(dict(shared=dict(init_pace="default"))), 20) is None
    # the change-parity list shows init_pace as a shared value at its default
    rows = {r["field"]: r for r in MA.parity_list(MA.ArmsCfg(), 20)}
    assert rows["shared.init_pace"]["value"] == '"common"' and not rows["shared.init_pace"]["changed"]


def test_the_reference_is_the_grids_central_member():
    from xl import mtask as T
    names = list(T.FIXED_PACE)
    assert PC.REFERENCE_NAME == names[len(names) // 2] == "fixed_m1_p1"
    assert PC.REFERENCE == (T.FIXED_MARKET[1], T.FIXED_PASSIVE[1]) == MA.REFERENCE
    assert PC.REFERENCE[0] == pytest.approx(1 - 0.5 ** (1 / 24))
