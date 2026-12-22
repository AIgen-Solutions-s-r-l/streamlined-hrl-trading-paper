"""Prerequisites of cycles mandate-sim-08 (three-level hierarchy) and mandate-sim-09 (regime
inputs), and amendment A6 in the runner (docs/hrl-search.md, A6 and A7)."""
from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import run_mandate as R
from helpers import eltra_ref
from xl import campaign as C
from xl import marms as MA
from xl import mtask as T
from xl import pace as PC
from xl.config import PPOConfig
from xl.market import Need

from test_mandate import _floor_params, cell, eps, first, run
from test_review3 import TINY

CONFIGS = Path(R.HERE) / "configs"
THREE = dict(h=dict(cadences=[4, 1], upper_hidden=[64, 64]))
REGIME = dict(shared=dict(inputs="eltra"))


def cfg_file(name: str) -> MA.ArmsCfg:
    return R.arms_cfg(R.SCALES["full"], CONFIGS / f"{name}.json")


def small(over: dict, **sh) -> MA.ArmsCfg:
    """A small configuration without matched pace (calibrated for preset m only)."""
    s = dict(over.get("shared", {}), lambda_clock="decision", n_envs=2, init_pace="default",
             ppo=dict(epochs=1, minibatches=2), **sh)
    return MA.cfg_from_dict(dict(over, shared=s))


def episode_batch(rc, pe, cfg, n=1):
    """Episodes with the configuration's market inputs; the regime inputs are distinct numbers per
    hour, asset and output."""
    ep = eps(rc, pe, n, feats=cfg.shared.inputs == "feats")
    if cfg.shared.inputs == "eltra":
        ep = ep._replace(skb=jax.random.normal(jax.random.PRNGKey(3), ep.close.shape + (8,)))
    return ep


# ------------------------------------------------------------------------------------------------
# The two configurations
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,changed", [
    ("mandate-sim-08", {"shared.lambda_clock", "h.cadences", "h.upper_hidden"}),
    ("mandate-sim-09", {"shared.lambda_clock", "shared.inputs"})])
def test_the_configurations_change_only_what_the_plan_names(name, changed):
    cfg = cfg_file(name)
    rows = MA.parity_list(cfg, 20)
    assert {r["field"] for r in rows if r["changed"]} == changed
    assert cfg.shared.lambda_clock == "decision" and cfg.shared.init_pace == "matched"
    h, f, info = MA.make_arms(cfg, 20)  # its calibration exists and passed
    k = jax.random.PRNGKey(0)
    assert MA.n_params(h.init(k)) == info["h_params"] and MA.n_params(f.init(k)) == info["f_params"]
    assert abs(info["ratio"] - 1) <= MA.PARAM_TOL and cfg.f == MA.FCfg()  # the joint-embedding F
    lam = {MA.level_lambda(a, lv, 12) for a in (h, f) for lv in a.levels()}
    assert lam == {cfg.shared.ppo.gae_lambda}  # lambda per decision at every level of both arms


@pytest.mark.parametrize("name,record", [("mandate-sim-08", "three_level"), ("mandate-sim-09", "eltra")])
def test_the_calibration_records_meet_a3s_acceptance(name, record):
    r = MA.pace_record(cfg_file(name), 20)
    c = r["check"]
    assert r["name"] == record and r["episodes"] == c["episodes"] == 128
    assert r["stream"] == "pace_calib" and c["stream"] == "pace_check"
    assert tuple(r["init_seeds"]) == PC.INIT_SEEDS and tuple(c["init_seeds"]) == PC.CHECK_SEEDS
    assert (c["accept_pooled"], c["accept_cell"]) == (PC.ACCEPT_POOLED, PC.ACCEPT_CELL)
    assert c["passed"] is True and PC.accepted(c)  # recomputed from its numbers


def test_a_matched_record_is_never_trusted_on_its_flag(tmp_path):
    """Review of this change, findings 1 and 2: each tampered record keeps `passed: true`."""
    cfg = cfg_file("mandate-sim-08")
    d = json.loads(MA.PACE_FILE.read_text())
    f = tmp_path / "p.json"

    def edit(fn):
        x = json.loads(json.dumps(d))
        r = next(r for r in x["calibrations"] if r["name"] == "three_level")
        fn(r)
        f.write_text(json.dumps(x))
        return MA.pace_offsets(cfg, 20, f)
    assert edit(lambda r: None) == MA.pace_offsets(cfg, 20)
    for fn in (lambda r: r.update(episodes=16), lambda r: r["check"].update(episodes=16),
               lambda r: r["check"]["cells"].pop("D24_t0"), lambda r: r["check"].pop("cells"),
               lambda r: r["check"]["cells"]["D2_t1"].update(mkt=float("nan")),
               lambda r: r["check"]["cells"]["D2_t1"].update(mkt=0.02),
               lambda r: r["check"].update(max_abs_mkt=0.02), lambda r: r["check"].update(all_pas=0.003),
               lambda r: r["check"].update(accept_cell=0.05), lambda r: r["check"].update(failed_episodes=1),
               lambda r: r["check"].update(stream="pace_calib"), lambda r: r["check"].update(init_seeds=[0, 1, 2, 3]),
               lambda r: r["h_offsets"].update(up1=[7.0]), lambda r: r["h_offsets"].update(lo=[True, 0.0])):
        with pytest.raises(ValueError):
            edit(fn)


def test_offsets_with_two_upper_levels():
    assert PC.offsets_of((1, 2, 3)) == {"up0": [1.0], "lo": [2.0, 3.0]}
    assert PC.offsets_of((1, 2, 3), 2) == {"up0": [1.0], "up1": [1.0], "lo": [2.0, 3.0]}
    cfg = cfg_file("mandate-sim-08")
    off = MA.pace_offsets(cfg, 20)
    h = MA.make_arms(cfg, 20)[0]
    k = jax.random.PRNGKey(0)
    got, base = h.init(k), MA.init_h(k, cfg, 20)
    for lv in ("up0", "up1", "lo"):
        np.testing.assert_allclose(np.asarray(got[lv]["a"]["b"] - base[lv]["a"]["b"]),
                                   np.broadcast_to(off[lv], base[lv]["a"]["b"].shape), atol=1e-6)


def test_matched_pace_closes_the_three_level_first_hour_gap():
    """As test_review3's check of the default configuration: 8 episodes of `pace_check`, seed 0's
    initialisation, stochastic untrained policies."""
    sc = R.SCALES["full"]
    rc, pe, be = R.setup(sc)
    ep = PC.episodes(rc, pe, "pace_check", 8, R.fit_normalizer(dataclasses.replace(sc, norm_episodes=4), rc, pe))
    ep, keys = jax.tree_util.tree_map(lambda a: a[None], ep), jax.random.split(jax.random.PRNGKey(11), 8)[None]
    cfg = cfg_file("mandate-sim-08")
    h, f, _ = MA.make_arms(cfg, be.n)
    out = {}
    for name, arm, off in (("F", f, None), ("H0", h, None), ("H", h, MA.pace_offsets(cfg, be.n))):
        fh, _ = PC.rollout_fn(arm, rc, be, pe, False)(PC.stack(PC.init_params(arm, (0,), off)), ep, keys)
        out[name] = PC.cells(jax.tree_util.tree_map(lambda a: a[0], fh), np.asarray(pe.adv))["all"]
    assert abs(out["H"]["mkt"] - out["F"]["mkt"]) < 0.015 and abs(out["H"]["pas"] - out["F"]["pas"]) < 0.015, out
    assert out["F"]["mkt"] - out["H0"]["mkt"] > 0.20, out


# ------------------------------------------------------------------------------------------------
# A second upper level: what each level sees, decides and is paid
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("over", [THREE, REGIME], ids=["three_level", "regime"])
def test_f_sees_the_union_of_what_hs_levels_see_in_the_rollout(over):
    """Policies whose every share is about 0 trade only by the deadline override, so H and F pass
    through the same states. At every decision of every level of H, F's inputs then contain the
    level's inputs, H's own decisions (allotment, hour quantity and its remainder) left out."""
    rc, pe, be = cell()
    cfg = small(over)
    ep = first(episode_batch(rc, pe, cfg))
    h, f, _ = MA.make_arms(cfg, be.n)
    n, m, Hh, L = be.n, MA.mkt_dim(cfg), rc.horizon, be.L
    res = {}
    for a in (h, f):
        p = _floor_params(a)
        res[a.name] = jax.jit(lambda e, a=a, p=p: T.run_episode(
            a.policy(p, Hh, L, True), e, jax.random.PRNGKey(0), be, pe, MA.market_inputs(e, cfg)))(ep)
    (oh, up, lo), (of, fh, fs) = res["H"], res["F"]
    np.testing.assert_allclose(oh.steps.rem_frac, of.steps.rem_frac, atol=1e-5)
    near = dict(rtol=1e-4, atol=2e-4)
    fh = np.asarray(fh)
    for i, c in enumerate(cfg.h.cadences):
        x = np.asarray(up[i][0])
        want = fh.shape[1] + (n if i else 0)  # a level below another also sees its allotment
        assert x.shape == (Hh, want)
        np.testing.assert_allclose(x[::c, :fh.shape[1]], fh[::c], err_msg=f"up{i}", **near)
    x, y = np.asarray(lo[0]), np.asarray(fs[0])  # [H, L, N, d]: qty_h and rem_h lead H's
    assert x.shape[-1] - 2 == y.shape[-1] - n
    np.testing.assert_allclose(x[..., 2:], y[..., :-n], **near)
    # the market inputs are the episode's own, for every asset, at both cadences of F
    mk = np.asarray(MA.market_inputs(ep, cfg))
    np.testing.assert_array_equal(y[:, 0, :, -n - m:-n], mk)
    # and F's network uses both parts: its first action is that of the concatenated input
    pf = _floor_params(f)["f"]
    z = jnp.zeros(MA.hidden_of(pf))
    for a in range(n):
        mean = MA.net_step(cfg.shared.net, pf, z, jnp.concatenate([y[0, 0, a], fh[0]]))[1]
        np.testing.assert_allclose(np.asarray(fs[1])[0, 0, a], mean, rtol=1e-5)
    k = fh.shape[1] - 4 - n * m  # [per-asset parts ; mkt ; hours_left, is_dl, time, cash_w]
    np.testing.assert_array_equal(fh[:, k:-4], mk.reshape(Hh, -1))


@pytest.mark.parametrize("over", [THREE, REGIME], ids=["three_level", "regime"])
def test_ppo_re_evaluation_and_rewards_of_every_level(over):
    rc, pe, be = cell()
    cfg = small(over, discount="none")
    ep = first(episode_batch(rc, pe, cfg))
    for arm in MA.make_arms(cfg, be.n)[:2]:
        p = arm.init(jax.random.PRNGKey(1))
        out, ah, as_ = jax.jit(lambda e: T.run_episode(
            arm.policy(p, rc.horizon, be.L, False), e, jax.random.PRNGKey(2), be, pe,
            MA.market_inputs(e, cfg)))(ep)
        trs = MA.trajectories(arm, out.steps, ah, as_, cfg.shared)
        total = float(MA.slice_rewards(out.steps, cfg.shared).sum())
        for lv, tr in trs.items():
            obs = tr.obs
            if lv == "f":
                obs = MA.SplitObs(obs.step, jnp.broadcast_to(obs.hourly, (obs.step.shape[0],) + obs.hourly.shape))
            elif obs.ndim == 2:
                obs = obs[None]
            mean, log_std, v = MA.level_apply(arm, lv, be.L)(p[lv], obs)
            act = tr.act if tr.act.ndim == 3 else tr.act[None]
            np.testing.assert_allclose(np.asarray(MA.gaussian_logp(mean, log_std, act)).reshape(-1),
                                       np.asarray(tr.logp).reshape(-1), rtol=1e-4, atol=2e-3, err_msg=lv)
            np.testing.assert_allclose(np.asarray(v).reshape(-1), np.asarray(tr.value).reshape(-1),
                                       rtol=1e-4, atol=2e-4, err_msg=lv)
            # undiscounted, every level is paid the same episode: the executing level's rewards
            assert float(tr.reward.sum()) == pytest.approx(total, rel=1e-4), lv
            if lv.startswith("up"):
                # discounted: a period's reward is its slices' rewards at the executing level's rate
                g = cfg.shared.ppo.gamma
                sg = dataclasses.replace(cfg.shared, discount="gamma")
                ag = arm._replace(cfg=dataclasses.replace(cfg, shared=sg))
                rg = np.asarray(MA.trajectories(ag, out.steps, ah, as_, sg)[lv].reward)
                c = cfg.h.cadences[int(lv[2:])]
                per = np.asarray(MA.slice_rewards(out.steps, sg), np.float64).sum(2).reshape(-1, c * be.L)
                np.testing.assert_allclose(rg, per @ g ** (np.arange(c * be.L) / be.L), rtol=1e-4, atol=1e-3)
                assert MA.level_gamma(ag, lv, be.L) == pytest.approx(g ** c)
                c = cfg.h.cadences[int(lv[2:])]
                dl = np.asarray(out.steps.is_dl).reshape(-1, c).any(1)
                dl[-1] = True
                assert tr.reward.shape == (rc.horizon // c,)
                np.testing.assert_array_equal(np.asarray(tr.done) > 0, dl)


def test_the_four_hour_allotment_is_held_and_bounds_the_hourly_level():
    """The top level's allotment changes only at its decisions (hours 0, 4, 8, ...) and at a new
    directive; in between it falls by what was filled, and the hour's quantity never exceeds it."""
    rc, pe, be = cell()
    cfg = small(THREE)
    ep = first(episode_batch(rc, pe, cfg))
    h = MA.make_arms(cfg, be.n)[0]
    n = be.n
    p = h.init(jax.random.PRNGKey(5))
    out, up, lo = jax.jit(lambda e: T.run_episode(h.policy(p, rc.horizon, be.L, False), e,
                                                  jax.random.PRNGKey(6), be, pe, MA.market_inputs(e, cfg)))(ep)
    allot = np.asarray(up[1][0])[:, -n:]  # what the hourly level sees of it, as a share of |q|
    rem = np.asarray(up[0][0])[:, 2 * n:3 * n]  # rem_frac is the third per-asset part
    share = np.asarray(jax.nn.sigmoid(up[0][1]))
    hourly = np.asarray(jax.nn.sigmoid(up[1][1]))
    qty = np.asarray(lo[0])[:, 0, :, 0]  # the hour's quantity / |q| at its first slice
    is_dl, active = np.asarray(out.steps.is_dl), np.asarray(out.steps.active)[:, 0]
    checked = 0
    for t in range(rc.horizon):
        a = active[t]
        if t % 4 == 0:
            np.testing.assert_allclose(allot[t][a], (share[t] * rem[t])[a], atol=1e-5)
        elif a.any():
            filled = rem[t - 1] - rem[t]
            np.testing.assert_allclose(allot[t][a], np.maximum(allot[t - 1] - filled, 0)[a], atol=1e-5)
            checked += 1
        if not is_dl[t]:  # the hourly level's own action decides the hour's quantity
            np.testing.assert_allclose(qty[t][a], (hourly[t] * allot[t])[a], atol=1e-5)
        else:  # the deadline hour works the whole remainder, whatever was allotted
            np.testing.assert_allclose(qty[t][a], rem[t][a], atol=1e-5)
    assert checked >= 3


# ------------------------------------------------------------------------------------------------
# End to end at a tiny scale; the encoder as it arrives on a pod
# ------------------------------------------------------------------------------------------------
def _xl1(d: Path, seed=0) -> Path:
    """An XL-1 run directory with an untrained 64/24 encoder in the campaign's format."""
    st = eltra_ref(64, 24, seed).state
    C.save(dict(name="h64T24_s0_vol", h=64, T=24, seed=0, inputs="vol", state=tuple(st)),
           d / "raw" / "xl1_h64T24_s0_vol_shard2.pkl")
    return d


def _tiny(tmp, over) -> list[str]:
    R.SCALES["tiny"] = R.MScale("tiny", **TINY)
    f = tmp / "arms.json"
    f.write_text(json.dumps(dict(over, shared=dict(over.get("shared", {}), init_pace="default",
                                                   lambda_clock="decision"))))
    return ["--scale", "tiny", "--out", str(tmp / "run"), "--arms-config", str(f)]


def test_a_three_level_run_end_to_end_and_the_clock_is_no_departure(tmp_path, monkeypatch):
    argv = _tiny(tmp_path, THREE)
    assert R.main(argv) == 0
    s = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert s["complete"], s["invalid_reasons"]
    assert set(s["optimizer_steps_per_batch"]["H"]) == {"up0", "up1", "lo"}
    fr = s["flat_record"]
    assert fr["complete"] and fr["config"]["lambda_clock"] == "decision"
    assert not any("lambda_clock" in x for x in fr["departures"]) and not fr["eligible"]
    # the same evidence under eligible settings (matched pace, full scale) ranks (A6, item 2)
    real = R.a3_departures
    monkeypatch.setattr(R, "a3_departures", lambda c, p, n: real(
        dataclasses.replace(c, shared=dataclasses.replace(c.shared, init_pace="matched")),
        dict(p, scale="full"), n))
    assert R.main(argv + ["--stage", "merge"]) == 0
    fr = json.loads((tmp_path / "run" / "summary.json").read_text())["flat_record"]
    assert fr["eligible"] and fr["departures"] == []


def test_the_encoder_on_a_pod(tmp_path, monkeypatch):
    """A pod has no git, gets SOURCE_COMMIT, and receives the XL-1 directory by upload. The
    manifest binds the run to the encoder's bytes; another encoder at the same path, or a cached
    block, is refused."""
    monkeypatch.setenv("SOURCE_COMMIT", "f" * 40)
    monkeypatch.setattr(R.LG, "_git", lambda *a: pytest.fail("no git on a pod"))
    dep = tmp_path / "deps" / "xl1"
    shutil.copytree(_xl1(tmp_path / "local"), dep)
    argv = _tiny(tmp_path, REGIME) + ["--xl1", str(dep)]
    out = tmp_path / "run"
    assert R.main(argv) == 0
    man = json.loads((out / "manifest.json").read_text())
    f = dep / "raw" / "xl1_h64T24_s0_vol_shard2.pkl"
    assert man["xl1_sha"] == R.hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    assert man["source"] == dict(commit="f" * 40, tree="archive of the commit")
    assert json.loads((out / "summary.json").read_text())["complete"]
    assert not list((out / "cache").rglob("*.npy")) if (out / "cache").exists() else True
    monkeypatch.setenv("LAUNCH_ID", "second")
    assert R.main(argv) == 0  # a resume with the same encoder
    _xl1(dep, seed=1)
    with pytest.raises(SystemExit, match="xl1_sha"):
        R.main(argv)
    with pytest.raises(SystemExit, match="need --xl1"):
        R.main(argv[:-2])


def test_a_real_cache_block_is_refused(tmp_path):
    sc = R.MScale("tiny", **TINY)
    rc, pe, _ = R.setup(sc)
    ctx = C.Ctx(out=tmp_path, scale=sc)
    ds = C.DataSet("val", "validation", None, "base", 2, 2)
    e = eltra_ref(64, 24)
    ep = R.load_block(ctx, rc, pe, ds, 0, Need(skb=True), e, None)
    assert ep.skb.shape == (2, 48, 4, 8) and ep.skb.dtype == jnp.float32
    C.ensure_cache(ctx, rc, pe, ds, e)
    with pytest.raises(SystemExit, match="cache block exists"):
        R.load_block(ctx, rc, pe, ds, 0, Need(skb=True), e, None)


def test_matched_pace_is_bound_to_the_encoder(tmp_path):
    cfg = cfg_file("mandate-sim-09")
    enc = MA.pace_record(cfg, 20)["encoder"]
    MA.check_pace_encoder(cfg, 20, enc)
    for bad in (None, "0" * 16):
        with pytest.raises(ValueError, match="calibration was made with"):
            MA.check_pace_encoder(cfg, 20, bad)
    MA.check_pace_encoder(cfg_file("mandate-sim-08"), 20, None)  # no encoder in its inputs
    with pytest.raises(SystemExit, match="calibration was made with"):
        R.main(["--scale", "smoke", "--out", str(tmp_path / "o"), "--arms-config",
                str(CONFIGS / "mandate-sim-09.json"), "--xl1", str(_xl1(tmp_path / "x"))])
    d = _xl1(tmp_path / "meta")
    f = d / "raw" / "xl1_h64T24_s0_vol_shard2.pkl"
    C.save(dict(C.load(f), inputs="novol"), f)
    with pytest.raises(SystemExit, match="is not XL-1's encoder"):
        R.load_eltra_dep(d)
    d = _xl1(tmp_path / "two")
    shutil.copy(d / "raw" / "xl1_h64T24_s0_vol_shard2.pkl", d / "raw" / "xl1_h64T24_s0_vol_shard0.pkl")
    with pytest.raises(SystemExit, match="one expected"):
        R.load_eltra_dep(d)


# ------------------------------------------------------------------------------------------------
# Amendment A6, item 2
# ------------------------------------------------------------------------------------------------
def test_a6_the_clock_is_no_departure_and_every_other_default_stays():
    plan = dict(legacy_tuning=False, rate_check=True, scale="full")
    for name, want in (("mandate-sim-05", []), ("mandate-sim-07", []), ("mandate-sim-08", []),
                       ("mandate-sim-09", []), ("mandate-sim-06", ["shared.init_pace = 'default'"]),
                       ("mandate-sim-10", ["shared.passive = False"])):
        assert R.a3_departures(cfg_file(name), plan, 20) == want, name
    assert dict(R.CYCLE_DEFAULTS) == dict(init_pace="matched", validation_controls=True, fixed_pace=True,
                                          passive=True, queue_reset=False, discount="gamma")
    for clock in MA.LAMBDA_CLOCKS:
        for k, v in dict(init_pace="default", validation_controls=False, fixed_pace=False,
                         passive=False, queue_reset=True, discount="none").items():
            cfg = MA.cfg_from_dict(dict(shared={"lambda_clock": clock, k: v}))
            assert R.a3_departures(cfg, plan, 20) == [f"shared.{k} = {v!r}"]
        for k, v in dict(gae_lambda=1.0, gamma=1.0).items():  # the clock is free, lambda and gamma are not
            ppo = dataclasses.asdict(dataclasses.replace(PPOConfig(), **{k: v}))
            cfg = MA.cfg_from_dict(dict(shared=dict(lambda_clock=clock, ppo=ppo)))
            assert R.a3_departures(cfg, plan, 20) == [f"shared.ppo.{k} = 1.0"]
        cfg = MA.cfg_from_dict(dict(shared=dict(lambda_clock=clock)))
        for p in (dict(plan, legacy_tuning=True), dict(plan, rate_check=False), dict(plan, scale="smoke")):
            assert len(R.a3_departures(cfg, p, 20)) == 1
