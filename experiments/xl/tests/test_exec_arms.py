"""The execution study's arms (docs/exec-study-protocol.md, sections 3 and 4; plan, step 3). Keys come from the
test root. "Options off gives the search's numbers" is tests/test_exec_golden.py; "no input depends on the hidden
state" is in tests/test_exec_env.py."""
from __future__ import annotations

import dataclasses
import functools
import json
import math
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from m1 import ppo as P1
from m1.config import PPOConfig
from test_mandate import NORM, _random_hour_slice, first
from xl import exec_arms as EA
from xl import exec_env as X
from xl import exec_streams as ES
from xl import marms as MA
from xl import mtask as T
from xl.backend import SimBackend
from xl.market import Need, env_params, make_market

H48, L = 48, 12
T0 = 5.628
SMALL = dict(n_envs=2, ppo=PPOConfig(epochs=1, minibatches=2))
START = {"H": {"up0": [0.7], "lo": [-1.0, -0.4]}, "F": {"f": [-1.5, 0.3]}, "H-fixed": {"up0": [0.2]}}
PROTOCOL = (Path(__file__).resolve().parents[3] / "docs" / "exec-study-protocol.md").read_text()
A = np.asarray


@functools.lru_cache(maxsize=None)
def cell(n=2):
    rc = T.task_rc("s", n_envs=n, horizon=H48)
    pe = T.task_params(env_params(rc), X.MAX_GROSS)
    k = ES.stream_key("smoke", 2_900_003, "smoke", test=True)
    keys = jax.vmap(lambda e: jax.random.fold_in(k, e))(jnp.arange(n))
    ep = jax.jit(make_market, static_argnames=("rc", "need", "ecfg"))(
        keys, jnp.zeros((n, 4)), rc=rc, params=pe, need=Need(feats=True), norm=NORM)
    return pe, SimBackend(rc), ep


@functools.lru_cache(maxsize=None)
def _arm(name, n, T_h):  # building an arm searches F's width: once per arm
    return EA.make_arm(name, n, T_h, EA.NO_OFFSETS, **SMALL)


def arm_of(name, n=4, T_h=T0, start=EA.NO_OFFSETS):
    return _arm(name, n, T_h)._replace(offsets=EA.offsets(name, start))


def rollout(arm, params, env="positive", pe=None, det=False):
    """One episode through the study's runner: (EpOut, hour aux, slice aux)."""
    pe0, be, ep = cell()
    e, pe = first(ep), pe0 if pe is None else pe
    return jax.jit(lambda p: EA.runner(X.ENVS[env], arm)(arm.policy(p, H48, L, det), e, jax.random.PRNGKey(2), be, pe,
                                                         MA.market_inputs(e, arm.cfg)))(params)


# ------------------------------------------------------------------------------------------------
# Sizes, horizons, configuration
# ------------------------------------------------------------------------------------------------
def test_parameters_are_the_protocols_and_h_and_f_match_within_five_percent():
    table = {m[0]: int(m[1].replace(",", "")) for m in
             re.findall(r"^\| \**([HF][\w-]*)\** \|.*?\| ([\d,]{7}) ?(?:\([^|]*\))? \|", PROTOCOL.replace("*", ""), re.M)}
    assert set(table) == set(EA.KINDS)
    got = {}
    for name in EA.KINDS:
        p = jax.eval_shape(EA.make_arm(name, 20, T0, EA.NO_OFFSETS).init, jax.random.PRNGKey(0))
        got[name] = MA.n_params(p)
    assert got == table
    assert abs(got["F"] / got["H"] - 1) <= 0.05
    # F-belief is F with one more input: the same width, one more row of the embedding
    f, b = (EA.make_arm(a, 20, T0, EA.NO_OFFSETS) for a in ("F", "F-belief"))
    assert f.f_hidden == b.f_hidden == got["F-belief"] - got["F"]


def test_the_horizon_is_that_of_the_level_that_sends_orders():
    rows = re.findall(r"^\| [\d.]+ h \(([\d.]+)\) \| ([\d.]+) \| ([\d.]+) \|", PROTOCOL, re.M)
    assert tuple(float(r[0]) for r in rows) == EA.HORIZONS_H
    for t, per_slice, per_hour in rows:
        lam = {a: {lv: MA.level_ppo(arm, lv, L).gae_lambda for lv in arm.levels()}
               for a in EA.KINDS for arm in [arm_of(a, T_h=float(t))]}
        for a in ("H", "H-free"):
            assert lam[a]["lo"] == pytest.approx(float(per_slice), abs=6e-5)
            assert lam[a]["up0"] == pytest.approx(0.95, abs=1e-6)  # whatever the grid point
        for a in ("F", "F-belief"):
            assert lam[a] == {"f": lam["H"]["lo"]}
        assert list(lam["H-fixed"]) == ["up0"]
        assert lam["H-fixed"]["up0"] == pytest.approx(float(per_hour), abs=6e-4)
    with pytest.raises(ValueError):
        arm_of("H", T_h=2.0)  # not on the grid


def test_the_searchs_configurations_keep_their_dictionaries_and_the_studys_round_trip():
    old = MA.cfg_to_dict(MA.ArmsCfg())
    for part, names in MA.STUDY_FIELDS.items():
        assert not set(names) & set(old[part])
    for a in EA.KINDS:
        cfg = EA.study_cfg(a, T0)
        assert MA.cfg_from_dict(json.loads(json.dumps(MA.cfg_to_dict(cfg)))) == cfg
        rows = {r["field"] for r in MA.parity_list(cfg, 4)}
        assert {"shared.signal", "shared.horizon_h", "h.lower", "h.lower_full", "h.mask_done"} <= rows
    assert EA.study_cfg("H", T0) == EA.study_cfg("F", T0)  # one `Shared` for the primary comparison
    for bad in (dict(shared=dict(signal=2)), dict(shared=dict(horizon_h=-1.0)), dict(f=dict(belief=True)),
                dict(shared=dict(horizon_h=math.nan)), dict(h=dict(lower="twap")), dict(h=dict(mask_done=1)),
                dict(h=dict(lower="passive_first"), shared=dict(passive=False))):
        with pytest.raises(ValueError):
            MA.cfg_from_dict(bad)
    with pytest.raises(ValueError):
        EA.study_cfg("H", T0, signal=0)


# ------------------------------------------------------------------------------------------------
# Information
# ------------------------------------------------------------------------------------------------
def test_h_and_f_see_the_same_and_the_level_that_sends_orders_sees_the_asset_and_the_signal():
    """By name and value, in both directions; F-belief sees one number more."""
    n = 20
    mh, ms = _random_hour_slice(n, 50)
    mh = mh._replace(signal=jnp.asarray([1.7], jnp.float32))
    ms = ms._replace(hour=mh)
    lo, up = dict(MA.lower_parts(ms, L, True, 1)), dict(MA.upper_parts(mh, 168, None, 1))
    fs, fh = dict(MA.f_step_parts(ms, L)), dict(MA.f_hourly_parts(mh, 168, 1))
    own = set(MA.H_DECISIONS)
    assert set(up) == set(fh) and set(lo) - own - {"signal"} == set(fs) and not own & (set(fs) | set(fh))
    for a, b in ((up, fh), (fs, lo)):
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    assert float(up["signal"][0]) == pytest.approx(1.7) and (A(lo["signal"]) == A(up["signal"])).all()
    np.testing.assert_array_equal(lo["asset_id"], np.eye(n))
    mb = mh._replace(signal=jnp.asarray([1.7, 0.4], jnp.float32))
    fb = dict(MA.f_hourly_parts(mb, 168, 2))
    assert set(fb) - set(fh) == {"belief"} and fb["belief"].shape == (1,) and float(fb["belief"][0]) == pytest.approx(0.4)
    # the networks take exactly these
    for a, d_step, d_hour in (("F", fs, fh), ("F-belief", fs, fb)):
        p = arm_of(a, n).init(jax.random.PRNGKey(0))["f"]
        assert p["emb"]["w"].shape[0] == MA.per_asset(d_step.items()).shape[1] + MA.flat(d_hour.items()).shape[0]
    p = arm_of("H", n).init(jax.random.PRNGKey(0))
    assert p["lo"]["emb"]["w"].shape[0] == MA.per_asset(lo.items()).shape[1]
    assert p["up0"]["emb"]["w"].shape[0] == MA.flat(up.items()).shape[0]


def test_an_arm_is_shown_the_signal_and_only_f_belief_the_belief():
    o = X.observe(X.ENVS["positive"], jax.random.PRNGKey(3), H48)
    hidden = o._replace(z=o.z * jnp.nan, surcharge=o.surcharge * jnp.nan)  # would spread to whatever read it
    for a in EA.KINDS:
        s = A(EA.shown(arm_of(a), hidden))
        want = [o.y, o.b] if a == "F-belief" else [o.y]
        np.testing.assert_array_equal(s, np.stack(want, -1))
    mh, _ = _random_hour_slice(4, 1)
    for sig, d in ((None, 1), (jnp.zeros(2), 1), (jnp.zeros(1), 2)):  # more or less than the arm reads
        with pytest.raises(ValueError):
            MA.upper_parts(mh._replace(signal=sig), 168, None, d)
    search = MA.make_arms(MA.ArmsCfg(MA.Shared(init_pace="default")), 4)[0]
    with pytest.raises(ValueError):
        EA.runner(X.ENVS["positive"], search)


@pytest.mark.parametrize("name", ["H", "F", "H-fixed", "F-belief"])
def test_the_signal_reaches_the_actions_from_its_hour_on(name):
    arm = arm_of(name)
    pe, be, ep = cell()
    e, p, t0 = first(ep), arm.init(jax.random.PRNGKey(1)), 25
    o = X.observe(X.ENVS["positive"], e.key, H48)
    f = jax.jit(lambda s: T.run_episode(arm.policy(p, H48, L, True), e, jax.random.PRNGKey(2), be, pe,
                                        MA.market_inputs(e, arm.cfg), surcharge=o.surcharge, signal=s))
    s = EA.shown(arm, o)
    a, b = (A(f(x)[0].steps.rem_frac) for x in (s, s.at[t0:].add(3.0)))
    np.testing.assert_array_equal(a[:t0], b[:t0])
    assert not np.array_equal(a[t0], b[t0])


# ------------------------------------------------------------------------------------------------
# Reward
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["H", "F"])
def test_the_reward_is_the_shortfall_surcharge_included(name):
    arm = arm_of(name)
    p = arm.init(jax.random.PRNGKey(1))
    out = {env: rollout(arm, p, env)[0] for env in ("negative", "default")}
    for env, o in out.items():
        r = A(MA.slice_rewards(o.steps, arm.cfg.shared), np.float64) * A(o.steps.v_ref)[:, None, None]
        got = -r.sum((1, 2)).reshape(-1, 24).sum(1) / 1e4
        np.testing.assert_allclose(got, A(o.parents.S, np.float64).sum(1), rtol=1e-4)
    o = out["negative"]
    assert float(o.steps.state.sum()) > 0 and out["default"].steps.state is None
    without = MA.slice_rewards(o.steps._replace(state=None), arm.cfg.shared)
    d = A(without - MA.slice_rewards(o.steps, arm.cfg.shared), np.float64) * A(o.steps.v_ref)[:, None, None] / 1e4
    np.testing.assert_allclose(d.sum(), A(o.parents.state).sum(), rtol=1e-4)


# ------------------------------------------------------------------------------------------------
# H-fixed
# ------------------------------------------------------------------------------------------------
def test_untrained_h_fixed_is_passive_firsts_rule_fed_the_same_shares():
    arm = arm_of("H-fixed", start=START)
    p = arm.init(jax.random.PRNGKey(1))
    assert set(p) == {"up0"} == set(arm.levels())
    # a book so deep that both legs and the settlement are used (at the default one the passive orders do it all)
    pe = cell()[0]._replace(depth_ratio=jnp.float32(50.0))
    out, ah, as_ = rollout(arm, p, pe=pe)
    assert float(jnp.abs(out.parents.settled).sum()) > 0  # no deadline floor
    assert as_ is None and set(MA.trajectories(arm, out.steps, ah, as_, arm.cfg.shared)) == {"up0"}
    shares = jax.nn.sigmoid(ah[0][1])  # [H, N]
    assert float(shares.std()) > 0.05
    _, be, ep = cell()
    e = first(ep)
    low = T.control("passive_first")  # no override: the control's own deadline hour
    sur = X.observe(X.ENVS["positive"], e.key, H48).surcharge
    want = jax.jit(lambda s: T.run_episode(
        T.Policy(lambda n: (), lambda pc, mh, k: (s[mh.h], pc, None), low.slice), e, jax.random.PRNGKey(9), be, pe,
        surcharge=sur)[0])(shares)
    # two compiled programs: equal to rounding, in units of each parent
    q = np.maximum(np.abs(A(out.parents.q)), 1.0)
    for f in ("mkt", "pas"):
        a, b = (A(getattr(o.steps, f)).reshape(2, -1, 4) / q[:, None] for o in (out, want))
        assert np.abs(b).max() > 1e-3
        np.testing.assert_allclose(a, b, atol=2e-6, err_msg=f)
    for f in ("S", "state"):
        a, b = (A(getattr(o.parents, f)) / A(out.parents.notional).clip(1.0) for o in (out, want))
        np.testing.assert_allclose(1e4 * a, 1e4 * b, atol=1e-2, err_msg=f)  # bp
    # and not the learned arms' slices: no market order before the last three slices, deadline hour included
    assert not A(out.steps.mkt)[:, :L - 3].any()


# ------------------------------------------------------------------------------------------------
# Finished assets
# ------------------------------------------------------------------------------------------------
def _pushed(arm, up):
    """H whose upper level hands down (nearly) all or nothing per asset, and whose slices send all of it."""
    p = arm.init(jax.random.PRNGKey(1))
    big = lambda q, b: dict(q, a=dict(q["a"], b=jnp.asarray(b, jnp.float32)), log_std=q["log_std"] - 5.0)  # noqa: E731
    return dict(up0=big(p["up0"], up), lo=big(p["lo"], [40.0, -40.0]))


def test_an_asset_with_nothing_left_enters_no_update_of_the_upper_level():
    """Uncapped orders: with a share of 1 an asset is done after the directive's first hour."""
    arm = arm_of("H")
    pe = cell()[0]._replace(participation=jnp.float32(1e9))
    out, ah, as_ = rollout(arm, _pushed(arm, [40.0, -40.0, 40.0, -40.0]), pe=pe)
    st, D = out.steps, A(out.parents.deadline).astype(int)
    tr = MA.trajectories(arm, st, ah, as_, arm.cfg.shared)
    live, pm = A(tr["up0"].obs.live), A(tr["up0"].pmask)
    assert D.max() > 2
    q = A(out.parents.q) != 0
    for h in range(H48):
        k, j = divmod(h, 24)
        inside = j < D[k]
        slow, fast = q[k] & np.array([False, True] * 2), q[k] & np.array([True, False] * 2)
        np.testing.assert_array_equal(live[h], inside & (slow | (fast & (j == 0))), err_msg=str(h))
        assert pm[h] == (inside and j < D[k] - 1 and live[h].any())
    # an hour inside the window with nothing left on any asset leaves the policy mask, not the value's
    out, ah, as_ = rollout(arm, _pushed(arm, [40.0] * 4), pe=pe)
    tr = MA.trajectories(arm, out.steps, ah, as_, arm.cfg.shared)
    np.testing.assert_array_equal(np.nonzero(A(tr["up0"].pmask))[0], [0, 24])
    assert A(tr["up0"].vmask).sum() == A(out.parents.deadline).sum()
    np.testing.assert_array_equal(A(tr["lo"].pmask).sum(0) > 0, np.arange(H48 * L) % (24 * L) == 0)


@pytest.mark.parametrize("name", list(EA.KINDS))
def test_ppo_re_evaluation_matches_the_rollout(name):
    arm = arm_of(name)
    p = arm.init(jax.random.PRNGKey(1))
    out, ah, as_ = rollout(arm, p)
    for lv, tr in MA.trajectories(arm, out.steps, ah, as_, arm.cfg.shared).items():
        if lv == "f":
            o = tr.obs
            obs, act = MA.SplitObs(o.step, jnp.broadcast_to(o.hourly, o.step.shape[:1] + o.hourly.shape)), tr.act
        else:
            obs, act = (tr.obs, tr.act) if lv == "lo" else jax.tree_util.tree_map(lambda x: x[None], (tr.obs, tr.act))
        mean, log_std, v = MA.level_apply(arm, lv, L)(p[lv], obs)
        np.testing.assert_allclose(A(MA.gaussian_logp(mean, log_std, act)).reshape(tr.logp.shape), tr.logp, rtol=1e-4,
                                   atol=2e-3, err_msg=lv)
        np.testing.assert_allclose(A(v).reshape(tr.value.shape), tr.value, rtol=1e-4, atol=2e-4, err_msg=lv)


def _update(arm, live, which, seed=0):
    """One PPO update of the upper level on a constructed batch, by m1's update or by the masked one."""
    p = arm.init(jax.random.PRNGKey(1))["up0"]
    p = dict(p, log_std=p["log_std"] - 0.3)
    rng = np.random.default_rng(seed)
    E, H, a = 4, 24, 4
    x = jnp.asarray(rng.normal(size=(E, H, p["emb"]["w"].shape[0])), jnp.float32)
    obs = MA.MaskedObs(x, jnp.broadcast_to(jnp.asarray(live), (E, H, a)))
    apply = MA.level_apply(arm, "up0", L)
    mean, ls, v = apply(p, obs)
    act = MA.sample_action(jax.random.PRNGKey(5), mean, ls, False)
    tr = P1.Traj(obs, act, MA.gaussian_logp(mean, ls, act), v, jnp.asarray(rng.normal(size=(E, H)), jnp.float32),
                 jnp.zeros((E, H)).at[:, -1].set(1.0), obs.live.any(-1).astype(jnp.float32), jnp.ones((E, H)))
    cfg = PPOConfig(epochs=2, minibatches=2, ent_coef=0.01)
    opt = P1.make_optimizer(1e-3, cfg)
    args = (opt, cfg, 0.99, cfg.ent_coef)
    if which == "m1":
        return p, P1.update(p, opt.init(p), tr._replace(obs=x), jax.random.PRNGKey(6), MA.seq_apply("gru"), *args)
    return p, MA.update_masked(p, opt.init(p), tr, jax.random.PRNGKey(6), apply, *args)


def test_the_masked_update_is_m1s_when_every_coordinate_is_live():
    (_, a), (_, b) = (_update(arm_of("H"), [True] * 4, w) for w in ("m1", "masked"))
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-3, atol=2e-6)


def test_a_coordinate_without_decisions_gets_no_gradient():
    p, (q, _, stats) = _update(arm_of("H"), [True, False, True, True], "masked")
    np.testing.assert_array_equal(q["a"]["w"][:, 1], p["a"]["w"][:, 1])
    assert q["a"]["b"][1] == p["a"]["b"][1] and q["log_std"][1] == p["log_std"][1]
    for i in (0, 2, 3):
        assert q["a"]["b"][i] != p["a"]["b"][i] and q["log_std"][i] != p["log_std"][i]
    assert np.isfinite(A(stats)).all()
    p, (q, _, _) = _update(arm_of("H"), [False] * 4, "masked")  # no decision at all: the critic learns alone
    for x, y in zip(jax.tree_util.tree_leaves((p["a"], p["log_std"])), jax.tree_util.tree_leaves((q["a"], q["log_std"]))):
        np.testing.assert_array_equal(x, y)
    assert not np.array_equal(p["c2"]["w"], q["c2"]["w"])


# ------------------------------------------------------------------------------------------------
# Starting offsets
# ------------------------------------------------------------------------------------------------
def _diff(p, q):
    """{leaf: q - p} where they differ."""
    la, lb = (jax.tree_util.tree_flatten_with_path(t)[0] for t in (p, q))
    return {jax.tree_util.keystr(k): A(y - x) for (k, x), (_, y) in zip(la, lb, strict=True) if not np.array_equal(x, y)}


def test_both_arms_take_starting_offsets_and_h_free_differs_from_h_by_them_only():
    init = lambda a, start: arm_of(a, start=start).init(  # noqa: E731
        ES.stream_key("policy", (2_900_000, a), "smoke", test=True))
    d = _diff(init("H-free", START), init("H", START))
    assert set(d) == {"['up0']['a']['b']", "['lo']['a']['b']"}
    np.testing.assert_allclose(d["['up0']['a']['b']"], 0.7, rtol=1e-6)
    np.testing.assert_allclose(d["['lo']['a']['b']"], [-1.0, -0.4], rtol=1e-6)
    assert not _diff(init("H-free", START), init("H", EA.NO_OFFSETS))  # zero offsets are none, bit for bit
    for a in ("F", "F-belief"):
        d = _diff(init(a, EA.NO_OFFSETS), init(a, START))
        assert set(d) == {"['f']['a']['b']"}
        np.testing.assert_allclose(d["['f']['a']['b']"], [-1.5, 0.3], rtol=1e-6)
    d = _diff(init("H-fixed", EA.NO_OFFSETS), init("H-fixed", START))
    assert set(d) == {"['up0']['a']['b']"} and np.allclose(d["['up0']['a']['b']"], 0.2)  # its own, not H's
    # F's zero offsets are the search's F
    f = arm_of("F")
    raw = MA.init_f(jax.random.PRNGKey(3), f.cfg, 4, f.f_hidden)
    assert not _diff(raw, f.init(jax.random.PRNGKey(3)))


def test_a_calibration_can_search_over_both_arms_offsets():
    th = jnp.asarray([[0.0, 0.0], [-1.0, 0.5]])
    f, h = arm_of("F"), arm_of("H")
    k = jax.random.PRNGKey(3)
    pf = jax.jit(jax.vmap(lambda t: f._replace(offsets={"f": t}).init(k)))(th)
    np.testing.assert_allclose(pf["f"]["a"]["b"], th)
    ph = jax.jit(jax.vmap(lambda t: h._replace(offsets={"up0": t[:1], "lo": t}).init(k)))(th)
    np.testing.assert_allclose(ph["lo"]["a"]["b"], th)
    np.testing.assert_allclose(ph["up0"]["a"]["b"], np.repeat(A(th)[:, :1], 4, 1))


def test_offsets_are_refused_unless_they_are_the_arms():
    k = jax.random.PRNGKey(0)
    h, f, _ = MA.make_arms(EA.study_cfg("H", T0), 4)
    free = arm_of("H-free")
    for arm in (h, f, h._replace(offsets={"up0": [0.0]}), f._replace(offsets={"lo": [0.0, 0.0]}),
                free._replace(offsets=START["H"])):
        with pytest.raises(ValueError):
            arm.init(k)
    for bad in ({}, {"H": START["H"]}, dict(START, F={"f": [0.0]}), dict(START, F={"f": [math.nan, 0.0]}),
                dict(START, H={"up0": [9.0], "lo": [0.0, 0.0]}),
                {k: v for k, v in START.items() if k != "H-fixed"}, dict(START, **{"H-fixed": START["H"]})):
        for a in EA.KINDS:  # H-free takes none, but is not built on a wrong record either
            with pytest.raises(ValueError):
                EA.offsets(a, bad)


def test_the_searchs_calibrations_are_not_the_studys_and_h_fixed_takes_hs_upper_offset():
    base = MA.ArmsCfg()
    fixed = dataclasses.replace(base, h=MA.HCfg(lower="passive_first"))
    full = MA.pace_offsets(base, 20)
    assert set(full) == {"up0", "lo"}
    assert MA.init_offsets(fixed, 20, "H") == {"up0": full["up0"]}
    study = dataclasses.replace(EA.study_cfg("H", T0), shared=MA.Shared(signal=1))
    with pytest.raises(ValueError, match="no matched-pace calibration"):
        MA.make_arms(study, 20)
    # one calibration serves the grid and the attribution arms
    keys = [MA.pace_key(EA.study_cfg(a, t), 20) for a in EA.KINDS for t in EA.HORIZONS_H]
    assert all(k == keys[0] for k in keys) and keys[0]["signal"] == 1 and keys[0]["lower_full"] is True


# ------------------------------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("env", list(X.ENVS))
@pytest.mark.parametrize("name", list(EA.KINDS))
def test_one_ppo_update_and_one_evaluation_are_finite(name, env):
    pe, be, ep = cell()
    arm = arm_of(name, start=START)
    k = ES.stream_key("policy", (2_900_000, name), "smoke", test=True)
    p, o = MA.make_init(arm)(k, 3e-4)
    q, o2, log = jax.jit(EA.make_update(arm, X.ENVS[env], be, pe))(p, o, ep, k, jnp.int32(0), jnp.float32(3e-4))
    assert all(np.isfinite(A(x)).all() for x in jax.tree_util.tree_leaves((q, o2, log)))
    assert float(log["nonfinite_update"]) == 0 and float(log["bad"]) == 0
    assert set(q) == set(arm.levels()) and all(_diff(p[lv], q[lv]) for lv in q)
    out = jax.jit(EA.make_eval(arm, X.ENVS[env], be, pe))(q, ep, k)
    assert np.isfinite(A(out.parents.S)).all() and (out.parents.state is None) == (env == "default")


def test_the_studys_gross_cap_is_required():
    _, be, _ = cell()
    pe2 = T.task_params(env_params(be.rc))  # the search's cap of 2
    for f in (EA.make_update, EA.make_eval):
        with pytest.raises(ValueError):
            f(arm_of("F"), X.ENVS["default"], be, pe2)
