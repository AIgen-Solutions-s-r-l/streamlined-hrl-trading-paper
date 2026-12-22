"""Review 3 of the mandate implementation (docs/hrl-search-review-impl-3.md) and the attribution
controls of amendment A3 (docs/hrl-search.md). Each defect test fails on the code as reviewed
(`origin/v2` at 6f8cca0) and passes after; the end-to-end tests run the campaign script once at a
tiny scale (preset s, 48-hour episodes, one PPO iteration per fit) and tamper with its artifacts."""
from __future__ import annotations

import dataclasses
import functools
import json
import math
import pickle
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from m1.config import PPOConfig
from xl import campaign as C
from xl import ledger as LG
from xl import marms as MA
from xl import mtask as T

from test_mandate import _state_at_hour, cell, eps, first, run, small_cfg


# ------------------------------------------------------------------------------------------------
# Finding 4: the gross detector is envs_xl's own per-leg decision
# ------------------------------------------------------------------------------------------------
def _account(be, pe, pos, cash, R, flow=1e9):
    """A state at price 100 for every asset, with holdings, cash and the hour's quantity R; ample
    flow on both sides, zero depth, no prior displacement."""
    rc = be.rc
    ep = first(eps(rc, pe, 1))
    s = be.env._plan_hour(be.start(ep, pe), jax.random.PRNGKey(3), pe)
    n = be.n
    s = s._replace(x=jnp.log(100.0 / pe.p0), x_hour0=jnp.log(100.0 / pe.p0),
                   x_end=jnp.log(100.0 / pe.p0), path=jnp.zeros_like(s.path),
                   d=jnp.zeros(n), pos=jnp.asarray(pos, jnp.float32), pos_lo=jnp.zeros(n),
                   cash=jnp.float32(cash), cash_lo=jnp.float32(0.0),
                   parent=jnp.asarray(R, jnp.float32), remaining=jnp.asarray(R, jnp.float32),
                   resting=jnp.zeros(n), queue=jnp.zeros(n), depth=jnp.zeros(n),
                   vol=jnp.full_like(s.vol, flow), flow_bid=jnp.full_like(s.flow_bid, 0.5),
                   sub=jnp.int32(0))
    return s


def test_a_tiny_real_gross_reduction_is_flagged_and_proximity_alone_is_not():
    """Review 3, finding 4: 10M account at price 100, 190,000 units of asset 1 against -9M cash; a
    market buy of 10,000.05 units of asset 0 and a passive sale of 5,000 of asset 1. envs_xl cut the
    buy to 10,000 and the slice ends at gross 1.95: the reviewed detector (a reconstruction with a
    relative tolerance) said False."""
    rc, pe, be = cell()
    pe = pe._replace(participation=jnp.float32(1e9), v0=jnp.float32(1e7))
    s = _account(be, pe, [0, 190_000, 0, 0], -9e6, [10_000.05, -5_000, 0, 0])
    a, p_ = jnp.array([1.0, 0, 0, 0]), jnp.array([0, 1.0, 0, 0])
    _, _, info = be.env._slice(s, a, p_, pe)
    assert float(info.mkt_fill[0]) < 10_000.05 and float(info.gross) < 1.96
    assert bool(T.gross_scaled(s, a, p_, info, pe))
    # proximity without a reduction: gross 1.9998 reached by an unscaled buy is not a binding
    s = _account(be, pe, [0, 190_000, 0, 0], -9e6, [9_990.0, 0, 0, 0])
    _, _, info = be.env._slice(s, jnp.array([1.0, 0, 0, 0]), jnp.zeros(4), pe)
    assert float(info.mkt_fill[0]) == pytest.approx(9_990.0) and float(info.gross) > 2 * (1 - T.GROSS_TOL)
    assert not bool(T.gross_scaled(s, jnp.array([1.0, 0, 0, 0]), jnp.zeros(4), info, pe))


@functools.lru_cache(maxsize=None)
def _review_weeks(n=16):
    import run_mandate as R
    from xl.market import Need
    rc, p, b = R.setup(R.SCALES["full"])
    keys = jax.random.split(jax.random.PRNGKey(31003), n)
    return rc, p, b, C.market(rc, p, keys, jnp.zeros((n, 4)), Need())


@pytest.mark.parametrize("hour", [0.5, 1.0])
def test_no_false_gross_alarm_with_an_unreachable_cap_in_compiled_batches(hour):
    """The review's probe (16 weeks of preset m, constant shares, the batch closed over by the
    compiled function): with the cap at one million nothing can bind, yet the reviewed detector
    flagged weeks 4 (hour share 0.5) and 6, 8, 10 (hour share 1). The cap of 2 gives the same
    flags as the unreachable cap, both empty, since gross never exceeds 1.23 here."""
    rc, p, b, ep = _review_weeks()

    @jax.jit
    def probe(cap):
        pol = T.Policy(lambda n: (), lambda pc, m, k: (jnp.full_like(m.rem, hour), pc, None),
                       lambda pc, m, k: (jnp.full_like(m.rem, 0.5), jnp.full_like(m.rem, 0.5), pc, None),
                       override=True)
        out = jax.vmap(lambda e: T.run_episode(pol, e, jax.random.PRNGKey(5), b,
                                               p._replace(max_gross=cap))[0])(ep)
        return out.gross_bound, out.max_gross, out.px_bad
    for cap in (2.0, 1e6):
        flags, peak, px = probe(jnp.float32(cap))
        assert not np.asarray(flags).any(), (cap, np.flatnonzero(np.asarray(flags)))
        assert float(np.asarray(peak).max()) < 1.3 and not np.asarray(px).any()


# ------------------------------------------------------------------------------------------------
# Finding 9: positive prices, per-leg quantities, settlement parts
# ------------------------------------------------------------------------------------------------
def test_a_negative_settlement_price_is_detected():
    """Review 3, finding 9: on a low-liquidity asset at price 100, selling a residual of 40,000
    units with prior displacement 0.016 and expected slice volume 360 executes at about -11.2."""
    rc, pe, be = cell("m", horizon=48)
    s = _state_at_hour(rc, pe, be, jnp.zeros(be.n))
    s = s._replace(x=jnp.log(100.0 / pe.p0), d=jnp.zeros(be.n).at[9].set(0.016),
                   ev=jnp.full(be.n, 360.0), eta_eff=jnp.full(be.n, pe.eta))
    r = jnp.zeros(be.n).at[9].set(-40_000.0)
    B = jnp.full(be.n, 100.0)
    _, st = T.settle(be.env, s, r, B, jnp.sign(r), pe)
    assert float(st["px_exec"][9]) < 0
    assert not bool(T.positive_prices(r, st["px_exec"]))
    assert float(st["rv"][9]) == pytest.approx(40_000 / 360, rel=1e-5)


def test_a_non_positive_price_fails_the_episode_and_the_per_leg_record_adds_up():
    rc, pe, be = cell()
    ep = eps(rc, pe, 2)
    # nothing traded before settlement, with a temporary impact so large that the settlement's
    # sales execute below zero: the episode is failed (fail-closed)
    lazy = T.Policy(lambda n: (), lambda pc, mh, k: (jnp.zeros_like(mh.rem), pc, None),
                    lambda pc, ms, k: (jnp.zeros_like(ms.rem), jnp.zeros_like(ms.rem), pc, None))
    out, _, _ = run(lazy, ep, be, pe._replace(eta=pe.eta * 1e5))
    assert bool(out.px_bad.any()) and float(np.asarray(out.parents.min_px).min()) <= 0
    # and an ordinary fill: the deadline override's market sales below zero
    out, _, _ = run(lazy._replace(override=True), ep, be, pe._replace(eta=pe.eta * 1e5))
    assert bool(out.px_bad.any())
    assert not bool(T.positive_prices(jnp.ones(1), jnp.array([jnp.inf])))  # infinity is no price
    out, _, _ = run(T.control("passive_first"), ep, be, pe)
    p = out.parents
    assert not bool(out.px_bad.any())
    np.testing.assert_allclose(np.asarray(p.mkt_filled) + np.asarray(p.pas_filled),
                               np.asarray(p.filled), rtol=1e-5, atol=1e-2)
    # passive-first's targets never grow within an hour: no resting order is ever requeued
    assert float(np.abs(np.asarray(p.pas_filled)).sum()) > 0 and float(np.asarray(p.requeues).sum()) == 0
    np.testing.assert_allclose(np.asarray(out.steps.mkt).sum(), np.asarray(p.mkt_filled).sum(), rtol=1e-4)
    settled = np.asarray(p.settled) != 0
    assert (np.asarray(p.rv_settle)[settled] > 0).all() and (np.asarray(p.rv_settle)[~settled] == 0).all()


# ------------------------------------------------------------------------------------------------
# Finding 3: failure history
# ------------------------------------------------------------------------------------------------
def test_non_finite_raw_actions_fail_the_episode():
    """Review 3, finding 3: F with actor weights 1e38 and bias 3.2e38 gives infinite raw actions,
    which the sigmoid maps to valid endpoints; the reviewed flag stayed False."""
    rc, pe, be = cell()
    ep = eps(rc, pe, 1)
    cfg = small_cfg()
    for arm in MA.make_arms(cfg, be.n)[:2]:
        p = arm.init(jax.random.PRNGKey(0))
        lv = "f" if arm.name == "F" else "lo"
        p[lv] = dict(p[lv], a=dict(w=jnp.full_like(p[lv]["a"]["w"], 1e38),
                                   b=jnp.full_like(p[lv]["a"]["b"], 3.2e38)))
        out, _, _ = run(arm.policy(p, rc.horizon, be.L, True), ep, be, pe, lambda e: MA.market_inputs(e, cfg))
        assert bool(out.bad.all()), arm.name


def test_a_non_finite_update_is_counted():
    rc, pe, be = cell(n_envs=2)
    ep = eps(rc, pe, 2)
    cfg = small_cfg()
    for arm in MA.make_arms(cfg, be.n)[:2]:
        pk = jax.random.PRNGKey(0)[None]
        params, opt = jax.jit(jax.vmap(MA.make_init(arm)))(pk, jnp.full((1,), 3e-4))
        lv = arm.levels()[-1]
        params[lv]["c2"]["b"] = params[lv]["c2"]["b"].at[:].set(jnp.nan)  # a critic leaf only
        upd = jax.jit(jax.vmap(MA.make_update(arm, be, pe), in_axes=(0, 0, None, 0, None, 0)))
        _, _, log = upd(params, opt, ep, pk, jnp.int32(0), jnp.full((1,), 3e-4))
        assert float(log["nonfinite_update"][0]) >= 1 and float(log["bad"][0]) == 2, arm.name


def test_rate_selection_rejects_failed_fits_and_aborts_without_an_eligible_rate():
    import run_mandate as R

    def f(v, failed):
        return dict(best={0: dict(val_is=v)}, failed={0: failed},
                    failures={0: {"val_nonfinite_episode": 1} if failed else {}})
    # validation 1 then a failed checkpoint (the reviewed fit kept val 1 and no sticky flag)
    sel = R.select_rate([f(1.0, True), f(3.0, False), f(2.0, False)], 0, [1e-4, 3e-4, 1e-3])
    assert sel["index"] == 2 and sel["eligible"] == {"0.0001": False, "0.0003": True, "0.001": True}
    sel = R.select_rate([f(1.0, True), f(None, False)], 0, [1e-4, 3e-4])
    assert sel["index"] is None and not sel["any_eligible"]  # no fallback among failed rates


def test_val_check_counts_every_reason():
    import run_mandate as R
    rc, pe, be = cell()
    out, _, _ = run(T.control("twap"), eps(rc, pe, 2), be, pe)
    x = dict(parents=R._parents_np(out), bad=1, gross_bound=2, px_bad=0, episodes=1)
    v, why = R.val_check(x, 2)
    assert v is None and why == dict(val_nonfinite_episode=1, val_gross_scaled_episode=2,
                                     val_missing_episodes=1)
    v, why = R.val_check(dict(x, bad=0, gross_bound=0, episodes=2), 2)
    assert v is not None and math.isfinite(v) and why == {}


def test_a_checkpoint_of_another_fit_is_never_resumed(tmp_path):
    """Review 3, finding 1: a checkpoint at update 2 of 2 left in raw/ resumed with zero
    iterations and took the caller's label, rate and budget."""
    import run_mandate as R
    sc = R.SCALES["smoke"]
    ctx = C.Ctx(out=tmp_path, scale=sc)
    R.save(dict(ident=dict(arm="H", lr=1e-3), update=2), tmp_path / "raw" / "ckpt_H_r1_s0.pkl")
    pool = C.DataSet("p", "rl_train", 0, "base", 4, 4)
    with pytest.raises(SystemExit):
        R.fit(ctx, "H_r1_s0", None, None, None, None, pool, pool, [0], 3e-4, 2, [2], None, None,
              None, ident=dict(arm="H", lr=3e-4))


def test_the_manifest_covers_checkpoints(tmp_path):
    import run_mandate as R
    sc = R.SCALES["smoke"]
    cfg = R.arms_cfg(sc, None)

    class A:
        lr_check, xl1 = True, None
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "ckpt_H_r1_s0.pkl").write_bytes(b"x")
    with pytest.raises(SystemExit):
        R.claim_manifest(tmp_path, R.manifest_of(sc, cfg, [0, 1], A, 1), 0,
                         artifacts=lambda nm: nm.endswith(".pkl") and nm not in ("controls.pkl",))


# ------------------------------------------------------------------------------------------------
# Finding 10: identity of the source, the shards, the launch and the reservation
# ------------------------------------------------------------------------------------------------
def test_untracked_files_are_hashed_by_content(tmp_path, monkeypatch):
    import run_mandate as R
    (tmp_path / "experiments").mkdir()
    f = tmp_path / "experiments" / "x.py"
    monkeypatch.setattr(LG, "REPO", tmp_path)
    monkeypatch.delenv("SOURCE_COMMIT", raising=False)
    monkeypatch.setattr(LG, "git_commit", lambda require_clean=False: "c0")
    monkeypatch.setattr(LG, "_git", lambda *a: "experiments/x.py\n" if "ls-files" in a else "")
    f.write_text("a = 1\n")
    h1 = R.source_identity()["tree"]
    f.write_text("a = 2\n")
    assert R.source_identity()["tree"] != h1


def test_shard_leases_and_fresh_launch_ids(tmp_path):
    import run_mandate as R
    raw = tmp_path / "raw"
    R.acquire_lease(raw, 0, 2, "L1")
    with pytest.raises(SystemExit):  # a second writer of the same shard and launch
        R.acquire_lease(raw, 0, 2, "L1")
    with pytest.raises(SystemExit):  # another launch while L1's shard 0 has not finished
        R.acquire_lease(raw, 0, 2, "L2")
    with pytest.raises(SystemExit):
        R.acquire_lease(raw, 2, 2, "L1")
    (raw / "done_shard0_L1").write_text("x")
    with pytest.raises(SystemExit):  # shard 0 of launch L1 finished: its id cannot be reused
        R.acquire_lease(raw, 0, 2, "L1")
    R.acquire_lease(raw, 0, 2, "L2")  # L1's shard 0 finished: its lease is released
    assert (raw / "lease_shard0_L1.released.json").exists()


def test_the_plan_is_bound_to_the_reservation(tmp_path):
    import run_mandate as R
    p = tmp_path / "ledger.jsonl"
    r = LG.reserve("c1", "c", 0.0, path=p, config=dict(scale="full", tuning_seed=900),
                   seeds=[0, 1, 2, 3, 4], data={}, commit="abc")
    plan = dict(seeds=[0, 1, 2, 3], tuning_seed=900, scale="full")
    with pytest.raises(SystemExit):
        R.check_plan_against(r, plan)
    with pytest.raises(PermissionError):  # a shortened run cannot close as its reservation's
        LG.close(r["row_id"], "ok", gpu_hours=0.0, usd=0.0, outcome=dict(plan=plan), path=p)
    with pytest.raises(PermissionError):
        LG.close(r["row_id"], "ok", gpu_hours=0.0, usd=0.0, path=p,
                 outcome=dict(plan=dict(plan, seeds=[0, 1, 2, 3, 4], tuning_seed=0)))
    R.check_plan_against(r, dict(plan, seeds=[0, 1, 2, 3, 4]))
    LG.close(r["row_id"], "ok", gpu_hours=0.0, usd=0.0, path=p,
             outcome=dict(plan=dict(plan, seeds=[0, 1, 2, 3, 4])))


def test_an_eltra_cache_hit_is_refused(tmp_path, monkeypatch):
    import run_mandate as R
    from xl.market import Need
    f = tmp_path / "b.npy"
    f.write_bytes(b"x")
    monkeypatch.setattr(C, "cache_file", lambda *a: f)
    with pytest.raises(SystemExit):
        R.load_block(None, None, None, C.DataSet("x", "eval", 0, "base", 2, 2), 0, Need(skb=True),
                     None, None)


# ------------------------------------------------------------------------------------------------
# Finding 11: the parity check validates slice_assets
# ------------------------------------------------------------------------------------------------
def test_slice_assets_is_validated():
    with pytest.raises(ValueError):  # the reviewed check let -1 through: 19 assets for F
        MA.make_arms(MA.cfg_from_dict(dict(shared=dict(slice_assets=-1, init_pace="default"))), 20)
    with pytest.raises(ValueError):
        MA.make_arms(MA.cfg_from_dict(dict(shared=dict(slice_assets=21, init_pace="default"))), 20)
    for k, asym in ((0, False), (20, False), (19, True), (1, True)):
        assert MA.asymmetric(MA.cfg_from_dict(dict(shared=dict(slice_assets=k))), 20) == asym
    rc, pe, be = cell(n_envs=2)
    cfg = small_cfg(slice_assets=3, ppo=PPOConfig(epochs=1, minibatches=4))  # 2 x 3 sequences
    arm = MA.make_arms(cfg, be.n)[1]
    pk = jax.random.PRNGKey(0)[None]
    params, opt = jax.jit(jax.vmap(MA.make_init(arm)))(pk, jnp.full((1,), 3e-4))
    with pytest.raises(ValueError):
        jax.jit(jax.vmap(MA.make_update(arm, be, pe), in_axes=(0, 0, None, 0, None, 0)))(
            params, opt, eps(rc, pe, 2), pk, jnp.int32(0), jnp.full((1,), 3e-4))


# ------------------------------------------------------------------------------------------------
# Part 2: attribution controls
# ------------------------------------------------------------------------------------------------
def test_matched_pace_uses_the_committed_calibration_and_refuses_without_one():
    """A3's matched pace, a named sensitivity since A5 (the default is "common", test_a5.py)."""
    cfg = MA.cfg_from_dict(dict(shared=dict(init_pace="matched")))
    h, f, _ = MA.make_arms(cfg, 20)
    off = MA.pace_offsets(cfg, 20)
    base = MA.init_h(jax.random.PRNGKey(0), cfg, 20)
    got = h.init(jax.random.PRNGKey(0))
    np.testing.assert_allclose(np.asarray(got["up0"]["a"]["b"] - base["up0"]["a"]["b"]), off["up0"][0], atol=1e-6)
    np.testing.assert_allclose(np.asarray(got["lo"]["a"]["b"] - base["lo"]["a"]["b"]), off["lo"], atol=1e-6)
    pf = f.init(jax.random.PRNGKey(0))  # F is the reference: zero offsets
    np.testing.assert_array_equal(np.asarray(pf["f"]["a"]["b"]),
                                  np.asarray(MA.init_f(jax.random.PRNGKey(0), cfg, 20, f.f_hidden)["f"]["a"]["b"]))
    for over in (dict(h=dict(cadences=[6, 1], upper_hidden=[64, 64])), dict(shared=dict(net="mlp"))):
        with pytest.raises(ValueError):
            MA.make_arms(MA.cfg_from_dict(dict(over, shared=dict(over.get("shared", {}),
                                                                 init_pace="matched"))), 20)
    keys = {json.dumps(MA.pace_key(cfg, 20))}
    for over in (dict(shared=dict(passive=False)), dict(shared=dict(queue_reset=True)),
                 dict(f=dict(embedding="split"))):  # each calibrated and checked on its own
        c2 = MA.cfg_from_dict(dict(over, shared=dict(over.get("shared", {}), init_pace="matched")))
        k2 = json.dumps(MA.pace_key(c2, 20))
        assert k2 not in keys and MA.pace_offsets(c2, 20)
        keys.add(k2)


def test_matched_pace_closes_the_first_hour_gap_on_the_check_stream():
    """On 8 episodes of `pace_check` (not the calibration's stream) and seed 0's initialisation
    (not the calibration's), stochastic untrained policies: H's first-hour market and passive
    fills are each within 1.5 pp of F's with the matched offsets, and its market fills more than
    20 pp short of F's without (the gap of review 3, finding 5). The calibration's own check is
    stricter (128 episodes; 0.25 pp pooled, 1 pp per cell)."""
    import run_mandate as R
    from xl import pace as PC
    sc = R.SCALES["full"]
    rc, pe, be = R.setup(sc)
    norm = R.fit_normalizer(dataclasses.replace(sc, norm_episodes=4), rc, pe)
    ep = PC.episodes(rc, pe, "pace_check", 8, norm)
    keys = jax.random.split(jax.random.PRNGKey(11), 8)
    ep1 = jax.tree_util.tree_map(lambda a: a[None], ep)
    out = {}
    cfg = MA.cfg_from_dict(dict(shared=dict(init_pace="default")))
    h, f, _ = MA.make_arms(cfg, be.n)
    for name, arm, off in (("F", f, None), ("H0", h, None), ("H", h, MA.pace_offsets(MA.ArmsCfg(), be.n))):
        fh, _ = PC.rollout_fn(arm, rc, be, pe, False)(PC.stack(PC.init_params(arm, (0,), off)), ep1, keys[None])
        out[name] = PC.cells(jax.tree_util.tree_map(lambda a: a[0], fh), np.asarray(pe.adv))["all"]
    for leg, tol in (("mkt", 0.015), ("pas", 0.015)):  # per leg (8 episodes: sampling noise)
        assert abs(out["H"][leg] - out["F"][leg]) < tol, (leg, out)
    assert out["F"]["mkt"] - out["H0"]["mkt"] > 0.20, out


def test_the_advantage_clock_and_the_discount():
    h, f, _ = MA.make_arms(MA.ArmsCfg(), 20)
    assert MA.level_lambda(h, "up0", 12) == pytest.approx(0.95)
    assert MA.level_lambda(h, "lo", 12) == pytest.approx(0.95 ** (1 / 12))
    assert MA.level_lambda(f, "f", 12) == pytest.approx(0.95 ** (1 / 12))
    # six hours away: the same trace weight at every level (the review's 0.735 against 0.0249)
    assert MA.level_lambda(h, "up0", 12) ** 6 == pytest.approx(MA.level_lambda(f, "f", 12) ** 72)
    cfg = MA.cfg_from_dict(dict(shared=dict(lambda_clock="decision", discount="none")))
    h2, f2, _ = MA.make_arms(cfg, 20)
    assert MA.level_lambda(h2, "up0", 12) == MA.level_lambda(f2, "f", 12) == pytest.approx(0.95)
    assert MA.level_gamma(h2, "up0", 12) == MA.level_gamma(f2, "f", 12) == 1.0
    assert MA.level_ppo(h, "lo", 12).gae_lambda == pytest.approx(0.95 ** (1 / 12))
    with pytest.raises(ValueError):
        MA.cfg_from_dict(dict(shared=dict(lambda_clock="slice")))


def test_passive_off_and_queue_reset_are_shared_settings():
    rc, pe, be = cell()
    ep = eps(rc, pe, 1)
    for passive in (True, False):
        cfg = small_cfg(passive=passive)
        for arm in MA.make_arms(cfg, be.n)[:2]:
            pol = arm.policy(arm.init(jax.random.PRNGKey(0)), rc.horizon, be.L, False)
            assert pol.passive == passive
            out, _, _ = run(pol, ep, be, pe, lambda e: MA.market_inputs(e, cfg))
            pas = float(np.abs(np.asarray(out.parents.pas_filled)).sum())
            assert (pas > 0) == passive, (arm.name, passive)
    for arm in MA.make_arms(small_cfg(queue_reset=True), be.n)[:2]:
        assert arm.policy(arm.init(jax.random.PRNGKey(0)), rc.horizon, be.L, False).queue_reset
    # a resting order loses its place when its quote moves: more requeues, fewer passive fills
    mk = lambda q: T.Policy(lambda n: (), lambda pc, mh, k: (jnp.full_like(mh.rem, 0.5), pc, None),  # noqa: E731
                            lambda pc, ms, k: (jnp.full_like(ms.rem, 0.05), jnp.full_like(ms.rem, 0.4), pc, None),
                            override=True, queue_reset=q)
    a, b = run(mk(False), ep, be, pe)[0].parents, run(mk(True), ep, be, pe)[0].parents
    assert float(np.asarray(b.requeues).sum()) > float(np.asarray(a.requeues).sum())
    assert float(np.abs(np.asarray(b.pas_filled)).sum()) < float(np.abs(np.asarray(a.pas_filled)).sum())
    rows = {r["field"]: r for r in MA.parity_list(small_cfg(passive=False, queue_reset=True), be.n)}
    for k in ("passive", "queue_reset", "init_pace", "lambda_clock", "discount", "tuning_seed",
              "validation_controls", "fixed_pace"):
        assert rows[f"shared.{k}"]["F"].startswith("applied")
    assert rows["shared.passive"]["changed"] and rows["shared.queue_reset"]["changed"]


@pytest.mark.parametrize("n", [4, 20])
def test_stronger_flat_challengers(n):
    for f in (dict(embedding="split"), dict(compute_matched=True), dict(embedding="split", compute_matched=True)):
        cfg = MA.cfg_from_dict(dict(shared=dict(init_pace="default"), f=f))
        h, fa, info = MA.make_arms(cfg, n)
        assert abs(info["f_params"] / info["h_params"] - 1) <= 0.05
        p = fa.init(jax.random.PRNGKey(0))["f"]
        if f.get("embedding") == "split":
            assert "emb" not in p and p["emb_l"]["w"].shape[1] + p["emb_g"]["w"].shape[1] == MA.hidden_of(p)
        steps = MA.steps_per_batch(fa)
        hs = MA.steps_per_batch(h)
        assert steps["f"] == (sum(hs.values()) if f.get("compute_matched") else hs["lo"])
    rows = {r["field"]: r for r in MA.parity_list(cfg, n)}
    assert rows["f.embedding"]["changed"] and rows["f.compute_matched"]["changed"]


def test_split_embedding_f_re_evaluates_its_rollout():
    rc, pe, be = cell()
    ep = first(eps(rc, pe, 1))
    cfg = MA.cfg_from_dict(dict(shared=dict(n_envs=2, init_pace="default", ppo=dict(epochs=1, minibatches=2)),
                                f=dict(embedding="split")))
    arm = MA.make_arms(cfg, be.n)[1]
    p = arm.init(jax.random.PRNGKey(1))
    out, ah, as_ = jax.jit(lambda e: T.run_episode(arm.policy(p, rc.horizon, be.L, False), e,
                                                   jax.random.PRNGKey(2), be, pe, MA.market_inputs(e, cfg)))(ep)
    tr = MA.trajectories(arm, out.steps, ah, as_, cfg.shared)["f"]
    obs = MA.SplitObs(tr.obs.step, jnp.broadcast_to(tr.obs.hourly, (tr.obs.step.shape[0],) + tr.obs.hourly.shape))
    mean, log_std, v = MA.level_apply(arm, "f", be.L)(p["f"], obs)
    np.testing.assert_allclose(np.asarray(MA.gaussian_logp(mean, log_std, tr.act)).reshape(-1),
                               np.asarray(tr.logp).reshape(-1), rtol=1e-4, atol=2e-3)
    np.testing.assert_allclose(np.asarray(v).reshape(-1), np.asarray(tr.value).reshape(-1), rtol=1e-4, atol=2e-4)


def test_fixed_pace_family():
    assert any(m == pytest.approx(1 - 0.5 ** (1 / 24)) and p == pytest.approx(1 - 0.5 ** (1 / 24))
               for m, p in T.FIXED_PACE.values())
    rc, pe, be = cell()
    pe = pe._replace(participation=jnp.float32(1e9), depth_ratio=jnp.float32(1e9))
    ep = eps(rc, pe, 1)
    m, _ = T.FIXED_PACE["fixed_m1_p0"]
    out, _, _ = run(T.control("fixed_m1_p0"), ep, be, pe)
    rf = np.asarray(out.steps.rem_frac[0])
    # constant market share of the whole remainder before the deadline hour: geometric decay
    np.testing.assert_allclose(rf[0, 1] / rf[0, 0], 1 - m, rtol=1e-4)
    o2, _, _ = run(T.fixed_pace(jnp.float32(m), jnp.float32(0.0)), ep, be, pe)
    np.testing.assert_array_equal(np.asarray(o2.parents.S), np.asarray(out.parents.S))


def test_tuning_seed_is_never_an_assessment_seed():
    import run_mandate as R
    sc = R.SCALES["full"]
    cfg = R.arms_cfg(sc, None)
    plan = R.plan_of(sc, cfg, [0, 1, 2, 3, 4], True)
    assert plan["tuning_seed"] == 900 and not plan["legacy_tuning"]
    fits = R.planned_fits(plan, {"H": 1, "F": 2})
    assert {v[1] for v in fits.values() if v[3] == "tuning"} == {900}
    assert all(v[2] == {"H": 1, "F": 2}[v[0]] for v in fits.values() if v[3] == "assessment")
    with pytest.raises(SystemExit):
        R.plan_of(sc, dataclasses.replace(cfg, shared=dataclasses.replace(cfg.shared, tuning_seed=3)),
                  [0, 1, 2, 3, 4], True)
    legacy = R.plan_of(sc, dataclasses.replace(cfg, shared=dataclasses.replace(cfg.shared, tuning_seed=-1)),
                       [0, 1, 2, 3, 4], True)
    assert legacy["tuning_seed"] == 0 and legacy["legacy_tuning"]
    g = R.gpu_estimate(dict(arms={"H": dict(ticks_per_s_total=1e9), "F": dict(ticks_per_s_total=1e9)}))
    g0 = R.gpu_estimate(dict(arms={"H": dict(ticks_per_s_total=1e9), "F": dict(ticks_per_s_total=1e9)}),
                        separate_tuning=False)
    assert g["fits"]["H"] == 8 and g0["fits"]["H"] == 7  # one more fit per arm and cycle


# ------------------------------------------------------------------------------------------------
# Findings 1, 2, 8: the merge certifies only complete, consistent evidence (end to end)
# ------------------------------------------------------------------------------------------------
TINY = dict(preset="s", n_envs=2, horizon=48, fit_hours=2 * 48, checkpoints=(1.0,), val_episodes=2,
            eval_episodes=2, seeds=(0, 1), lrs=(3e-4, 1e-3), epochs=1, minibatches=2, norm_episodes=2)


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    import run_mandate as R
    R.SCALES["tiny"] = R.MScale("tiny", **TINY)
    d = tmp_path_factory.mktemp("tiny")
    cfgf = d / "arms.json"
    cfgf.write_text(json.dumps({"shared": {"init_pace": "default"}}))
    out = d / "run"
    assert R.main(["--scale", "tiny", "--out", str(out), "--arms-config", str(cfgf)]) == 0
    return R, out, cfgf


def _merge(R, out, cfgf):
    assert R.main(["--scale", "tiny", "--out", str(out), "--arms-config", str(cfgf), "--stage", "merge"]) == 0
    txt = (out / "summary.json").read_text()
    return json.loads(txt, parse_constant=lambda c: pytest.fail(f"non-standard JSON {c}"))


def _copy(src, tmp_path):
    dst = tmp_path / "run"
    shutil.copytree(src, dst)
    return dst


def _edit(path, fn):
    x = C.load(path)
    fn(x)
    with open(path, "wb") as f:
        pickle.dump(x, f)


def test_the_tiny_run_is_complete_and_reports_every_control(tiny_run):
    R, out, cfgf = tiny_run
    s = _merge(R, out, cfgf)
    assert s["complete"], s["invalid_reasons"]
    assert s["aggregate"]["mean_d"] is not None and s["aggregate_final_checkpoint"]["mean_d"] is not None
    assert set(s["controls"]) == set(T.CONTROLS) | set(T.FIXED_PACE)
    assert all(v["val_is_bp"] is not None for v in s["controls"].values())
    b = s["fixed_pace"]["best"]
    assert b["name"] == min(T.FIXED_PACE, key=lambda c: s["controls"][c]["val_is_bp"])
    assert "beats_fixed_pace" in s["conditions"] and s["survivor_diagnostics"] is None
    fr = s["flat_record"]
    assert fr["complete"] and len(fr["is_by_seed"]) == 2 and fr["checkpoint"] == "final"
    assert fr["mean_is"] == pytest.approx(s["aggregate_final_checkpoint"]["mean_is_f"])
    # this tiny run departs from A3 (no matched pace on preset s): never champion-eligible
    assert not fr["eligible"] and "shared.init_pace = 'default'" in fr["departures"]
    assert any(x.startswith("scale tiny") for x in fr["departures"])
    assert s["conditions_final_checkpoint"] is not None
    roles = {v["role"] for v in s["fits"].values()}
    assert roles == {"tuning", "assessment"} and {v["seed"] for v in s["fits"].values()} == {0, 1, 900}
    assert s["disclosures"]["mean_d_by_group"]["all"] == pytest.approx(s["aggregate"]["mean_d"])


@pytest.mark.parametrize("tamper", ["ident", "failed_fit", "no_selection", "nan_shortfall", "denominator",
                                    "duplicate_block", "extra_artifact", "fit_manifest", "missing_eval",
                                    "no_checkpoint", "checkpoint_update", "contradictory_history",
                                    "swapped_condition", "selected_as_final", "control_condition",
                                    "controls_manifest", "nan_v0", "float64", "none_ext", "gross_legs",
                                    "missing_condition", "leg_signs"])
def test_inconsistent_evidence_is_never_certified(tiny_run, tmp_path, tamper):
    """Review 3, findings 1, 2 and 8: each of these returned `complete=true` (or would have) in
    the reviewed merge; here each withholds the aggregates and gates, with a reason."""
    R, src, cfgf = tiny_run
    out = _copy(src, tmp_path)
    raw = out / "raw"
    sel = json.loads((out / "lr_selection.json").read_text())["arms"]
    fit_h1 = raw / f"fit_H_r{sel['H']['index']}_s1.pkl"
    if tamper == "ident":
        _edit(raw / "eval_H_s0.pkl", lambda x: x["ident"].update(fit="wrong"))
    elif tamper == "failed_fit":  # a later failure of the fit, its evaluation cached
        _edit(fit_h1, lambda x: (x["failed"].update({1: True}), x["failures"].update({1: {"val_nonfinite_episode": 1}})))
    elif tamper == "no_selection":
        (out / "lr_selection.json").unlink()
    elif tamper == "nan_shortfall":  # H seed 1's S set to NaN with its stored flags clean
        _edit(raw / "eval_H_s1.pkl", lambda x: x["results"]["selected"][(1, "base")]["parents"]["S"].fill(np.nan))
    elif tamper == "denominator":  # only H's denominator changed: positive IS lowered
        _edit(raw / "eval_H_s1.pkl", lambda x: x["results"]["selected"][(1, "base")]["parents"]["notional"].__imul__(2.0))
    elif tamper == "duplicate_block":
        def dup(x):
            r = x["results"]["selected"][(0, "base")]
            for v in r["parents"].values():
                v[1] = v[0]
            r["keys"][1] = r["keys"][0]
        _edit(raw / "eval_F_s0.pkl", dup)
    elif tamper == "extra_artifact":
        shutil.copy(raw / "eval_H_s0.pkl", raw / "eval_H_s7.pkl")
    elif tamper == "fit_manifest":
        _edit(fit_h1, lambda x: x["ident"].update(manifest="0" * 16))
    elif tamper == "missing_eval":
        (raw / "eval_F_s1.pkl").unlink()
    elif tamper == "no_checkpoint":
        (raw / f"ckpt_H_r{sel['H']['index']}_s1.pkl").unlink()
    elif tamper == "checkpoint_update":
        _edit(raw / f"ckpt_H_r{sel['H']['index']}_s1.pkl", lambda x: x.update(update=x["update"] + 1))
    elif tamper == "contradictory_history":  # a recorded failure, the flag left clean
        _edit(fit_h1, lambda x: x["failures"].update({1: {"val_nonfinite_episode": 1}}))
    elif tamper == "swapped_condition":  # H's base result in its doubled-cost slot
        def sw(x):
            r = x["results"]["selected"]
            r[(0, "cost2x")] = r[(0, "base")]
        _edit(raw / "eval_H_s0.pkl", sw)
    elif tamper == "selected_as_final":
        _edit(raw / "eval_F_s1.pkl", lambda x: x["results"].update(final=x["results"]["selected"]))
    elif tamper == "control_condition":  # passive-first's equal-weight result as its base one
        def cc(x):
            r = x["results"]["passive_first"]
            r[(0, "base")] = r[(0, "ew")]
        _edit(raw / "controls.pkl", cc)
    elif tamper == "controls_manifest":
        m = json.loads((out / "manifest_controls.json").read_text())
        m["horizon"] = 24
        (out / "manifest_controls.json").write_text(json.dumps(m, indent=1, sort_keys=True))
    elif tamper == "nan_v0":  # v0 NaN, cost moved out of S: cash no longer reconciles
        def nv(x):
            r = x["results"]["selected"][(1, "base")]
            r["v0"] = float("nan")
            d = 0.001 * np.abs(r["parents"]["q"]) * r["parents"]["B"]
            r["parents"]["S"] -= d
            r["parents"]["cost"] -= d
        _edit(raw / "eval_H_s1.pkl", nv)
    elif tamper == "float64":
        def f64(x):
            r = x["results"]["selected"][(0, "base")]["parents"]
            r["S"] = r["S"].astype(np.float64)
        _edit(raw / "eval_F_s0.pkl", f64)
    elif tamper == "none_ext":
        with open(raw / "controls_ext.pkl", "wb") as f:
            pickle.dump(None, f)
    elif tamper == "gross_legs":
        _edit(raw / "eval_H_s0.pkl", lambda x: x["results"]["selected"][(0, "base")]["episode"]["gross_legs"].__setitem__(0, 1.0))
    elif tamper == "missing_condition":
        _edit(raw / "eval_H_s1.pkl", lambda x: x["results"]["selected"].pop((1, "cost2x")))
    elif tamper == "leg_signs":  # market 2q and passive -q still add up to q
        def ls(x):
            r = x["results"]["selected"][(0, "base")]["parents"]
            r["mkt_filled"] = 2 * r["filled"]
            r["pas_filled"] = -r["filled"]
        _edit(raw / "eval_H_s0.pkl", ls)
    s = _merge(R, out, cfgf)
    assert not s["complete"] and s["invalid_reasons"], tamper
    assert s["aggregate"] is None and s["conditions"] is None and s["withheld"], tamper
    if s["survivor_diagnostics"] is not None:
        assert s["survivor_diagnostics"]["label"].startswith("SURVIVOR DIAGNOSTICS")


def test_queue_reset_follows_the_quote_and_a_first_placement_is_no_requeue():
    """Review of A3, B19 and B21: at constant prices only the current market leg's displacement
    moves the quote, and the reset still fires; an order placed once and left alone is never
    counted as a requeue."""
    from test_mandate import constant_prices
    rc, pe, be = cell()
    pe = constant_prices(pe)
    ep = eps(rc, pe, 1)
    mk = lambda q: T.Policy(lambda n: (), lambda pc, mh, k: (jnp.full_like(mh.rem, 0.5), pc, None),  # noqa: E731
                            lambda pc, ms, k: (jnp.full_like(ms.rem, 0.05), jnp.full_like(ms.rem, 0.4), pc, None),
                            override=True, queue_reset=q)
    a, b = run(mk(False), ep, be, pe)[0].parents, run(mk(True), ep, be, pe)[0].parents
    assert float(np.asarray(b.requeues).sum()) > float(np.asarray(a.requeues).sum())
    once = T.Policy(lambda n: (), lambda pc, mh, k: (jnp.full_like(mh.rem, 0.5), pc, None),
                    lambda pc, ms, k: (jnp.zeros_like(ms.rem), jnp.where(ms.j == 0, 0.5, 0.0) + 0 * ms.rem,
                                       pc, None))
    assert float(np.asarray(run(once, ep, be, pe)[0].parents.requeues).sum()) == 0


def test_a_settlement_at_the_cap_fails_the_episode():
    """Review of A3, B22: the settlement has no gross check; ending it at the cap is still a
    failure (as in the reviewed code), counted apart from the scaled legs."""
    rc, pe, be = cell()
    ep = eps(rc, pe, 1)
    lazy = T.Policy(lambda n: (), lambda pc, mh, k: (jnp.zeros_like(mh.rem), pc, None),
                    lambda pc, ms, k: (jnp.zeros_like(ms.rem), jnp.zeros_like(ms.rem), pc, None))
    out, _, _ = run(lazy, ep, be, pe._replace(max_gross=jnp.float32(0.3)))
    assert bool(out.settle_cap.all()) and bool(out.gross_bound.all()) and float(out.gross_legs.sum()) == 0


def test_passive_off_marginalises_the_unused_head():
    """Review of A3, B17: with passive orders off the passive coordinate is a fixed N(0, 1) draw in
    the rollout and in PPO's re-evaluation, so changing the passive head changes nothing."""
    rc, pe, be = cell()
    ep = first(eps(rc, pe, 1))
    cfg = small_cfg(passive=False)
    for arm in MA.make_arms(cfg, be.n)[:2]:
        lv = arm.levels()[-1]
        p = arm.init(jax.random.PRNGKey(1))
        out, ah, as_ = jax.jit(lambda e: T.run_episode(arm.policy(p, rc.horizon, be.L, False), e,
                                                       jax.random.PRNGKey(2), be, pe, MA.market_inputs(e, cfg)))(ep)
        tr = MA.trajectories(arm, out.steps, ah, as_, cfg.shared)[lv]
        obs = tr.obs if lv == "lo" else MA.SplitObs(
            tr.obs.step, jnp.broadcast_to(tr.obs.hourly, (tr.obs.step.shape[0],) + tr.obs.hourly.shape))
        p2 = dict(p)
        p2[lv] = dict(p[lv], a=dict(p[lv]["a"], b=p[lv]["a"]["b"].at[1].add(1.0)),
                      log_std=p[lv]["log_std"].at[1].add(0.5))
        for q in (p, p2):
            mean, log_std, _ = MA.level_apply(arm, lv, be.L)(q[lv], obs)
            np.testing.assert_allclose(np.asarray(MA.gaussian_logp(mean, log_std, tr.act)).reshape(-1),
                                       np.asarray(tr.logp).reshape(-1), rtol=1e-4, atol=2e-3, err_msg=arm.name)


def test_optimizer_steps_per_batch_are_the_reported_ones():
    rc, pe, be = cell(n_envs=2)
    ep = eps(rc, pe, 2)
    for f in (dict(), dict(compute_matched=True)):
        cfg = dataclasses.replace(small_cfg(), f=MA.FCfg(**f))
        for arm in MA.make_arms(cfg, be.n)[:2]:
            pk = jax.random.PRNGKey(0)[None]
            params, opt = jax.jit(jax.vmap(MA.make_init(arm)))(pk, jnp.full((1,), 3e-4))
            upd = jax.jit(jax.vmap(MA.make_update(arm, be, pe), in_axes=(0, 0, None, 0, None, 0)))
            _, o2, _ = upd(params, opt, ep, pk, jnp.int32(0), jnp.full((1,), 3e-4))
            for lv, n in MA.steps_per_batch(arm, be.L).items():
                counts = [int(np.asarray(x).reshape(-1)[0]) for x in jax.tree_util.tree_leaves(o2[lv])
                          if np.asarray(x).dtype == np.int32]
                assert counts and set(counts) == {n}, (arm.name, lv, counts, n)


def test_barriers_and_late_shards(tmp_path):
    import run_mandate as R
    raw = tmp_path / "raw"
    R.acquire_lease(raw, 0, 2, "L1")
    (raw / "done_shard0_L1").write_text(json.dumps(R.barrier_record("m", "L1", 0, 2)))
    R.acquire_lease(raw, 1, 2, "L1")  # a late shard of a live launch joins it
    assert R.barrier_ok(raw / "done_shard0_L1", "m", "L1", 2)
    (raw / "done_shard1_L1").write_text("x")
    assert not R.barrier_ok(raw / "done_shard1_L1", "m", "L1", 2)  # a bare marker releases nothing
    assert not R.barrier_ok(raw / "done_shard0_L1", "other", "L1", 2)


def test_code_digest_changes_with_the_code(tmp_path, monkeypatch):
    import run_mandate as R
    for d in R.CODE_DIRS:
        (tmp_path / d).mkdir(parents=True)
    f = tmp_path / R.CODE_DIRS[0] / "a.py"
    f.write_text("x = 1\n")
    monkeypatch.setattr(LG, "REPO", tmp_path)
    monkeypatch.setattr(R, "HERE", tmp_path / R.CODE_DIRS[0])
    (tmp_path / R.CODE_DIRS[0] / "run_mandate.py").write_text("")
    h1 = R.code_digest()
    f.write_text("x = 2\n")
    assert R.code_digest() != h1


def test_mandate_reservations_name_their_plan(tmp_path):
    p = tmp_path / "ledger.jsonl"
    cfg = dict(script=LG.MANDATE_SCRIPT, scale="full")
    with pytest.raises(ValueError):  # a mandate cycle without its plan
        LG.reserve("c0", "c", 0.0, path=p, config=cfg, seeds=[0, 1], data={}, commit="abc")
    LG.reserve("b0", "c", 0.0, path=p, config=dict(cfg, stage="bench"), seeds=[], data={}, commit="abc")
    plan = dict(scale="full", tuning_seed=900, lrs=[1e-4], arms_config_sha="s", rate_check=True)
    r = LG.reserve("c1", "c", 0.0, path=p, config=dict(cfg, **plan), seeds=[0, 1], data={}, commit="abc")
    with pytest.raises(PermissionError):  # an outcome without its plan
        LG.close(r["row_id"], "ok", gpu_hours=0.0, usd=0.0, path=p, outcome=dict(complete=True, units=[0]))
    with pytest.raises(PermissionError):  # complete, but with a unit missing
        LG.close(r["row_id"], "ok", gpu_hours=0.0, usd=0.0, path=p,
                 outcome=dict(plan=dict(plan, seeds=[0, 1]), complete=True, units=[0]))
    LG.close(r["row_id"], "ok", gpu_hours=0.0, usd=0.0, path=p,
             outcome=dict(plan=dict(plan, seeds=[0, 1]), complete=True, units=[0, 1]))


def test_the_learn_scale_runs_without_a_calibration():
    import run_mandate as R
    cfg = R.arms_cfg(R.SCALES["learn"], None)
    assert cfg.shared.init_pace == "default"
    MA.make_arms(cfg, 4)


def test_a_local_ledger_run_records_its_plan(tiny_run, tmp_path):
    """Review of A3, B24: the local ledger path raised before reserving; here a merge is reserved,
    run and closed, with its plan in the reservation and in the outcome."""
    R, src, cfgf = tiny_run
    out = _copy(src, tmp_path)
    lg = tmp_path / "ledger.jsonl"
    assert R.main(["--scale", "tiny", "--out", str(out), "--arms-config", str(cfgf), "--stage", "merge",
                   "--ledger", str(lg), "--run-id", "t1", "--cycle", "test"]) == 0
    rows = LG.read(lg)
    assert len(rows) == 2 and rows[1]["status"] == "ok" and rows[1]["closes"] == rows[0]["row_id"]
    assert rows[0]["config"]["tuning_seed"] == 900 and rows[1]["outcome"]["plan"]["seeds"] == [0, 1]
    assert rows[1]["outcome"]["complete"] and rows[1]["outcome"]["mean_d_final_checkpoint"] is not None


def test_no_eligible_rate_stops_the_run(tmp_path):
    """Review 3, finding 3: with every rate failing (rates so large that the first update makes
    the parameters non-finite) the run stops at selection; no fallback rate is assessed."""
    import run_mandate as R
    R.SCALES["tiny"] = R.MScale("tiny", **TINY)
    cfgf = tmp_path / "arms.json"
    cfgf.write_text(json.dumps({"shared": {"init_pace": "default", "lrs": [1e30, 3e30]}}))
    out = tmp_path / "run"
    with pytest.raises(SystemExit):
        R.main(["--scale", "tiny", "--out", str(out), "--arms-config", str(cfgf)])
    sel = json.loads((out / "lr_selection.json").read_text())["arms"]
    assert not any(v["any_eligible"] for v in sel.values())
    assert not list((out / "raw").glob("eval_*.pkl")) and not (out / "summary.json").exists()
