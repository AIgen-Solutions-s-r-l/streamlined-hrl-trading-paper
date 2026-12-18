"""Path sets, pairing across conditions, the ELTRA-output cache, sharding helpers."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from xl import campaign as C
from xl.config import CONDITIONS, SCALES, SWITCHES
from xl.market import Need

from helpers import cell, eltra_ref


def test_path_sets_are_deterministic_disjoint_and_paired_across_conditions():
    sc = SCALES["smoke"]
    ev = C.eval_sets(sc)
    k0, _ = ev[0].block(0)
    k0b, _ = ev[0].block(0)
    np.testing.assert_array_equal(np.asarray(k0), np.asarray(k0b))
    k1, _ = ev[1].block(0)
    assert not np.array_equal(np.asarray(k0), np.asarray(k1))
    tr = C.train_pool(sc, 3)
    kt, _ = tr.block(0)
    assert not np.array_equal(np.asarray(kt), np.asarray(k0))
    kc, swc = ev[0].with_cond("crash").block(0)
    np.testing.assert_array_equal(np.asarray(kc), np.asarray(k0))  # same paths, other switches
    assert (np.asarray(swc) == np.asarray(SWITCHES["crash"])).all()
    st = C.train_pool(sc, 50, stress=True)
    _, sw = st.block(3)
    rows = {tuple(r) for r in np.asarray(sw).astype(int).tolist()}
    assert rows <= {tuple(SWITCHES[c]) for c in CONDITIONS}


def test_cache_round_trip(tmp_path):
    rc, pe, _ = cell("s", False)
    sc = dataclasses.replace(SCALES["smoke"], n_envs=rc.n_envs)
    ctx = C.Ctx(out=tmp_path, scale=sc)
    e = eltra_ref(64, 24)
    ds = C.val_set(sc)
    C.ensure_cache(ctx, rc, pe, ds, e)
    f = C.cache_file(ctx, rc, pe, ds, e, 0)
    assert f.exists() and np.load(f).dtype == np.float16
    a = C.load_block(ctx, rc, pe, ds, 0, Need(skb=True), e, None)
    f.unlink()
    b = C.load_block(ctx, rc, pe, ds, 0, Need(skb=True), e, None)
    np.testing.assert_allclose(np.asarray(a.skb), np.asarray(b.skb), rtol=2e-3, atol=2e-3)
    np.testing.assert_array_equal(np.asarray(a.close), np.asarray(b.close))


def test_cache_namespace_depends_on_contents(tmp_path):
    """Review finding: a block's file name ignored the encoder's weights and the run's shape."""
    rc, pe, _ = cell("s", False)
    sc = dataclasses.replace(SCALES["smoke"], n_envs=rc.n_envs)
    ctx = C.Ctx(out=tmp_path, scale=sc)
    ds = C.val_set(sc)
    e1, e2 = eltra_ref(64, 24, seed=0), eltra_ref(64, 24, seed=1)
    e2 = e2._replace(name=e1.name)  # same name, other weights
    assert C.cache_dir(ctx, rc, pe, ds, e1) != C.cache_dir(ctx, rc, pe, ds, e2)
    rc2 = dataclasses.replace(rc, horizon=rc.horizon + 24)
    assert C.cache_dir(ctx, rc, pe, ds, e1) != C.cache_dir(ctx, rc2, pe, ds, e1)
    assert C.cache_dir(ctx, rc, pe, ds, e1) == C.cache_dir(ctx, rc, pe, ds, e1)
    C.ensure_cache(ctx, rc, pe, ds, e1)
    f = C.cache_file(ctx, rc, pe, ds, e1, 0)
    np.save(f, np.zeros((1, 2, 3, 8), np.float16))
    import pytest  # noqa: PLC0415
    with pytest.raises(ValueError):
        C.load_block(ctx, rc, pe, ds, 0, Need(skb=True), e1, None)


def test_diverged_episodes_count_as_failures():
    """Review finding: a NaN policy traded nothing and scored as cash."""
    from xl import analysis as AN  # noqa: PLC0415
    from xl.arms import HourRec  # noqa: PLC0415
    E, H, N = 3, 5, 2
    z = np.zeros((E, H))
    w = np.zeros((E, H, N))
    wt = w.copy()
    wt[1, 2, 0] = np.nan
    hi = HourRec(value=np.full((E, H), 1e7), ret=z, reward=z, notional=z, spread=z, impact=z, fee=z,
                 is_cost=z, w_actual=w, w_target=wt, new_order=z, order_active=z, decisions=z,
                 units=w, q_target=w, opp=z, gross=z, ruined=z, px=w + 1, bad=z)
    em = AN.episode_metrics(hi, 1e7)
    assert em["nonfinite"].tolist() == [0, 1, 0]
    u = AN.unit_summary(em)
    assert u["n_nonfinite"] == 1 and np.isclose(u["net_return"], -1 / 3)
    assert np.isclose(u["nonfinite"], 1 / 3)  # the failure fraction over all episodes
    # a non-finite policy output (e.g. the EOA's) flags the episode even if values stay finite
    bad = z.copy()
    bad[2, 4] = 1.0
    em = AN.episode_metrics(hi._replace(w_target=w, bad=bad), 1e7)
    assert em["nonfinite"].tolist() == [0, 0, 1]


def test_run_manifest_and_dependency_checks(tmp_path):
    import argparse  # noqa: PLC0415
    import json  # noqa: PLC0415
    import pytest  # noqa: PLC0415
    import run_xl as R  # noqa: PLC0415
    args = argparse.Namespace(cells=None, no_real=False)
    R.check_manifest(tmp_path, "xl2", SCALES["smoke"], 1, args, {})
    R.check_manifest(tmp_path, "xl2", SCALES["smoke"], 1, args, {})  # same: resumable
    with pytest.raises(SystemExit):
        R.check_manifest(tmp_path, "xl2", SCALES["full"], 1, args, {})
    with pytest.raises(SystemExit):
        R.check_manifest(tmp_path, "xl2", SCALES["smoke"], 5, args, {})
    dep = tmp_path / "xl1run"
    (dep / "raw").mkdir(parents=True)
    (dep / "manifest.json").write_text(json.dumps({"experiment": "xl1", "scale": "smoke"}))
    with pytest.raises(SystemExit):  # not merged yet
        R.check_deps("xl2", SCALES["smoke"], {"xl1": dep})
    (dep / "raw" / "merged").write_text("x")
    with pytest.raises(SystemExit):  # shard 0 never finished
        R.check_deps("xl2", SCALES["smoke"], {"xl1": dep})
    (dep / "raw" / "done_shard0").write_text("x")
    R.check_deps("xl2", SCALES["smoke"], {"xl1": dep})
    with pytest.raises(SystemExit):  # wrong scale
        R.check_deps("xl2", SCALES["full"], {"xl1": dep})


def test_budget_admission_and_resume(tmp_path):
    """Final adjudication finding: a decision taken without a budget (stop after XL-0) must not
    block the approved restart with --budget; a started experiment is admitted again on resume;
    the spend limit binds."""
    import argparse  # noqa: PLC0415
    import json  # noqa: PLC0415
    import run_xl as R  # noqa: PLC0415
    sub = tmp_path / "xl1"
    sub.mkdir()
    a = argparse.Namespace(scale="full", max_gpu_hours=40.0)
    f = R.admission(tmp_path, "xl1", 0, a, None, sub)
    assert json.loads(f.read_text())["admit"] is False  # no budget: stop after the pilot
    f = R.admission(tmp_path, "xl1", 0, a, {"xl1": 15.8}, sub)
    assert json.loads(f.read_text())["admit"] is True  # approved restart, same directory
    (tmp_path / "spend.json").write_text(json.dumps({"device_hours": 30.0}))
    sub2 = tmp_path / "xl2"
    sub2.mkdir()
    f = R.admission(tmp_path, "xl2", 0, a, {"xl1": 15.8, "xl2": 12.0}, sub2)
    assert json.loads(f.read_text())["admit"] is False  # 30 + 12 > 40
    (sub2 / "manifest.json").write_text("{}")
    a2 = argparse.Namespace(scale="full", max_gpu_hours=41.0)
    f = R.admission(tmp_path, "xl2", 0, a2, {"xl1": 15.8, "xl2": 12.0}, sub2)
    assert json.loads(f.read_text())["admit"] is True  # started: a resume is admitted


def test_sharding_and_checkpoints():
    sc = SCALES["full"]
    ctx = C.Ctx.__new__(C.Ctx)
    ctx.shard, ctx.nshards = 1, 5
    assert C.Ctx.my_seeds(ctx, range(5)) == [1]
    assert C.checkpoint_updates(sc, 54) == [11, 27, 54]
    rc = dataclasses.replace(cell('s', False)[0], n_envs=128, horizon=720)
    assert C.n_updates_for(1_000_000, rc) == 11 and C.n_updates_for(5_000_000, rc) == 54
    import run_xl as R  # noqa: PLC0415
    fits = R.xl1_fits(sc)
    assert len(fits) == 9 + 2 * 3 + 3  # grid, two extra seeds on the diagonal, no-volume diagonal
    owner = R.assign(fits, [R._cost(h, T) for h, T, _, _ in fits], 5)
    assert sorted(set(owner)) == list(range(5))
    _ = jnp, jax
