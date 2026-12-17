"""The real-data replay in the slot view (skipped without the panel)."""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs_real import data as D
from xl import arms as A
from xl import baselines as BL
from xl.config import SCALES, WARMUP, run_cfg
from xl.market import Need

PANEL = D.data_dir() / "panel" / "dense" / "meta.json"
pytestmark = pytest.mark.skipif(not PANEL.exists(), reason="real panel not built")


@pytest.fixture(scope="module")
def src():
    from xl import real as R  # noqa: PLC0415
    return R.build_source(log=lambda *_: None)


def test_eval_starts_only_in_fold_test_blocks():
    from xl import real as R  # noqa: PLC0415
    H = 720
    st = R.eval_starts(H)
    splits = json.loads(D.SPLITS.read_text())
    final = D._ms(splits["segments"]["final_test"][0])
    unused = D._ms(splits["segments"]["unused"][0])
    assert len(st) >= 9 * 5
    for f, h0 in st:
        a, b = D.segment_bounds("test", f)
        first = D.T0_MS + (h0 + 1) * D.HOUR_MS
        last = D.T0_MS + (h0 + H + 1) * D.HOUR_MS
        assert a <= first and last <= b and last <= min(final, unused)
    hs = [h for _, h in st]
    assert all(b - a >= H for a, b in zip(hs, hs[1:]))  # non-overlapping
    with pytest.raises(PermissionError):
        D.episode_starts(78144, H, WARMUP, "final_test")


def test_slots_are_the_point_in_time_top20(src):
    s, info = src
    host, meta = D.load_host(with_5m=False)
    rank = host["feat"][:, :, meta["features"].index("pit_rank")]
    rng = np.random.default_rng(0)
    hours = rng.integers(35000, info["hours"], 300)
    sl = np.asarray(s.slots)
    for h in hours:
        for k in range(20):
            c = sl[h, k]
            if c >= 0:
                assert rank[h, c] == k + 1
            else:
                assert not (rank[h] == k + 1).any()
    assert (sl[hours] >= 0).mean() > 0.9  # coverage
    assert info["tradable_slot_hours"] <= info["ranked_slot_hours"]


def test_source_is_cut_before_the_protected_segments(src):
    from xl import real as R  # noqa: PLC0415
    s, info = src
    assert info["hours"] == info["cut_at_hour"] <= R.protected_hour()
    assert s.data.mark5.shape[0] == 12 * info["hours"]
    with pytest.raises((PermissionError, ValueError)):
        R.validate_starts([info["hours"] - 10], s, 48)
    splits = json.loads(D.SPLITS.read_text())
    h_unused = (D._ms(splits["segments"]["unused"][0]) - D.T0_MS) // D.HOUR_MS
    with pytest.raises((PermissionError, ValueError)):
        R.make_market([h_unused - 20], s, 48, Need())


def test_month_boundary_compulsory_exit_is_accounted(src):
    """Review findings: an asset that leaves the top 20 is sold by the replay outside the slots;
    its sale must reach implementation shortfall, and holdings outside the slots are not cash; a
    baseline's fixed quantities follow the asset, not the slot."""
    from xl import real as R  # noqa: PLC0415
    s, _ = src
    sl = np.asarray(s.slots)
    starts = [h for _, h in R.eval_starts(48)]
    h0 = next(h for h in starts if (sl[h + 1: h + 48] != sl[h]).any())
    rc = run_cfg(SCALES["smoke"], "m", False)
    be = R.RealBackend(rc, s)
    ep = R.make_market(jnp.asarray([h0]), s, rc.horizon, Need())
    hi = jax.jit(BL.make_eval("buy_and_hold", be, None))(ep, jax.random.PRNGKey(0))
    slot = np.asarray(ep.slot[0])
    k = int(np.argmax((slot[1:] != slot[:-1]).any(1))) + 1  # first hour with a change
    new = ~np.isin(slot[k], slot[k - 1]) & (slot[k] >= 0)  # assets entering the top 20
    qt = np.asarray(hi.q_target[0])
    assert new.any()
    assert (qt[k:, new] <= 1e-9).all()  # buy-and-hold never buys an asset that entered later
    # the departed assets are sold outside the slots: cash weight + slot weights < 1 while held
    w = np.asarray(hi.w_actual[0])
    assert (w.sum(-1)[k:] < 1.0 + 1e-6).all()
    assert np.isfinite(np.asarray(hi.is_cost)).all()
    # assets that stay in the top 20 but change rank keep their holdings (no liquidation)
    u = np.asarray(hi.units[0])
    before = {int(c): u[k - 1, j] for j, c in enumerate(slot[k - 1]) if c >= 0}
    after = {int(c): u[k, j] for j, c in enumerate(slot[k]) if c >= 0}
    moved = [c for c in before if c in after and list(slot[k - 1]).index(c) != list(slot[k]).index(c)]
    for c in moved:
        assert after[c] >= 0.98 * before[c], (c, before[c], after[c])


def test_replay_baselines_and_policy(src):
    from xl import real as R  # noqa: PLC0415
    s, _ = src
    rc = run_cfg(SCALES["smoke"], "m", False)
    be = R.RealBackend(rc, s)
    starts = [h for _, h in R.eval_starts(rc.horizon, max_per_fold=1)][:3]
    ep = R.make_market(jnp.asarray(starts), s, rc.horizon, Need(rules=True))
    hi = jax.jit(BL.make_eval("cash", be, None))(ep, jax.random.PRNGKey(0))
    np.testing.assert_allclose(np.asarray(hi.value), be.cfg.initial_value)
    hi = jax.jit(BL.make_eval("equal_weight", be, None))(ep, jax.random.PRNGKey(0))
    w = np.asarray(hi.w_actual)
    assert (w >= -1e-6).all() and (np.asarray(hi.gross) <= 1 + 1e-3).all()
    spec = A.ARMS["hrl2_no_eltra"]
    from m1.market import Normalizer  # noqa: PLC0415
    ep = R.make_market(jnp.asarray(starts), s, rc.horizon, Need(feats=True), norm=Normalizer(
        jnp.zeros(50), jnp.ones(50)))
    p = A.init_params(jax.random.PRNGKey(0), spec, rc, 20)
    p = {k: dict(v, log_std=v["log_std"] + 1.0) for k, v in p.items()}
    _, hi = jax.jit(jax.vmap(lambda e, k: A.rollout(p, e, k, spec, be, None)))(
        ep, jax.random.split(jax.random.PRNGKey(1), len(starts)))
    wt = np.asarray(hi.w_target)
    assert (wt >= 0).all() and (wt.sum(-1) <= 1 + 1e-5).all()
    assert (np.asarray(hi.units) >= -1e-6).all() and np.isfinite(np.asarray(hi.value)).all()


def test_replay_hour_positions_change_by_fills(src):
    from xl import real as R  # noqa: PLC0415
    s, _ = src
    rc = run_cfg(SCALES["smoke"], "m", True)
    be = R.RealBackend(rc, s)
    h0 = R.eval_starts(rc.horizon, max_per_fold=1)[0][1]
    ep = jax.tree_util.tree_map(lambda a: a[0], R.make_market(jnp.asarray([h0]), s, rc.horizon, Need()))
    bs = be.start(ep, None)

    def ex(so, j, c):
        return jnp.full_like(so.rem, 0.5), jnp.zeros_like(so.rem), None, c, None

    hour = jax.jit(lambda st, tu: be.hour(st, tu, 0, None, ex, None)[:2])
    for _ in range(4):
        px, _, v = be.marks(bs, None)
        pos0 = np.asarray(be.pos(bs), np.float64)
        bs, out = hour(bs, 0.04 * v / px)
        pos1 = np.asarray(be.pos(bs), np.float64)
        np.testing.assert_allclose(pos1 - pos0, np.asarray(out.fill, np.float64).sum(0),
                                   rtol=1e-4, atol=1e-6 * np.abs(pos1).max() + 1e-9)
