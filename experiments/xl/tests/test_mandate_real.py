"""The mandate task on the real-data replay (xl/mtask_real.py) and the walk-forward campaign's
refusals (run_mandate_real.py): the replay counterparts of tests/test_mandate.py.

A synthetic panel (always runs): four pairs from 2018 to fold 0's test end; A and B are monthly
members throughout; C leaves the top 20 at the start of 2022-03 (a compulsory exit); D has no bar
for the seven days before 2022-03-16 01:00, when its listing episode ends (no-trade and listing-end
exclusions). Every value after fold 0's training end can be poisoned. One test uses the real panel
(development-only copy) when it is present. NOT A RESULT: nothing here compares arms.
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs_real import data as D
from envs_real import dev_copy as DC
from envs_real.env import _COSTS, _impact_total
from m1.config import PPOConfig
from xl import mandate as M
from xl import marms as MA
from xl import mtask as T
from xl import mtask_real as MR
from xl import real as R
from xl import real_inputs as I
from xl import real_sampler as S
from xl.market import Need

QUIET = dict(log=lambda *_: None)
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "envs_real_test_dev_cut", HERE.parents[1] / "envs_real" / "tests" / "test_dev_cut.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
FEATS = _mod.FEATS
SYMS = ["AUSDT", "BUSDT", "CUSDT", "DUSDT", "EUSDT"]


def _row(day: str, hour: int = 0) -> int:
    t = dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc) + dt.timedelta(hours=hour)
    return int((t.timestamp() * 1000 - D.T0_MS) // D.HOUR_MS)


TEST_END = (D.segment_bounds("test", 0)[1] - D.T0_MS) // D.HOUR_MS
C_LEAVES = _row("2022-02-28", 23)  # the month's ranks change at the bar closing at 00:00 UTC
D_EXIT = _row("2022-03-16", 1)  # D's listing episode ends (no bar for the 168 hours before)
TRAIN_END = S.block_rows("train", 0)[1]
E_JOINS = _row("2022-04-30", 23)  # E becomes a monthly member only in May 2022, after the events


def write_panel(root: Path, poison_after: int | None = None, seed: int = 0, T: int = TEST_END + 48,
                e_member: bool = True):
    rng = np.random.default_rng(seed)
    N = len(SYMS)
    d = root / "panel" / "dense"
    d.mkdir(parents=True)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 2e-3, (T, N)), 0))
    ep = np.zeros((T, N), np.int16)
    feat = np.zeros((T, N, len(FEATS)), np.float32)
    # as-of ADV and sigma that move every hour, so a parent's frozen values differ from later ones
    feat[:, :, 0] = 2e8 * np.exp(np.cumsum(rng.normal(0, 0.05, (T, N)), 0) / 10)
    feat[:, :, 1] = 0.04 * np.exp(0.5 * np.sin(np.arange(T) / 7.0))[:, None]
    feat[:, :, 2] = rng.integers(0, 6, (T, N))
    feat[:, :, 3] = np.arange(1, N + 1)[None]
    feat[C_LEAVES:, 2, 3] = 0  # C leaves the monthly top 20
    feat[:, 4, 3] = 0
    if e_member:
        feat[E_JOINS:, 4, 3] = 5  # E: a member only from May 2022
    gap = slice(D_EXIT - 168, D_EXIT)
    close[gap, 3] = np.nan
    ep[D_EXIT:, 3] = -1  # D's episode ended (causally: 7 days without a bar)
    feat[D_EXIT:, 3, 3] = 0
    qv5 = np.full((12 * T, N), 2e6, np.float32)
    qv5[12 * gap.start: 12 * gap.stop, 3] = 0.0
    qv5[12 * D_EXIT:, 3] = 0.0
    c5 = np.repeat(close, 12, 0)
    vw = c5 * (1 + 3e-4 * rng.normal(size=c5.shape))
    with np.errstate(invalid="ignore", divide="ignore"):
        v5 = np.where(qv5 > 0, qv5 / vw, 0.0)
    arrs = {"h_features": feat, "h_episode": ep, "h_close": close.astype(np.float32),
            "h_high": (close * 1.002).astype(np.float32), "h_low": (close * 0.998).astype(np.float32),
            "h_quote_volume": np.where(np.isfinite(close), 2.4e7, 0.0).astype(np.float32),
            "m5_close": c5.astype(np.float32), "m5_volume": v5.astype(np.float32),
            "m5_quote_volume": qv5}
    if poison_after is not None:
        for k, a in arrs.items():
            r = poison_after * (12 if k.startswith("m5_") else 1)
            if a.dtype == np.int16:
                a[r:] = rng.integers(-1, 3, a[r:].shape)
            else:
                a[r:] = rng.choice(np.array([np.nan, np.inf, 1e30, -5.0], np.float32), a[r:].shape)
                if k == "h_features":
                    a[r:, :, 3] = np.stack([rng.permutation(N) + 1 for _ in range(T - r)])
    for k, a in arrs.items():
        np.save(d / f"{k}.npy", a)
    meta = {"symbols": SYMS, "t0": "2018-01-01T00:00:00+00:00", "n_hours": T, "n_5m": 12 * T,
            "last_month": "2022-07", "publication_lag_s": 0, "features": FEATS,
            "dense_1h": ["close", "high", "low", "quote_volume"],
            "dense_5m": ["close", "volume", "quote_volume"], "top60": SYMS, "pit_top20_union": SYMS,
            "universe_sha256": "x", "manifest_sha256": "y", "splits_sha256": "z"}
    (d / "meta.json").write_text(json.dumps(meta))
    return root


def dev_copy_of(root: Path, out: Path) -> Path:
    """A development-only copy (envs_real/dev_copy.py) of a synthetic panel, so the tests also
    run under HRL_DEV_ONLY=1."""
    old = os.environ.pop(D.DEV_ONLY_ENV, None)  # the source is synthetic test data
    try:
        DC.write_copy(out, root, log=lambda *_: None)
    finally:
        if old is not None:
            os.environ[D.DEV_ONLY_ENV] = old
    return out


@pytest.fixture(scope="module")
def raw_panel(tmp_path_factory):
    return write_panel(tmp_path_factory.mktemp("mreal"))


@pytest.fixture(scope="module")
def panel(raw_panel, tmp_path_factory):
    return dev_copy_of(raw_panel, tmp_path_factory.mktemp("mreal_copy") / "dev")


@pytest.fixture(scope="module")
def world(panel):
    """The fold-0 test source, its backend and the episodes around the events."""
    src = R.build_source(ddir=panel, end_hour=TEST_END, **QUIET)[0]
    st = MR.test_starts(src, 0)
    pick = np.asarray([s for s in st if _row("2022-02-20") <= s + 1 <= _row("2022-03-13")], np.int32)
    assert len(pick) == 3
    be = R.RealBackend(MR.task_rc(n_envs=len(pick)), src)
    ep = R.make_market(pick, src, MR.EPISODE_HOURS, Need(), block="test", fold=0)
    return src, be, ep, st


def small_cfg(**sh):
    return MA.ArmsCfg(MA.Shared(inputs=sh.pop("inputs", "none"), init_pace="default",
                                ppo=PPOConfig(epochs=1, minibatches=2), n_envs=2, **sh))


def run(pol, ep, be, cfg=None, mkt_fn=None, tape="mandate", key=0):
    cfg = cfg or MR.task_cfg()

    def one(e, k):
        mk = None if mkt_fn is None else mkt_fn(e)
        return MR.run_episode(pol, e, k, be, cfg, mk, tape)
    return jax.jit(jax.vmap(one))(ep, jax.random.split(jax.random.PRNGKey(key), ep.key.shape[0]))


def first(tree, i=0):
    return jax.tree_util.tree_map(lambda a: a[i], tree)


@pytest.fixture(scope="module")
def all_runs(world):
    src, be, ep, _ = world
    cfg = small_cfg()
    h, f, _ = MA.make_arms(cfg, be.n)
    out = {c: run(T.control(c), ep, be)[0] for c in MR.CONTROLS}
    for arm in (h, f):
        p = arm.init(jax.random.PRNGKey(7))
        out[arm.name] = run(arm.policy(p, 168, be.L, False), ep, be)[0]
    out["cost2x"] = run(T.control("twap"), ep, be, MR.cost_scale(MR.task_cfg(), 2.0))[0]
    return out


# ------------------------------------------------------------------------------------------------
# Settlement and costs (section 4.3)
# ------------------------------------------------------------------------------------------------
def test_settlement_is_an_uncapped_market_order_plus_the_worst_of_adjustment():
    cfg = MR.task_cfg()
    r = jnp.array([4000.0, -2500.0, 1500.0, -800.0], jnp.float32)
    side = jnp.sign(r)
    p_dl = jnp.array([101.0, 55.0, 7.5, 2000.0], jnp.float32)
    Q = jnp.array([2e5, 5e4, 0.0, 3e5], jnp.float32)  # the parents' notional so far (nonzero)
    adv = jnp.array([3e8, 5e7, 1e7, 0.0], jnp.float32)  # the last one unknown: impact cap
    sig = jnp.array([0.03, 0.05, 0.08, jnp.nan], jnp.float32)
    hs = jnp.array([2e-4, 1e-3, 1e-3, 1e-3], jnp.float32)
    # the ordinary market order of r at p_dl, uncapped, with envs_real's cost identity on the
    # parent's carried notional
    costs, _ = _COSTS(cfg, r, p_dl, Q, adv, sig, hs)
    paid = np.asarray(costs[:, 0] + costs[:, 1] + costs[:, 2], np.float64)
    st = MR.settle(cfg, r, p_dl, p_dl, Q, adv, sig, hs, side)  # constant prices: B = P_dl
    np.testing.assert_allclose(np.asarray(st["c_settle"]), paid, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(st["cash_out"]), np.asarray(r * p_dl) + paid, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(st["timing"]), 0.0, atol=1e-6)
    # prices moved against every remainder: the order at P_dl, the adjustment zero
    B = p_dl * (1.0 - 0.01 * side)
    st2 = MR.settle(cfg, r, B, p_dl, Q, adv, sig, hs, side)
    np.testing.assert_allclose(np.asarray(st2["p_settle"]), np.asarray(p_dl), rtol=1e-7)
    np.testing.assert_allclose(np.asarray(st2["cash_out"]), np.asarray(st["cash_out"]), rtol=1e-6)
    # prices moved in favour: the remainder pays the arrival price (order + worst-of adjustment)
    B = p_dl * (1.0 + 0.01 * side)
    st3 = MR.settle(cfg, r, B, p_dl, Q, adv, sig, hs, side)
    np.testing.assert_allclose(np.asarray(st3["p_settle"]), np.asarray(B), rtol=1e-7)
    np.testing.assert_allclose(np.asarray(st3["cash_out"]),
                               np.asarray(st["cash_out"]) + np.asarray(r * (B - p_dl)), rtol=1e-5)
    np.testing.assert_allclose(np.asarray(st3["timing"]), 0.0, atol=1e-3)
    # doubled costs: every component doubles
    st4 = MR.settle(MR.cost_scale(cfg, 2.0), r, p_dl, p_dl, Q, adv, sig, hs, side)
    np.testing.assert_allclose(np.asarray(st4["c_settle"]), 2 * paid, rtol=1e-5)


def test_a_remainder_can_never_gain_from_a_price_move():
    cfg = MR.task_cfg()
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = jnp.asarray(rng.normal(0, 3000, 6), jnp.float32)
        p_dl = jnp.asarray(rng.uniform(1, 100, 6), jnp.float32)
        B = p_dl * jnp.asarray(np.exp(rng.normal(0, 0.05, 6)), jnp.float32)
        st = MR.settle(cfg, r, B, p_dl, jnp.zeros(6), jnp.full(6, 1e8), jnp.full(6, 0.03),
                       jnp.full(6, 1e-3), jnp.sign(r))
        side = np.sign(np.asarray(r))
        ps = np.asarray(st["p_settle"])
        assert np.all(side * (ps - np.asarray(B)) >= -1e-4)
        assert np.all(side * (ps - np.asarray(p_dl)) >= -1e-4)
        assert np.all(np.asarray(st["timing"]) >= -1e-3)


def test_fill_costs_are_envs_reals_with_frozen_sigma_adv_and_carried_notional():
    cfg = MR.task_cfg()
    x = jnp.array([10.0, -40.0, 3.0], jnp.float32)
    p = jnp.array([100.0, 20.0, 1e3], jnp.float32)
    Q = jnp.array([0.0, 1e4, 5e5], jnp.float32)
    adv, sig, hs = jnp.full(3, 1e7), jnp.full(3, 0.05), jnp.full(3, 1e-3)
    fee, spr, imp, n = MR.fill_costs(cfg, x, p, Q, adv, sig, hs)
    c, done = _COSTS(cfg, x, p, Q, adv, sig, hs)
    np.testing.assert_allclose(np.stack([fee, spr, imp, n], 1), np.asarray(c), rtol=1e-6)


def test_metaorder_impact_does_not_fall_when_a_parent_is_split_across_hours():
    """Charging I(Q_after) - I(Q_before) on the notional carried across hours gives I(sum) for any
    split; envs_real's hourly reset would give the sum of the pieces' impacts, which is lower."""
    cfg = MR.task_cfg()
    adv, sig, hs = jnp.float32(5e7), jnp.float32(0.05), jnp.float32(0.0)
    pieces = jnp.array([3e4, 5e4, 1e4, 7e4], jnp.float32)  # one parent's hourly notionals
    Q, tot = jnp.float32(0.0), 0.0
    for n in pieces:
        _, _, imp, nn = MR.fill_costs(cfg, n / 100.0, jnp.float32(100.0), Q, adv, sig, hs)
        Q, tot = Q + nn, tot + float(imp)
    once = float(MR.impact(cfg, pieces.sum(), adv, sig))
    assert tot == pytest.approx(once, rel=1e-5)
    reset = sum(float(_impact_total(cfg, n, adv, sig)) for n in pieces)
    assert reset < once * 0.9  # the artefact the frozen metaorder removes


def test_every_parents_impact_is_that_of_its_whole_notional(all_runs):
    """On every executor, cost - fees - spread of each scored parent = I(its whole quote notional,
    settlement included) with sigma and ADV frozen at arrival: however it was split."""
    cfg = MR.task_cfg()
    hs = 10e-4  # the synthetic pairs are not majors
    for name, out in all_runs.items():
        if name == "cost2x":
            continue
        d = MR.parents_np(out)
        m = d["scored"]
        imp = d["cost"][m] - d["fee"][m] - hs * d["traded"][m]
        want = np.asarray(_impact_total(cfg, jnp.asarray(d["traded"][m], jnp.float32),
                                        jnp.asarray(d["adv"][m], jnp.float32),
                                        jnp.asarray(d["sigma"][m], jnp.float32)), np.float64)
        np.testing.assert_allclose(imp, want, rtol=2e-3, atol=0.05, err_msg=name)
        assert want.sum() > 0


# ------------------------------------------------------------------------------------------------
# Disposition, costs counted once, one tape, fills within the remainder
# ------------------------------------------------------------------------------------------------
def test_every_unit_is_filled_or_settled_exactly_once_and_holdings_follow_the_tape(all_runs):
    for name, out in all_runs.items():
        p = out.parents
        q = np.asarray(p.q, np.float64)
        np.testing.assert_allclose(np.asarray(p.filled) + np.asarray(p.settled), q, rtol=1e-5,
                                   atol=1e-3, err_msg=name)
        # every account ends on the reference's units exactly (settlement to the target)
        np.testing.assert_array_equal(np.asarray(out.pos_end), np.asarray(out.u_ref_end), err_msg=name)
        np.testing.assert_allclose(np.asarray(out.pos_end), np.asarray(out.u_ref_end), rtol=1e-5,
                                   atol=1e-2, err_msg=name)
        assert (np.sign(np.asarray(p.filled)) * np.sign(q) >= 0).all(), name
        assert (np.abs(np.asarray(p.filled)) <= np.abs(q) * (1 + 1e-5) + 1e-3).all(), name
        assert not bool(out.gross_bound.any()) and not bool(out.bad.any()), name
        assert float(np.asarray(out.max_gross).max()) < MR.MAX_GROSS


def test_costs_are_counted_once(world, all_runs):
    """Account cash out = tape notional + the sum of shortfalls (excluded parents included, at
    zero cost) + write-offs, so no cost is missed or doubled; cost + timing = shortfall."""
    _, be, ep, _ = world
    E = ep.key.shape[0]
    for name, out in all_runs.items():
        p = out.parents
        q, B, S_ = (np.asarray(getattr(p, f), np.float64) for f in ("q", "B", "S"))
        cash_out = 1e6 - np.asarray(out.cash_end, np.float64)
        # holdings written off at an exit leave the account as cash in: value them at the end
        want = (q * B).reshape(E, -1).sum(1) + S_.reshape(E, -1).sum(1)
        wo = _writeoffs(be, ep, out)
        tol = 1.0 + 1e-6 * np.abs(q * B).reshape(E, -1).sum(1)
        assert (np.abs(cash_out + wo - want) <= tol).all(), (name, cash_out + wo - want)
        np.testing.assert_allclose(np.asarray(p.cost) + np.asarray(p.timing), S_, rtol=1e-5, atol=1e-2)
        if name in ("twap", "hourly", "H", "F"):
            assert np.asarray(p.c_settle).sum() > 10.0, name


def _writeoffs(be, ep, out):
    """Cash received from write-offs: the reference's units of each ended column at its exit,
    valued at the mark before it (the accounts hold the reference's units then)."""
    d = be.src.data
    exit5 = np.asarray(d.exit5)
    mark5 = np.asarray(d.mark5, np.float64)
    res = []
    for e in range(ep.key.shape[0]):
        h0 = int(ep.key[e, 0])
        lo, hi = 12 * (h0 + 1), 12 * (h0 + 169)
        tot = 0.0
        p = first(out.parents, e)
        q = np.asarray(p.q, np.float64)
        for j in range(lo, hi):
            for c in np.flatnonzero(exit5[j]):
                t = (j - lo) // 12  # the episode hour of the bar
                k = t // 24
                held = q[: k + 1, c].sum()  # the reference's units after directive k
                tot += held * mark5[j - 1, c]
        res.append(tot)
    return np.asarray(res)


def test_one_tape_for_every_arm_control_and_cost_condition(all_runs):
    ref = all_runs["twap"].parents
    for name, out in all_runs.items():
        for f in ("q", "B", "v_ref", "deadline", "issue", "excluded", "compulsory", "adv", "sigma"):
            np.testing.assert_array_equal(np.asarray(getattr(out.parents, f)),
                                          np.asarray(getattr(ref, f)), err_msg=f"{name}.{f}")


def test_tape_is_the_reference_portfolio_of_the_generator(world, all_runs):
    src, be, ep, _ = world
    d = src.data
    for e in range(ep.key.shape[0]):
        p = first(all_runs["twap"].parents, e)
        h0 = int(ep.key[e, 0])
        dk = M.directive_key_real(h0)
        np.testing.assert_array_equal(np.asarray(MR.directive_key(jnp.uint32(h0))), np.asarray(dk))
        C = d.mark5.shape[1]
        u, cash = np.zeros(C), 1e6
        for k in range(7):
            h = h0 + 24 * k
            mark = np.asarray(d.mark5[12 * (h + 1) - 1], np.float64)
            sl = np.asarray(src.slots[h])
            elig = np.asarray(src.tradable[h]) & (sl >= 0)
            w, _, Dk = M.draw_directive(dk, k, jnp.asarray(elig))
            wc = np.zeros(C)
            wc[sl[sl >= 0]] = np.asarray(w, np.float64)[sl >= 0]
            v = cash + (u * mark).sum()
            q = np.where(mark > 0, wc * v / np.where(mark > 0, mark, 1), 0) - u
            np.testing.assert_allclose(np.asarray(p.q[k]), q, rtol=2e-4, atol=1e-2)
            assert int(p.deadline[k]) == int(Dk)
            u, cash = u + q, cash - (q * mark).sum()
            # write-offs of ended listings before the next directive (the reference's holdings)
            for j in range(12 * (h + 1), 12 * (h + 25)):
                ex = np.asarray(d.exit5[j]) & (u != 0)
                cash += (u[ex] * np.asarray(d.mark5[j - 1], np.float64)[ex]).sum()
                u[ex] = 0.0


def test_fills_never_exceed_or_reverse_the_remainder_even_for_a_greedy_executor(world):
    _, be, ep, _ = world
    greedy = T.Policy(lambda n: (), lambda pc, mh, k: (jnp.full_like(mh.rem, 5.0), pc, None),
                      lambda pc, ms, k: (jnp.full_like(ms.rem, 3.0), jnp.full_like(ms.rem, 2.0), pc, None))
    out, _, _ = run(greedy, ep, be)
    rf = np.asarray(out.steps.rem_frac)
    act = np.asarray(out.steps.active)
    assert (rf[act] <= 1.0 + 1e-6).all() and (rf >= 0).all()
    p = out.parents
    q = np.asarray(p.q)
    assert (np.sign(np.asarray(p.filled)) * np.sign(q) >= 0).all()
    assert (np.abs(np.asarray(p.filled)) <= np.abs(q) * (1 + 1e-5) + 1e-3).all()


# ------------------------------------------------------------------------------------------------
# Exclusion by market data and compulsory exits, the same for every executor
# ------------------------------------------------------------------------------------------------
def _expected_exclusion(src, ep, out):
    """From the replay's arrays only: no trade in any bar of the window, or a listing end in it."""
    d = src.data
    vw, qv, ex = np.asarray(d.vwap5), np.asarray(d.qv5), np.asarray(d.exit5)
    trade = np.isfinite(vw) & (vw > 0) & (qv > 0)
    res = []
    for e in range(ep.key.shape[0]):
        h0 = int(ep.key[e, 0])
        p = first(out.parents, e)
        want = np.zeros(np.asarray(p.q).shape, bool)
        for k in range(7):
            Dk = int(p.deadline[k])
            lo, hi = 12 * (h0 + 24 * k + 1), 12 * (h0 + 24 * k + Dk + 1)
            want[k] = ~trade[lo:hi].any(0) | ex[lo:hi].any(0)
        res.append(want & (np.asarray(p.q) != 0))
    return np.stack(res)


def test_exclusion_is_decided_by_market_data_only_and_is_the_same_for_every_executor(world, all_runs):
    src, _, ep, _ = world
    want = _expected_exclusion(src, ep, all_runs["twap"])
    assert want.sum() >= 4  # D's no-trade days and its listing end
    for name, out in all_runs.items():
        got = np.asarray(out.parents.excluded) & (np.asarray(out.parents.q) != 0)
        np.testing.assert_array_equal(got, want, err_msg=name)
    d = MR.parents_np(all_runs["twap"])
    assert not (d["scored"] & d["excluded"]).any()
    # an excluded parent is still settled (holdings stay on the tape), at the last valid mark and
    # with the settlement's cost identity (review cycle 1, finding 15)
    x = d["excluded"] & (d["q"] != 0)
    np.testing.assert_allclose(d["filled"][x] + d["settled"][x], d["q"][x], rtol=1e-5)
    assert (d["c_settle"][x][d["settled"][x] != 0] > 0).all()


def test_compulsory_exits_are_applied_to_every_executor_alike(all_runs):
    ref = MR.parents_np(all_runs["twap"])
    comp = ref["compulsory"] & (ref["q"] != 0)
    assert comp.sum() >= 1 and (ref["q"][comp] < 0).all()  # C's sale after it left the top 20
    for name, out in all_runs.items():
        if name == "cost2x":
            continue
        d = MR.parents_np(out)
        for f in ("filled", "settled", "S", "cost", "timing"):
            np.testing.assert_allclose(d[f][comp], ref[f][comp], rtol=1e-5, atol=1e-3,
                                       err_msg=f"{name}.{f}")
    assert np.abs(ref["filled"][comp]).sum() > 0


def test_orphan_parents_do_not_occur_on_the_synthetic_events(all_runs):
    for name, out in all_runs.items():
        assert not np.asarray(out.parents.orphan).any(), name


# ------------------------------------------------------------------------------------------------
# Controls, against hand-computed schedules (no cap binding)
# ------------------------------------------------------------------------------------------------
def _excluded_slot(ep, p, e, k, s):
    c = int(ep.slot[e, 24 * k, s])
    return c < 0 or bool(p.excluded[k, c])


def test_controls_follow_their_hand_computed_schedules(world):
    _, be, ep, _ = world
    cfg = MR.task_cfg(participation=1.0)  # the cap never binds (2e6 per bar)
    checked = 0
    for name in MR.CONTROLS:
        out, _, _ = run(T.control(name), ep, be, cfg)
        e = 0
        p = first(out.parents, e)
        rf = np.asarray(out.steps.rem_frac[e], np.float64)  # [H, L, N]
        act = np.asarray(out.steps.active[e])
        for k in range(7):
            Dk = int(p.deadline[k])
            t0 = 24 * k
            for s in range(rf.shape[2]):
                if not act[t0, 0, s] or _excluded_slot(ep, p, e, k, s):
                    continue
                path = rf[t0: t0 + Dk, :, s].reshape(-1)  # after each slice of the window
                n = 12 * Dk
                if name == "twap":
                    want = 1.0 - np.arange(1, n + 1) / n
                elif name == "immediate":
                    want = np.zeros(n)
                else:  # hourly: R / h at the hour's first slice
                    want = np.repeat(1.0 - np.arange(1, Dk + 1) / Dk, 12)
                np.testing.assert_allclose(path, want, atol=2e-5, err_msg=f"{name} k{k} s{s}")
                checked += 1
    assert checked >= 3 * 7 * 3


def test_cost_scale_doubles_every_cost_component_and_nothing_else(all_runs):
    a, b = MR.parents_np(all_runs["twap"]), MR.parents_np(all_runs["cost2x"])
    np.testing.assert_array_equal(a["filled"], b["filled"])  # same fills: volumes, cap, prices
    m = a["scored"]
    np.testing.assert_allclose(b["cost"][m], 2 * a["cost"][m], rtol=2e-3, atol=0.05)
    np.testing.assert_allclose(b["timing"][m], a["timing"][m], rtol=1e-5, atol=1e-2)


# ------------------------------------------------------------------------------------------------
# The arms on the replay
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("over", [dict(), dict(shared=dict(inputs="eltra")),
                                  dict(h=dict(cadences=[6, 1], upper_hidden=[64, 64]))])
def test_parameter_counts_within_five_percent_on_the_replay(over):
    cfg = MA.cfg_from_dict(dict(over, shared=dict(over.get("shared", {}), init_pace="default")))
    skb = I.skb_dim(I.real_eltra_cfg()) if cfg.shared.inputs == "eltra" else MA.SKB_DIM
    assert skb == 9 or cfg.shared.inputs != "eltra"
    h, f, info = MA.make_arms(cfg, 20, skb)
    ch, cf = MA.n_params(h.init(jax.random.PRNGKey(0))), MA.n_params(f.init(jax.random.PRNGKey(0)))
    assert ch == info["h_params"] and cf == info["f_params"]
    assert abs(cf - ch) <= 0.05 * ch
    if cfg.shared.inputs == "eltra":  # the replay's ELTRA (nine outputs) enters both arms
        d = MA.obs_dims(cfg, 20, skb)
        assert d["lo"] == MA.obs_dims(cfg, 20)["lo"] + 1


def test_f_never_sees_less_than_h_on_the_replay(world):
    """The arms' inputs on the replay: every input of every level of H, except H's own decisions,
    is among F's, by name and value, at every slice of an episode."""
    _, be, ep, _ = world
    e = first(ep)
    seen = {}

    def spy_hour(pc, mh, k):
        seen.setdefault("mh", mh)
        return jnp.ones_like(mh.rem), pc, None

    def spy_slice(pc, ms, k):
        seen.setdefault("ms", ms)
        return jnp.full_like(ms.rem, 0.2), jnp.zeros_like(ms.rem), pc, None
    jax.eval_shape(lambda x: MR.run_episode(T.Policy(lambda n: (), spy_hour, spy_slice), x,
                                            jax.random.PRNGKey(0), be, MR.task_cfg()), e)
    assert set(seen) == {"mh", "ms"}  # the replay fills both observation records
    from tests.test_mandate import _random_hour_slice  # noqa: PLC0415
    mh, ms = _random_hour_slice(20, 1)
    f_step, f_hour = dict(MA.f_step_parts(ms, 12)), dict(MA.f_hourly_parts(mh, 168))
    for name, val in MA.lower_parts(ms, 12):
        if name not in MA.H_DECISIONS:
            np.testing.assert_array_equal(np.asarray(f_step[name]), np.asarray(val), err_msg=name)
    for name, val in MA.upper_parts(mh, 168, ms.qty_h):
        if name not in MA.H_DECISIONS:
            np.testing.assert_array_equal(np.asarray(f_hour[name]), np.asarray(val), err_msg=name)


def _floor_params(arm, key=0):
    p = arm.init(jax.random.PRNGKey(key))
    return {lv: dict(v, a=dict(v["a"], b=v["a"]["b"] - 20.0)) for lv, v in p.items()}


@pytest.mark.parametrize("name", ["H", "F"])
def test_deadline_override_is_the_same_for_h_and_f_on_the_replay(world, name):
    _, be, ep, _ = world
    cfg = small_cfg()
    arm = dict(zip(("H", "F"), MA.make_arms(cfg, be.n)[:2]))[name]
    out, _, _ = run(arm.policy(_floor_params(arm), 168, be.L, True), ep, be,
                    MR.task_cfg(participation=1.0))
    rf = np.asarray(out.steps.rem_frac[0], np.float64)
    act = np.asarray(out.steps.active[0])
    p = first(out.parents)
    checked = 0
    for k in range(7):
        Dk = int(p.deadline[k])
        t0 = 24 * k
        for s in range(rf.shape[2]):
            if not act[t0, 0, s] or _excluded_slot(ep, p, 0, k, s):
                continue
            checked += 1
            before = rf[t0: t0 + Dk - 1, :, s]
            assert (before > 1.0 - 1e-5).all()  # nothing traded before the deadline hour
            last = rf[t0 + Dk - 1, :, s]  # the TWAP pace over the deadline hour
            np.testing.assert_allclose(last, 1.0 - np.arange(1, 13) / 12, atol=1e-4)
    assert checked >= 14


def test_one_ppo_iteration_of_each_arm_on_the_replay_is_finite_and_moves(panel):
    src = R.build_source(ddir=panel, end_hour=TRAIN_END, **QUIET)[0]
    st = MR.block_starts(src, "train", 0)
    assert st.size > 100 and ((st + 1) % 24 == 0).all()
    be = R.RealBackend(MR.task_rc(n_envs=2), src)
    ep = R.make_market(st[:2], src, 168, Need(), block="train", fold=0)
    cfg = small_cfg()
    for arm in MA.make_arms(cfg, be.n)[:2]:
        params, opt = jax.jit(MA.make_init(arm))(jax.random.PRNGKey(0), jnp.float32(3e-4))
        upd = MR.make_update(arm, be, MR.task_cfg(), "train", 0)
        p2, _, log = upd(params, opt, ep, jax.random.PRNGKey(0), jnp.int32(0), jnp.float32(3e-4))
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(p2))
        assert np.isfinite(float(log["train_is_bp"])) and float(log["bad"]) == 0
        assert any(not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in
                   zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(p2)))


def test_ppo_re_evaluation_matches_the_rollout_on_the_replay(panel):
    src = R.build_source(ddir=panel, end_hour=TRAIN_END, **QUIET)[0]
    st = MR.block_starts(src, "train", 0)[:1]
    be = R.RealBackend(MR.task_rc(n_envs=1), src)
    ep = first(R.make_market(st, src, 168, Need(), block="train", fold=0))
    cfg = small_cfg()
    for arm in MA.make_arms(cfg, be.n)[:2]:
        p = arm.init(jax.random.PRNGKey(1))
        out, ah, as_ = jax.jit(lambda e: MR.run_episode(arm.policy(p, 168, be.L, False), e,
                                                        jax.random.PRNGKey(2), be, MR.task_cfg(),
                                                        MA.market_inputs(e, cfg)))(ep)
        for lv, tr in MA.trajectories(arm, out.steps, ah, as_, cfg.shared).items():
            obs = tr.obs
            if lv == "f":
                obs = MA.SplitObs(obs.step, jnp.broadcast_to(obs.hourly, (obs.step.shape[0],) + obs.hourly.shape))
            else:
                obs = obs if obs.ndim == 3 else obs[None]
            mean, log_std, v = MA.level_apply(arm, lv, be.L)(p[lv], obs)
            act = tr.act if tr.act.ndim == 3 else tr.act[None]
            np.testing.assert_allclose(np.asarray(MA.gaussian_logp(mean, log_std, act)).reshape(-1),
                                       np.asarray(tr.logp).reshape(-1), rtol=1e-4, atol=2e-3)


# ------------------------------------------------------------------------------------------------
# No look-ahead: after a decision hour, and after a fold's training end
# ------------------------------------------------------------------------------------------------
def _poison_after(src, h_star: int, rng):
    """Every market array of the replay after decision hour h_star (hourly rows > h_star, bars
    from 12 (h_star + 1) on, i.e. those executed after that decision) multiplied by noise, ranks
    and exits redrawn."""
    d = src.data
    j = 12 * (h_star + 1)
    noise = lambda a, r: jnp.asarray(np.where(np.arange(a.shape[0]).reshape((-1,) + (1,) * (a.ndim - 1)) >= r,  # noqa: E731
                                              np.asarray(a) * rng.lognormal(0, 0.3, a.shape).astype(np.float32),
                                              np.asarray(a)))
    flip = lambda a, r: jnp.asarray(np.where(np.arange(a.shape[0]).reshape((-1,) + (1,) * (a.ndim - 1)) >= r,  # noqa: E731
                                             rng.uniform(size=a.shape) < 0.3, np.asarray(a)))
    data = d._replace(vwap5=noise(d.vwap5, j), qv5=noise(d.qv5, j), mark5=noise(d.mark5, j),
                      exit5=flip(d.exit5, j), adv=noise(d.adv, h_star + 1),
                      sigma=noise(d.sigma, h_star + 1))
    return src._replace(data=data, raw=noise(src.raw, h_star + 1), close=noise(src.close, h_star + 1),
                        volume=noise(src.volume, h_star + 1), sigma=noise(src.sigma, h_star + 1),
                        ret=noise(src.ret, h_star + 1))


def test_no_look_ahead_market_data_after_a_decision_hour_never_reach_it(world):
    src, be, ep, _ = world
    e = first(ep)
    h0 = int(e.key[0])
    t_star = 30
    src2 = _poison_after(src, h0 + t_star, np.random.default_rng(3))
    be2 = R.RealBackend(be.rc, src2)
    starts = np.asarray(ep.key[:1, 0])
    ep2 = first(R.make_market(starts, src2, 168, Need(), block="test", fold=0))
    cfg = small_cfg()
    for arm in MA.make_arms(cfg, be.n)[:2]:
        pol = arm.policy(arm.init(jax.random.PRNGKey(4)), 168, be.L, True)
        o1, ah1, as1 = jax.jit(lambda x: MR.run_episode(pol, x, jax.random.PRNGKey(5), be, MR.task_cfg()))(e)
        o2, ah2, as2 = jax.jit(lambda x: MR.run_episode(pol, x, jax.random.PRNGKey(5), be2, MR.task_cfg()))(ep2)
        a1, a2 = np.asarray(as1[1]), np.asarray(as2[1])  # slice actions [H, L, N, 2]
        # decisions up to and including the first slice of hour t_star (made before its bars)
        np.testing.assert_array_equal(a1[:t_star], a2[:t_star], err_msg=arm.name)
        np.testing.assert_array_equal(a1[t_star, 0], a2[t_star, 0], err_msg=arm.name)
        assert not np.array_equal(a1[t_star + 1:], a2[t_star + 1:])  # the perturbation reaches later ones
        for f in ("cost", "timing", "rem_frac"):
            np.testing.assert_array_equal(np.asarray(getattr(o1.steps, f))[:t_star],
                                          np.asarray(getattr(o2.steps, f))[:t_star], err_msg=f)
        if arm.name == "H":
            np.testing.assert_array_equal(np.asarray(ah1[0][1])[:t_star + 1],
                                          np.asarray(ah2[0][1])[:t_star + 1])


def test_no_look_ahead_after_the_training_end_fit_and_inputs_are_bit_identical(panel, tmp_path):
    """Sources bounded at fold 0's training end, the normaliser and PPO updates of H and F through
    the replay's mandate task are bit-identical on the clean panel and on one whose every value
    after the training end is replaced by NaN, inf, huge numbers, shuffled ranks and other
    listing episodes."""
    poisoned = dev_copy_of(write_panel(tmp_path / "poison", poison_after=TRAIN_END), tmp_path / "pc")
    srcs = [R.build_source(ddir=d, end_hour=TRAIN_END, **QUIET)[0] for d in (panel, poisoned)]
    leaves = lambda t: [np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(t)]  # noqa: E731
    assert leaves(srcs[0]) == leaves(srcs[1])
    norms = [I.fit_normalizer(s, 0) for s in srcs]
    assert leaves(norms[0][:2]) == leaves(norms[1][:2])
    st = MR.block_starts(srcs[0], "train", 0)
    assert (st == MR.block_starts(srcs[1], "train", 0)).all()
    cfg = small_cfg(inputs="feats")
    outs = []
    for s, n in zip(srcs, norms):
        be = R.RealBackend(MR.task_rc(n_envs=2), s)
        res = []
        for arm in MA.make_arms(cfg, be.n)[:2]:
            params, opt = jax.jit(MA.make_init(arm))(jax.random.PRNGKey(0), jnp.float32(3e-4))
            upd = MR.make_update(arm, be, MR.task_cfg(), "train", 0).inner
            for u in range(2):
                h0 = S.draw_starts(jax.random.PRNGKey(u), st, 2)
                ep = R.make_market(h0, s, 168, Need(feats=True), norm=n, block="train", fold=0)
                params, opt, _ = upd(params, opt, ep, jax.random.PRNGKey(0), jnp.int32(u), jnp.float32(3e-4))
            res.append(params)
        outs.append(res)
    for a, b in zip(*outs):
        assert leaves(a) == leaves(b)


# ------------------------------------------------------------------------------------------------
# Refusals of the campaign (section 8.3, item 6; the task's item 4)
# ------------------------------------------------------------------------------------------------
def RMR():
    import run_mandate_real as X  # noqa: PLC0415
    return X


def test_campaign_refuses_test_blocks_and_the_confirmation_range_for_training(world, panel):
    X = RMR()
    src = world[0]
    with pytest.raises(PermissionError):
        X.check_train_block("test")
    with pytest.raises(PermissionError):
        X.check_train_block("validation")
    with pytest.raises(PermissionError):
        X.check_train_block("confirm_fit")
    for b in ("test", "confirm_fit"):
        with pytest.raises(PermissionError):
            MR.block_starts(src, b, 0)
    # a test-block batch refused before any update
    ep = world[2]
    with pytest.raises(PermissionError):
        X.check_batch(ep, src, "train", 0, 168)
    with pytest.raises(PermissionError):  # make_market refuses training starts in a test block
        R.make_market(np.asarray(ep.key[:1, 0]), src, 168, Need(), block="train", fold=0)


def test_campaign_refuses_confirmation_seeds_folds_and_blocks_past_the_cut(tmp_path, monkeypatch):
    X = RMR()
    with pytest.raises(PermissionError):
        X.main(["--scale", "smoke", "--out", str(tmp_path / "a"), "--seeds", "1000000"])
    with pytest.raises(SystemExit):
        X.main(["--scale", "smoke", "--out", str(tmp_path / "b"), "--folds", "9"])
    with pytest.raises(SystemExit):
        X.check_folds([-1])
    X.check_blocks(range(9))  # the committed splits end at the cut
    sp = json.loads(D.SPLITS.read_text())
    sp["folds"][8]["test"] = ["2026-07-01", "2027-01-01"]  # 2026-H2, in any form
    f = tmp_path / "splits.json"
    f.write_text(json.dumps(sp))
    monkeypatch.setattr(D, "SPLITS", f)
    with pytest.raises(PermissionError):
        X.check_blocks([8])


def test_campaign_refuses_a_panel_that_is_not_a_development_only_copy(raw_panel, panel, monkeypatch):
    X = RMR()
    monkeypatch.setenv(D.DEV_ONLY_ENV, "1")
    monkeypatch.setenv("HRL_DATA_DIR", str(panel))
    assert X.check_dev_only()["dev_source"] == "dev_copy"
    monkeypatch.setenv("HRL_DATA_DIR", str(raw_panel))
    monkeypatch.delenv(D.DEV_ONLY_ENV, raising=False)
    assert X.check_dev_only()["dev_source"] == "full_panel_cut"
    monkeypatch.setenv(D.DEV_ONLY_ENV, "1")
    with pytest.raises(PermissionError):
        X.check_dev_only()


def test_evaluation_episodes_refuse_2026_h2_and_other_folds(world):
    src = world[0]
    with pytest.raises(PermissionError):  # fold 0's source: another fold's test block
        R.validate_starts(np.asarray([MR.test_starts(src, 0)[0]]), src, 168, 1)
    late = (D._ms("2026-07-01") - D.T0_MS) // D.HOUR_MS
    with pytest.raises((PermissionError, ValueError)):
        R.validate_starts(np.asarray([late]), src, 168, 0)


def test_test_starts_tile_the_block_from_its_first_hour(world):
    src, _, _, st = world
    lo, hi = D.segment_bounds("test", 0)
    assert D.T0_MS + (int(st[0]) + 1) * D.HOUR_MS == lo
    assert (np.diff(st) == 168).all() and ((st + 1) % 24 == 0).all()
    assert D.T0_MS + (int(st[-1]) + 169) * D.HOUR_MS <= hi < D.T0_MS + (int(st[-1]) + 337) * D.HOUR_MS
    assert len(st) == 25  # 181 days: 25 weeks, the last 6 days dropped


def test_fortnight_units_and_interval():
    X = RMR()
    d = dict(q=np.ones(10), episode=np.arange(10) // 2, notional=np.ones(10))
    u = X._with_units(d, np.arange(5), 0)
    np.testing.assert_array_equal(u["fortnight"], [0, 0, 0, 0, 1, 1, 1, 1, -1, -1])
    iv = X.interval([1.0, 2.0, 3.0, 4.0])
    assert iv["mean"] == 2.5 and iv["lower_one_sided"] < 2.5 < iv["ci95"][1]


# ------------------------------------------------------------------------------------------------
# The real panel (development-only copy), when present
# ------------------------------------------------------------------------------------------------
REAL = D.data_dir() / "panel" / "dense" / "meta.json"


@pytest.mark.skipif(not REAL.exists(), reason="real panel not present")
def test_real_panel_fold0_controls_account_and_exclusion():
    src = R.build_source(end_hour=TEST_END, **QUIET)[0]
    st = MR.test_starts(src, 0)[17:21]  # around 2022-05 (LUNA's listing end): exclusions occur
    be = R.RealBackend(MR.task_rc(n_envs=len(st)), src)
    ep = R.make_market(st, src, 168, Need(), block="test", fold=0)
    out = run(T.control("twap"), ep, be)[0]
    p = out.parents
    q = np.asarray(p.q, np.float64)
    m = q != 0
    rel = np.abs(np.asarray(p.filled, np.float64) + np.asarray(p.settled, np.float64) - q)[m] / np.abs(q[m])
    assert rel.max() < 1e-4
    assert not bool(out.bad.any()) and not bool(out.gross_bound.any())
    want = _expected_exclusion(src, ep, out)
    np.testing.assert_array_equal(np.asarray(p.excluded) & m.reshape(np.asarray(p.excluded).shape), want)
    assert want.sum() >= 1
    assert not np.asarray(p.orphan).any()
    E = len(st)
    S_, B = np.asarray(p.S, np.float64), np.asarray(p.B, np.float64)
    want = (q * B).reshape(E, -1).sum(1) + S_.reshape(E, -1).sum(1)
    got = 1e6 - np.asarray(out.cash_end, np.float64) + _writeoffs(be, ep, out)
    assert (np.abs(got - want) <= 5.0 + 1e-6 * np.abs(q * B).reshape(E, -1).sum(1)).all()


# ------------------------------------------------------------------------------------------------
# Review cycle 1 (docs/decisions/XL.md, 2026-12-21): regression tests of its findings
# ------------------------------------------------------------------------------------------------
def test_frozen_sigma_and_adv_are_those_of_the_issue_hour(world, all_runs):
    """sigma and ADV move every hour on the synthetic panel; each parent records (and its impact
    uses, previous test) the values at its directive's issue hour."""
    src, _, ep, _ = world
    d = src.data
    adv, sig = np.asarray(d.adv), np.asarray(d.sigma)
    p = all_runs["twap"].parents
    for e in range(ep.key.shape[0]):
        h0 = int(ep.key[e, 0])
        for k in range(7):
            q = np.asarray(p.q[e, k])
            m = q != 0
            np.testing.assert_array_equal(np.asarray(p.adv[e, k])[m], adv[h0 + 24 * k][m])
            np.testing.assert_array_equal(np.asarray(p.sigma[e, k])[m], sig[h0 + 24 * k][m])
            assert (adv[h0 + 24 * k + 6][m] != adv[h0 + 24 * k][m]).all()  # they do move later


def test_compulsory_sale_follows_envs_reals_exit_pace_recomputed_independently(world, all_runs):
    src, _, ep, _ = world
    d = src.data
    vw, qv = np.asarray(d.vwap5, np.float64), np.asarray(d.qv5, np.float64)
    p = all_runs["twap"].parents
    n = 0
    for e in range(ep.key.shape[0]):
        h0 = int(ep.key[e, 0])
        for k in range(7):
            for c in np.flatnonzero(np.asarray(p.compulsory[e, k]) & (np.asarray(p.q[e, k]) != 0)):
                q, Dk = float(p.q[e, k, c]), int(p.deadline[e, k])
                B = float(p.B[e, k, c])
                rem, traded, timing = q, 0.0, 0.0
                for hh in range(Dk):
                    for j in range(12):
                        jb = 12 * (h0 + 24 * k + hh + 1) + j
                        if not (np.isfinite(vw[jb, c]) and vw[jb, c] > 0 and qv[jb, c] > 0):
                            continue
                        want = rem / (12 - j)  # the hour's quantity is the whole remainder
                        cap = 0.01 * qv[jb, c] / vw[jb, c]
                        x = max(want, -cap) if want < 0 else min(want, cap)
                        rem -= x
                        traded += abs(x) * vw[jb, c]
                        timing += x * (vw[jb, c] - B)
                p_dl = float(d.mark5[12 * (h0 + 24 * k + Dk + 1) - 1, c])
                traded += abs(rem) * p_dl
                timing += rem * (min(B, p_dl) - B)  # a sale settles at the worse (lower) price
                np.testing.assert_allclose(float(p.filled[e, k, c]), q - rem, rtol=1e-4)
                np.testing.assert_allclose(float(p.settled[e, k, c]), rem, rtol=1e-3, atol=1e-2)
                np.testing.assert_allclose(float(p.traded[e, k, c]), traded, rtol=1e-5)  # bar by bar
                np.testing.assert_allclose(float(p.timing[e, k, c]), timing, rtol=1e-4, atol=1e-3)
                n += 1
    assert n >= 1


def test_small_fills_on_a_large_parent_are_never_lost(world):
    """Fills far below a parent's float32 resolution accumulate (compensated): the account ends
    on the tape's units and the disposition holds to 1e-6 of each parent."""
    _, be, ep, _ = world
    out = run(T.control("twap"), ep, be, MR.task_cfg(participation=2e-9))[0]
    p = out.parents
    q = np.asarray(p.q, np.float64)
    m = q != 0
    filled = np.asarray(p.filled, np.float64)
    assert (np.abs(filled[m]) > 0).any() and (np.abs(filled[m]) < 1e-6 * np.abs(q[m])).any()
    rel = np.abs(filled + np.asarray(p.settled, np.float64) - q)[m] / np.abs(q[m])
    assert rel.max() < 1e-6
    u, ur = np.asarray(out.pos_end, np.float64), np.asarray(out.u_ref_end, np.float64)
    assert (np.abs(u - ur) <= 1e-6 * np.abs(q).max(axis=(1,))).all()
    assert not bool(out.bad.any())


def test_gross_cap_reached_at_any_bar_is_flagged(world, monkeypatch):
    """The bar-level check: with the tolerance widened so that the episodes' ordinary gross
    (about 1) counts as reaching the cap, every episode is flagged; with the programme's
    tolerance none is."""
    _, be, ep, _ = world
    out = run(T.control("twap"), ep, be)[0]
    assert not bool(out.gross_bound.any()) and float(np.asarray(out.max_gross).max()) > 0.6
    monkeypatch.setattr(MR, "GROSS_TOL", 0.7)  # cap reached at 0.6 of max_gross = 1.2
    out2 = run(T.control("twap"), ep, be, key=1)[0]
    assert bool(out2.gross_bound.all())


def test_later_members_change_no_earlier_number(tmp_path, world):
    """A pair that becomes a member only after the episodes (E, from May 2022) is a column of the
    source, holding zeros before: the episodes' tapes, actions, fills and costs are bit-identical
    to those on a panel where E is never a member (and so not a column)."""
    src, be, ep, _ = world
    other = dev_copy_of(write_panel(tmp_path / "noE", e_member=False), tmp_path / "noE_copy")
    src2 = R.build_source(ddir=other, end_hour=TEST_END, **QUIET)[0]
    assert src2.data.mark5.shape[1] == src.data.mark5.shape[1] - 1
    be2 = R.RealBackend(be.rc, src2)
    starts = np.asarray(ep.key[:, 0])
    ep2 = R.make_market(starts, src2, 168, Need(), block="test", fold=0)
    cfg = small_cfg()
    h, f, _ = MA.make_arms(cfg, be.n)
    pols = [T.control("twap")] + [a.policy(a.init(jax.random.PRNGKey(3)), 168, be.L, True) for a in (h, f)]
    for pol in pols:
        o1, _, s1 = run(pol, ep, be)
        o2, _, s2 = run(pol, ep2, be2)
        p1, p2 = o1.parents, o2.parents
        for fld in ("q", "B", "S", "cost", "timing", "filled", "settled", "c_settle"):
            a1 = np.asarray(getattr(p1, fld))[..., :4]  # E is the last column
            np.testing.assert_array_equal(a1, np.asarray(getattr(p2, fld)), err_msg=fld)
        for fld in ("cost", "timing", "rem_frac"):
            np.testing.assert_array_equal(np.asarray(getattr(o1.steps, fld)), np.asarray(getattr(o2.steps, fld)))
        if s1 is not None:
            np.testing.assert_array_equal(np.asarray(s1[1]), np.asarray(s2[1]))
        np.testing.assert_array_equal(np.asarray(o1.cash_end), np.asarray(o2.cash_end))


def test_info_parity_on_concrete_replay_observations(world):
    """Every input of H's levels (except H's own decisions) is among F's, by name and value, at
    every hour and slice of a replay episode, with nine-dimensional ELTRA inputs."""
    _, be, ep, _ = world
    e = first(ep)
    mkt = jax.random.normal(jax.random.PRNGKey(0), (168, be.n, 9), jnp.float32)

    def hour(pc, mh, k):
        return jnp.ones_like(mh.rem), pc, dict(up=dict(MA.upper_parts(mh, 168, mh.rem)),
                                               top=dict(MA.upper_parts(mh, 168, None)),
                                               fh=dict(MA.f_hourly_parts(mh, 168)))

    def sl(pc, ms, k):
        return (jnp.full_like(ms.rem, 0.3), jnp.zeros_like(ms.rem), pc,
                dict(lo=dict(MA.lower_parts(ms, 12)), fs=dict(MA.f_step_parts(ms, 12))))
    out, ah, as_ = jax.jit(lambda x: MR.run_episode(T.Policy(lambda n: (), hour, sl), x,
                                                    jax.random.PRNGKey(0), be, MR.task_cfg(), mkt))(e)
    n = 0
    for lv in ("up", "top"):
        for name, v in ah[lv].items():
            if name in MA.H_DECISIONS:
                continue
            np.testing.assert_array_equal(np.asarray(ah["fh"][name]), np.asarray(v), err_msg=name)
            n += 1
    for name, v in as_["lo"].items():
        if name in MA.H_DECISIONS:
            continue
        np.testing.assert_array_equal(np.asarray(as_["fs"][name]), np.asarray(v), err_msg=name)
        n += 1
    assert n > 25 and np.asarray(ah["fh"]["mkt"]).shape[-1] == 9
    assert np.asarray(ah["fh"]["active"]).any()  # parents were active during the episode


def test_no_look_ahead_inside_an_active_window_with_features_and_ranks(world):
    """A decision hour inside a directive's window (not its issue): every market array after it,
    the features, ranks and tradability included, perturbed; with M1's features as inputs, every
    earlier decision and the first slice of that hour are unchanged."""
    from m1.market import Normalizer  # noqa: PLC0415
    src, be, ep, _ = world
    e = first(ep)
    p = first(run(T.control("twap"), ep, be)[0].parents, 0)
    k = int(np.argmax(np.asarray(p.deadline) >= 6))
    assert int(p.deadline[k]) >= 6
    t_star = 24 * k + 2
    h_star = int(e.key[0]) + t_star
    rng = np.random.default_rng(5)
    src2 = _poison_after(src, h_star, rng)
    T_ = src.slots.shape[0]
    after = (np.arange(T_) > h_star)[:, None]
    src2 = src2._replace(slots=jnp.asarray(np.where(after, np.asarray(src.slots)[:, ::-1], np.asarray(src.slots))),
                         tradable=jnp.asarray(np.where(after, rng.uniform(size=src.tradable.shape) < 0.5,
                                                       np.asarray(src.tradable))))
    norm = Normalizer(jnp.zeros(50), jnp.ones(50))
    st = np.asarray(ep.key[:1, 0])
    e1 = first(R.make_market(st, src, 168, Need(feats=True), norm=norm, block="test", fold=0))
    e2 = first(R.make_market(st, src2, 168, Need(feats=True), norm=norm, block="test", fold=0))
    be2 = R.RealBackend(be.rc, src2)
    cfg = small_cfg(inputs="feats")
    for arm in MA.make_arms(cfg, be.n)[:2]:
        pol = arm.policy(arm.init(jax.random.PRNGKey(4)), 168, be.L, True)
        f = lambda x, b: MR.run_episode(pol, x, jax.random.PRNGKey(5), b, MR.task_cfg(),  # noqa: E731
                                        MA.market_inputs(x, cfg))
        o1, ah1, as1 = jax.jit(lambda x: f(x, be))(e1)
        o2, ah2, as2 = jax.jit(lambda x: f(x, be2))(e2)
        a1, a2 = np.asarray(as1[1]), np.asarray(as2[1])
        np.testing.assert_array_equal(a1[:t_star], a2[:t_star], err_msg=arm.name)
        np.testing.assert_array_equal(a1[t_star, 0], a2[t_star, 0], err_msg=arm.name)
        assert np.abs(a1[t_star, 0]).sum() > 0 and not np.array_equal(a1[t_star + 1:], a2[t_star + 1:])
        # the learning signals are masked after the episode where a window's exclusion (decided by
        # its data, which the perturbation may change) applies: compare where both keep the slice
        both = np.asarray(o1.steps.active)[:t_star] & np.asarray(o2.steps.active)[:t_star]
        np.testing.assert_array_equal(np.asarray(o1.steps.rem_frac)[:t_star][both],
                                      np.asarray(o2.steps.rem_frac)[:t_star][both])
        if arm.name == "H":
            np.testing.assert_array_equal(np.asarray(ah1[0][1])[:t_star + 1], np.asarray(ah2[0][1])[:t_star + 1])


def test_the_replay_update_refuses_a_test_block_batch(world, panel):
    src, be, ep, _ = world
    h, _, _ = MA.make_arms(small_cfg(), be.n)
    upd = MR.make_update(h, be, MR.task_cfg(), "train", 0)
    params, opt = jax.jit(MA.make_init(h))(jax.random.PRNGKey(0), jnp.float32(3e-4))
    with pytest.raises(PermissionError):
        upd(params, opt, ep, jax.random.PRNGKey(0), jnp.int32(0), jnp.float32(3e-4))
    for block, fold in (("test", 0), ("validation", 0), ("confirm_fit", None), ("train", None),
                        ("train", 9)):
        with pytest.raises(PermissionError):
            MR.make_update(h, be, MR.task_cfg(), block, fold)
    assert not hasattr(MA.make_update, "__wrapped__")
    import inspect  # noqa: PLC0415
    assert "runner" not in inspect.signature(MA.make_update).parameters  # no public bypass


def test_slice_asset_subsets_and_negative_values_are_refused():
    with pytest.raises(ValueError):
        MA.cfg_from_dict(dict(shared=dict(slice_assets=-19)))
    cfg = MA.cfg_from_dict(dict(shared=dict(slice_assets=25)))
    assert MA.asymmetric(cfg, 20)
    X = RMR()
    with pytest.raises(ValueError):
        X.arms_cfg(X.SCALES["smoke"], _json(dict(shared=dict(slice_assets=25))))


def _json(d):
    import tempfile  # noqa: PLC0415
    f = Path(tempfile.mkdtemp()) / "cfg.json"
    f.write_text(json.dumps(d))
    return f


def test_a_split_other_than_the_committed_one_is_refused(tmp_path, monkeypatch):
    X = RMR()
    sp = json.loads(D.SPLITS.read_text())
    for edit in (lambda s: s["folds"][0].__setitem__("train", s["folds"][0]["test"]),
                 lambda s: s["folds"][0].__setitem__("train", ["2019-01-01", "2026-06-01"]),
                 lambda s: s["segments"].__setitem__("unused", ["2027-01-01", "2027-06-01"])):
        x = json.loads(json.dumps(sp))
        edit(x)
        f = tmp_path / "s.json"
        f.write_text(json.dumps(x))
        monkeypatch.setattr(D, "SPLITS", f)
        with pytest.raises(PermissionError):
            X.check_blocks([0, 8])
    monkeypatch.setattr(D, "SPLITS", HERE.parents[1] / "data" / "splits.json")
    X.check_blocks(range(9))


# ------------------------------------------------------------------------------------------------
# The campaign end to end on the synthetic panel, and the merge's rejections
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def campaign(panel, tmp_path_factory):
    """`run_mandate_real.py --scale smoke --folds 0 --rate-fold 0 --seeds 0 1` on the synthetic
    panel's development-only copy (fold 0: train, validation, test)."""
    X = RMR()
    out = tmp_path_factory.mktemp("campaign") / "run"
    old = {k: os.environ.get(k) for k in ("HRL_DATA_DIR", D.DEV_ONLY_ENV)}
    os.environ["HRL_DATA_DIR"], os.environ[D.DEV_ONLY_ENV] = str(panel), "1"
    try:
        assert X.main(["--scale", "smoke", "--out", str(out), "--folds", "0", "--rate-fold", "0",
                       "--seeds", "0", "1"]) == 0
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return out


def _remerge(campaign, tmp_path, mutate):
    import shutil  # noqa: PLC0415
    from xl import campaign as Cm  # noqa: PLC0415
    X = RMR()
    d = tmp_path / "m"
    shutil.copytree(campaign, d)
    mutate(d, Cm)
    sc = X.SCALES["smoke"]
    return X.merge(d, sc, X.arms_cfg(sc, None), [0], [0, 1], 0, True)


def test_campaign_end_to_end_is_complete(campaign):
    s = json.loads((campaign / "summary.json").read_text())
    assert s["complete"], s["invalid_reasons"]
    assert s["seeds_complete"] == [0, 1] and s["flat_record"]["seeds"] == [0, 1]
    assert s["rate_check"]["leaks_across_folds"] is False  # fold 0 rates fold 0 only
    assert "SMOKE RUN: NOT A RESULT" in s["status"]


def _edit(d, Cm, name, fn):
    f = d / "raw" / name
    r = Cm.load(f)
    fn(r)
    Cm.save(r, f)


def test_merge_rejects_tampered_or_incomplete_records(campaign, tmp_path):
    cases = {
        "notionals": lambda d, Cm: _edit(d, Cm, "eval_F_f0_s0.pkl", lambda r: r["results"]["base"]["parents"].__setitem__(
            "notional", r["results"]["base"]["parents"]["notional"] * 0.5)),
        "planned starts": lambda d, Cm: _edit(d, Cm, "eval_H_f0_s1.pkl", lambda r: [
            r["results"][ev].update(starts=r["results"][ev]["starts"][:1], episodes=1,
                                    parents={k: v[:1] for k, v in r["results"][ev]["parents"].items()})
            for ev in r["results"]]),
        "selected checkpoint": lambda d, Cm: _edit(d, Cm, "eval_H_f0_s0.pkl",
                                                   lambda r: r["ident"].__setitem__("params", "0" * 16)),
        "not finite": lambda d, Cm: _edit(d, Cm, "eval_H_f0_s0.pkl", lambda r: r["results"]["base"]["parents"]["S"].__setitem__(
            np.unravel_index(np.argmax(np.abs(r["results"]["base"]["parents"]["q"])), r["results"]["base"]["parents"]["q"].shape), np.nan)),
        "lr_selection": lambda d, Cm: (d / "lr_selection.json").write_text(json.dumps(
            {a: dict(index=9) for a in ("H", "F")})),
        "validation": lambda d, Cm: [_edit(d, Cm, f, lambda r: r.__setitem__("bad_val", 1))
                                     for f in [p.name for p in (d / "raw").glob("fit_F_f0_r*_s1.pkl")]],
    }
    for key, mutate in cases.items():
        s = _remerge(campaign, tmp_path / key.replace(" ", "_"), mutate)
        assert not s["complete"], key
        assert any(key.split()[0] in r for r in s["invalid_reasons"]), (key, s["invalid_reasons"][:5])


def test_flat_record_does_not_depend_on_h(campaign, tmp_path):
    def kill_h(d, Cm):
        _edit(d, Cm, "eval_H_f0_s0.pkl", lambda r: r.__setitem__("diverged", True))
    s = _remerge(campaign, tmp_path / "killh", kill_h)
    assert not s["complete"] and s["flat_record"]["seeds"] == [0, 1]


def test_a_checkpoint_of_another_fit_is_refused(campaign, tmp_path, panel, monkeypatch):
    import shutil  # noqa: PLC0415
    X = RMR()
    d = tmp_path / "ck"
    shutil.copytree(campaign, d)
    from xl import campaign as Cm  # noqa: PLC0415
    ck = sorted((d / "raw").glob("ckpt_*.pkl"))[0]
    r = Cm.load(ck)
    r["ident"] = dict(r["ident"], n_updates=999)
    Cm.save(r, ck)
    for f in (d / "raw").glob("fit_*.pkl"):
        f.unlink()  # so the fits resume from their checkpoints
    for f in (d / "raw").glob("done_*"):
        f.unlink()
    monkeypatch.setenv("HRL_DATA_DIR", str(panel))
    monkeypatch.setenv(D.DEV_ONLY_ENV, "1")
    with pytest.raises(SystemExit):
        X.main(["--scale", "smoke", "--out", str(d), "--folds", "0", "--rate-fold", "0",
                "--seeds", "0", "1"])


# ------------------------------------------------------------------------------------------------
# Review cycle 2
# ------------------------------------------------------------------------------------------------
def test_execution_pace_does_not_change_cost_at_constant_prices(world):
    """Constant marks and VWAPs, no participation cap: whatever the pace (all at once, TWAP, hourly
    slices), each parent's traded notional, fees and impact are the same (compensated sums and the
    telescoped metaorder impact), so its cost is."""
    src, be, ep, _ = world
    d = src.data
    const = jnp.where(d.mark5 > 0, 100.0, d.mark5)
    src_c = src._replace(data=d._replace(mark5=const, vwap5=jnp.where(jnp.isfinite(d.vwap5), 100.0, d.vwap5)))
    be_c = R.RealBackend(be.rc, src_c)
    cfg = MR.task_cfg(participation=1.0)
    outs = {c: MR.parents_np(run(T.control(c), ep, be_c, cfg)[0]) for c in MR.CONTROLS}
    ref = outs["immediate"]
    m = ref["scored"] & (np.abs(ref["settled"]) < 1e-6 * np.abs(ref["q"]))
    assert m.sum() > 20
    for c, x in outs.items():
        m2 = m & (np.abs(x["settled"]) < 1e-6 * np.abs(x["q"]))
        for f in ("traded", "fee", "cost"):
            np.testing.assert_allclose(x[f][m2], ref[f][m2], rtol=2e-6, err_msg=f"{c}.{f}")


def test_equal_weight_tape_is_its_reference_portfolio(world):
    src, be, ep, _ = world
    d = src.data
    out = run(T.control("twap"), ep, be, tape="equal_weight")[0]
    e = 0
    p = first(out.parents, e)
    h0 = int(ep.key[e, 0])
    C = d.mark5.shape[1]
    u, cash = np.zeros(C), 1e6
    for k in range(7):
        h = h0 + 24 * k
        mark = np.asarray(d.mark5[12 * (h + 1) - 1], np.float64)
        sl = np.asarray(src.slots[h])
        elig = np.asarray(src.tradable[h]) & (sl >= 0)
        wc = np.zeros(C)
        wc[sl[elig]] = 1.0 / max(elig.sum(), 1)
        v = cash + (u * mark).sum()
        q = np.where(mark > 0, wc * v / np.where(mark > 0, mark, 1), 0) - u
        np.testing.assert_allclose(np.asarray(p.q[k]), q, rtol=2e-4, atol=1e-2)
        _, _, Dk = M.draw_directive(M.directive_key_real(h0), k, jnp.asarray(elig))
        assert int(p.deadline[k]) == int(Dk)  # the primary tape's deadlines
        u, cash = u + q, cash - (q * mark).sum()
        for j in range(12 * (h + 1), 12 * (h + 25)):
            ex = np.asarray(d.exit5[j]) & (u != 0)
            cash += (u[ex] * np.asarray(d.mark5[j - 1], np.float64)[ex]).sum()
            u[ex] = 0.0


def test_per_asset_states_follow_the_asset_when_slots_change(world):
    """Slots 0 and 1 swap their assets in the middle of a window: the executor's per-slot state
    follows the asset (`Policy.remap`); H's and F's remaps gather their per-asset states and zero
    entrants, H's portfolio-wide state is kept."""
    src, be, ep, _ = world
    e = first(ep)
    t_star = 3
    h_star = int(e.key[0]) + t_star
    sl = np.asarray(src.slots).copy()
    sl[h_star:, [0, 1]] = sl[h_star:, [1, 0]]
    src2 = src._replace(slots=jnp.asarray(sl))
    be2 = R.RealBackend(be.rc, src2)
    e2 = first(R.make_market(np.asarray(ep.key[:1, 0]), src2, 168, Need(), block="test", fold=0))

    def hour(pc, mh, k):
        return jnp.ones_like(mh.rem), mh.q, (pc, mh.q)

    def sl_(pc, ms, k):
        return jnp.full_like(ms.rem, 0.2), jnp.zeros_like(ms.rem), pc, None
    remap = lambda pc, src_, new: jnp.where(new, -7.0, pc[src_])  # noqa: E731
    spy = T.Policy(lambda n: jnp.zeros(n), hour, sl_, remap=remap)
    _, ah, _ = jax.jit(lambda x: MR.run_episode(spy, x, jax.random.PRNGKey(0), be2, MR.task_cfg()))(e2)
    carried, q_now = np.asarray(ah[0]), np.asarray(ah[1])
    np.testing.assert_array_equal(carried[t_star, :2], q_now[t_star, :2])  # followed the swap
    assert not np.array_equal(carried[t_star, :2], carried[t_star - 1, :2])
    # the arms' own remaps
    cfg = small_cfg()
    h, f, _ = MA.make_arms(cfg, be.n)
    src_i, new = jnp.asarray([1, 0] + list(range(2, be.n))), jnp.zeros(be.n, bool).at[3].set(True)
    ph = h.policy(h.init(jax.random.PRNGKey(0)), 168, 12, True)
    pc = jax.tree_util.tree_map(lambda x: x + jnp.arange(x.shape[0]).reshape((-1,) + (1,) * (x.ndim - 1))
                                if x.ndim and x.shape[0] == be.n else x + 0.5, ph.init(be.n))
    r = ph.remap(pc, src_i, new)
    np.testing.assert_array_equal(np.asarray(r[1][0]), np.asarray(pc[1][1]))
    assert float(np.abs(np.asarray(r[1][3])).sum()) == 0.0
    np.testing.assert_array_equal(np.asarray(r[0][0]), np.asarray(pc[0][0]))  # portfolio-wide
    pf = f.policy(f.init(jax.random.PRNGKey(0)), 168, 12, True)
    pcf = (jnp.arange(be.n, dtype=jnp.float32)[:, None] * jnp.ones((be.n, 4)), jnp.ones(3))
    rf = pf.remap(pcf, src_i, new)
    np.testing.assert_array_equal(np.asarray(rf[0][0]), np.asarray(pcf[0][1]))
    assert float(np.abs(np.asarray(rf[0][3])).sum()) == 0.0


def test_doubled_costs_are_observed_as_the_simulator_observes_them(world):
    """Under cost_scale 2 the executors observe the doubled half spread (envs_xl doubles the
    parameter its observations read)."""
    _, be, ep, _ = world
    seen = {}

    def hour(pc, mh, k):
        return jnp.ones_like(mh.rem), pc, mh.half_spread
    pol = T.Policy(lambda n: (), hour, lambda pc, ms, k: (jnp.full_like(ms.rem, 0.2), jnp.zeros_like(ms.rem), pc, ms.half_spread))
    for k in (1.0, 2.0):
        _, ah, as_ = jax.jit(lambda x: MR.run_episode(pol, x, jax.random.PRNGKey(0), be,
                                                      MR.cost_scale(MR.task_cfg(), k)))(first(ep))
        seen[k] = (np.asarray(ah), np.asarray(as_))
    np.testing.assert_allclose(seen[2.0][0], 2 * seen[1.0][0])
    np.testing.assert_allclose(seen[2.0][1], 2 * seen[1.0][1])


def test_the_campaign_stops_on_the_cross_fold_rate_check(tmp_path):
    X = RMR()
    with pytest.raises(SystemExit) as e:
        X.main(["--scale", "full", "--out", str(tmp_path / "a")])
    assert "stopped" in str(e.value)
    assert not X.rate_leak(range(9), 0, True)["leaks_across_folds"]
    assert X.rate_leak(range(9), 8, True)["leaks_across_folds"]


def test_merge_rejects_cycle_2_mutations(campaign, tmp_path):
    def drop_directive(d, Cm):
        f = d / "raw" / "controls_f0.pkl"
        r = Cm.load(f)
        for c in r["results"].values():
            for x in c.values():
                x["parents"] = {k: v[:, :6] for k, v in x["parents"].items()}
        Cm.save(r, f)

    def swap_conditions(d, Cm):
        _edit(d, Cm, "eval_F_f0_s0.pkl", lambda r: r["results"].update(
            base=r["results"]["cost2x"], cost2x=r["results"]["base"]))

    def neg_unfilled(d, Cm):
        _edit(d, Cm, "eval_H_f0_s0.pkl", lambda r: r["results"]["base"]["parents"].__setitem__(
            "unfilled", -np.abs(r["results"]["base"]["parents"]["unfilled"])))

    def foreign_seed(d, Cm):
        for f in (d / "raw").glob("fit_H_f0_r*_s1.pkl"):
            _edit(d, Cm, f.name, lambda r: r["ident"].__setitem__("seed", 1_500_000))

    def empty_history(d, Cm):
        for f in (d / "raw").glob("fit_F_f0_r*_s1.pkl"):
            _edit(d, Cm, f.name, lambda r: r.__setitem__("logs", []))

    def stale_data(d, Cm):
        reg = json.loads((d / "raw" / "sources.json").read_text())
        reg["0/test"]["digest"] = "0" * 24
        (d / "raw" / "sources.json").write_text(json.dumps(reg))

    cases = dict(shape=drop_directive, condition=swap_conditions, unfilled=neg_unfilled,
                 seed=foreign_seed, training=empty_history, source=stale_data)
    for key, mutate in cases.items():
        s = _remerge(campaign, tmp_path / key, mutate)
        assert not s["complete"], key
        assert any(key in r for r in s["invalid_reasons"]), (key, s["invalid_reasons"][:5])


def test_flat_record_survives_missing_h_rate_fits(campaign, tmp_path):
    def drop_h_rate(d, Cm):
        next((d / "raw").glob("fit_H_f0_r*_s0.pkl")).unlink()
    s = _remerge(campaign, tmp_path / "noh", drop_h_rate)
    assert not s["complete"] and s["flat_record"]["seeds"] == [0, 1]


def test_gpu_estimate_with_the_measured_rates_and_phases():
    X = RMR()
    b = dict(arms=dict(H=dict(ticks_per_s_total=615.0), F=dict(ticks_per_s_total=393.0)))
    e = X.gpu_estimate(b)["scalings"]["a2_simulator_rates"]
    one = 1e7 / 6987.0 / 3600 + 1e7 / 6501.0 / 3600  # one H and one F fit
    assert e["pod_wall_h"] == pytest.approx((one + 15 * one) * 1.15)  # rate phase + 15 units on the busiest GPU
    assert e["pod_billed_gpu_h"] == pytest.approx(3 * e["pod_wall_h"])
