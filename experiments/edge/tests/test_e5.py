"""Tests of the E5 runner (docs/protocol-real-e5.md section 10).

Every test that runs a book uses a synthetic panel: no strategy return is computed on market data
here. The real-panel tests (skipped when the panels are not built) check the loader and the data
only. The ledger tests (skipped before the run) check the written ledger against the rule's
inputs (risk-free series, USDT/USD, excess = USD return - rf)."""
from __future__ import annotations

import copy
import datetime as dt
import gzip
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import e4
import e5
import run_e5
import riskfree as RF
from envs_carry import data as CD
from envs_carry import env as CE
from test_e4 import FEATS, synth

jax.config.update("jax_platforms", "cpu")

G4 = e4.load_grid()
G5 = e5.load_grid()
BASE = {"id": "base"}
ROOT = Path(__file__).resolve().parents[3]
LEDGER_DIR = ROOT / "results" / "edge" / "e5"


def bks5():
    return e5.books(G5)


def run5(host, meta, block=("2018-01-02", "2018-01-12"), cell=BASE, bks=None, ev=None,
         data_host=None):
    P = e4.Panel(host, meta)
    data = CD.to_device(data_host if data_host is not None else host)
    return P, e5.run_block(P, data, G5, cell, block, bks or bks5(), None, ev or {})


def with_mark_gaps(host, rows, cols, rule):
    """Remove the mark kline at (rows, cols) while the perp traded at the true price, and rebuild
    the env's marks with envs_carry.data.fill_mark(rule)."""
    h = dict(host)
    true = host["p_mark"].astype(np.float64)
    mark = true.copy()
    for c in cols:
        mark[rows, c] = np.nan
    seg = np.zeros(true.shape, np.int32)
    vol = np.ones(true.shape)
    m, hi, lo, src = CD.fill_mark(mark, mark, mark, seg, true, true, true, vol, rule)
    h["p_mark"] = m.astype(np.float32)
    h["p_mark_high"] = hi.astype(np.float32)
    h["p_mark_low"] = lo.astype(np.float32)
    h["p_mark_src"] = src
    return h


# --- grid, books, loader --------------------------------------------------------------------
def test_grid_states_code_constants():
    st = {c["id"]: json.dumps(c) for c in G5["stress"]}
    assert "0.90 on days D0 .. D0+6" in st["usdt_depeg_recover"]
    assert e5.DEPEG_RECOVER == 0.90 and e5.DEPEG_RECOVER_DAYS == 7
    assert "0.95 from D0 to the end of D0's test block" in st["usdt_depeg_loss"]
    assert e5.DEPEG_LOSS == 0.95
    assert "for 24 hours" in st["outage"] and "1.25 x" in st["outage"]
    assert "0.75 x" in st["outage"] and e5.WICK == 0.25 and e5.OUTAGE_HOURS == 24
    assert "excluding the block's first and last day" in st["outage"]
    assert "For 24 hours no perp short may be opened" in st["adl"] and e5.ADL_BLOCK_HOURS == 24
    assert "excluding the block's first and last two days" in st["adl"]
    assert "multiplied by 0.8" in st["exchange_loss"] and e5.EXCHANGE_LOSS == 0.20
    assert "29 February uses 28 February 2022" in st["funding_2022"]
    for c in G5["stress"][2:]:
        assert "excess net SR < 1.0" in c["fragile_if"] and e5.FRAGILE_SR == 1.0
    assert "pit_k=20" in G5["data"]["loader"] and e5.PIT_K == 20
    assert "mark_rule='trade_fill'" in G5["data"]["loader"]
    assert "end_hour=hour_index('2026-07-01')" in G5["data"]["loader"]
    assert e5.CUTOFF == "2026-07-01"
    assert G5["stress"][1]["carry"] == {"cost_scale": 2.0}


def test_books_are_e4_c1_and_controls():
    e4b = {b.sid: b for b in e4.books(G4)}
    d1, xc, xb = bks5()
    for b5, b4 in ((d1, e4b["C1"]), (xc, e4b["X_cash"]), (xb, e4b["X_btc"])):
        assert (b5.kind, b5.rule, b5.schedule, b5.hedged, b5.value_frac) == (
            b4.kind, b4.rule, b4.schedule, b4.hedged, b4.value_frac)
    assert d1.sid == "D1"


def test_prereg_commit_is_the_merge_commit():
    try:
        c = run_e5.prereg_commit()
        parents = run_e5.git("rev-list", "--parents", "-n", "1", c).split()
    except Exception as e:  # shallow clone or no git
        pytest.skip(f"git history unavailable: {e}")
    assert len(parents) == 3, "the preregistration commit must be the merge commit on v2"
    assert c.startswith("b89bc9f")


# --- E5 path equals E4's path when no stress is active ----------------------------------------
@pytest.mark.parametrize("cell", [BASE, {"id": "cost_x2", "carry": {"cost_scale": 2.0}},
                                  {"id": "lev", "carry": {"perp_leverage": 5.0}}])
def test_run_block_equals_e4_without_stress(cell):
    host, meta = synth(seed=12, vol=0.03, funding=2e-3, every=4, spread=5e-4, qv=2e5)
    host["p_mark_high"] = host["p_mark"] * 1.05
    host["p_mark_low"] = host["p_mark"] * 0.95
    host["s_ok"][200:, 1] = False
    host["p_ok"][200:, 1] = False
    P = e4.Panel(host, meta)
    data = CD.to_device(host)
    c4 = dict(cell, carry=cell.get("carry", {}))
    r4 = e4.run_carry_block(P, data, G4, c4, ("2018-01-02", "2018-01-12"), bks5())
    r5 = e5.run_block(P, data, G5, cell, ("2018-01-02", "2018-01-12"), bks5(), None, {})
    for k in e4.HOUR_OUT:
        np.testing.assert_array_equal(r4["hours"][k], r5["hours"][k], err_msg=k)
    assert r4["decisions"] == r5["decisions"]
    np.testing.assert_array_equal(r4["terminal_residual_loss"], r5["terminal_residual_loss"])


# --- E4's tests on the E5 path, with trade_fill marks ----------------------------------------
@pytest.mark.parametrize("rule", ["c1", "btc", "cash"])
def test_weights_ignore_the_future(rule):
    host, meta = synth(seed=3)
    rng = np.random.default_rng(0)
    for h in (30, 100, 200):
        held = rng.uniform(size=4) < 0.5
        w = e4.weights(e4.Panel(host, meta), h, rule, held)
        pert = copy.deepcopy(host)
        pert["feat"][h + 1:] = rng.normal(size=pert["feat"][h + 1:].shape)
        pert["s_ok"][h + 1:] = rng.uniform(size=pert["s_ok"][h + 1:].shape) < 0.5
        pert["p_ok"][h + 1:] = rng.uniform(size=pert["p_ok"][h + 1:].shape) < 0.5
        assert np.array_equal(w, e4.weights(e4.Panel(pert, meta), h, rule, held))


@pytest.mark.parametrize("cell_id", ["base", "outage", "adl", "exchange_loss"])
def test_book_path_ignores_the_future(cell_id):
    host, meta = synth(seed=4, vol=0.02)
    host = with_mark_gaps(host, np.arange(60, 90), [0, 1], "trade_fill")
    ev = {"outage": {"H_star": 50, "frozen": sorted(e5.outage_frozen_decisions(50))},
          "adl": {"H_adl": 70, "adl_block": list(range(70, 94)), "adl_retarget": 94},
          "exchange_loss": {"loss_hour": 71, "loss": 0.2}, "base": {}}[cell_id]
    dh = e5.outage_data(host, [50]) if cell_id == "outage" else None
    _, r1 = run5(host, meta, ev=ev, data_host=dh)
    pert = copy.deepcopy(host)
    cut = e4.hour_index("2018-01-07") + 1
    rng = np.random.default_rng(1)
    pert["feat"][cut:] = rng.normal(size=pert["feat"][cut:].shape)
    for k in ("s_mark", "p_mark", "p_mark_high", "p_mark_low", "s_vwap", "p_vwap"):
        pert[k][cut:] *= 1.5
    pert["p_funding"][cut:] = 0.01
    dh2 = e5.outage_data(pert, [50]) if cell_id == "outage" else None
    _, r2 = run5(pert, meta, ev=ev, data_host=dh2)
    nh = 24 * 5
    assert np.allclose(r1["hours"]["nav"][:nh], r2["hours"]["nav"][:nh])
    for sid in r1["decisions"]:
        assert [d for d in r1["decisions"][sid] if d["day"] < 5] == \
            [d for d in r2["decisions"][sid] if d["day"] < 5]


@pytest.mark.parametrize("cell_id", ["base", "outage", "adl", "exchange_loss", "lev"])
def test_accounting_identity_every_hour(cell_id):
    host, meta = synth(seed=5, vol=0.03, funding=2e-3, every=4, spread=5e-4, qv=2e5)
    host["p_mark_high"] = host["p_mark"] * 1.08
    host["p_mark_low"] = host["p_mark"] * 0.92
    host = with_mark_gaps(host, np.arange(100, 124), [0, 1], "trade_fill")
    host["p_mark_high"] = np.maximum(host["p_mark_high"], host["p_mark"] * 1.08)
    host["p_mark_low"] = np.minimum(host["p_mark_low"], host["p_mark"] * 0.92)
    host["s_exit"][200, 1] = True
    host["s_ok"][190:, 1] = False
    host["p_ok"][190:, 1] = False
    cell, ev, dh = BASE, {}, None
    if cell_id == "outage":
        ev = {"frozen": sorted(e5.outage_frozen_decisions(120))}
        dh = e5.outage_data(host, [120])
    elif cell_id == "adl":
        ev = {"H_adl": 80, "adl_block": list(range(80, 104)), "adl_retarget": 104}
    elif cell_id == "exchange_loss":
        ev = {"loss_hour": 95, "loss": 0.2}
    elif cell_id == "lev":
        cell = {"id": "lev", "carry": {"perp_leverage": 10.0, "maint_margin": 0.05}}
    _, res = run5(host, meta, cell=cell, ev=ev, data_host=dh)
    H = res["hours"]
    scale = np.maximum(np.abs(H["nav"]), 1.0)
    assert np.max(np.abs(H["recon"]) / scale) < 2e-5
    comp = (H["pnl_spot"] + H["pnl_perp"] + H["funding"] - H["cost_spot"] - H["cost_perp"]
            - H["liq_fee"] + H["insurance"] - H["writeoff_loss"])
    prev = np.concatenate([res["v0"][None, :], H["nav"][:-1]], 0)
    jump = H["nav"] - prev - comp
    if cell_id == "exchange_loss":
        t = 95 - (e4.hour_index("2018-01-02") - 1)
        # the only hour whose NAV change is not P&L is the loss itself (20% of the pre-loss NAV)
        assert np.allclose(jump[t], -0.2 * prev[t], rtol=1e-4)
        jump[t] = 0.0
    assert np.allclose(jump, 0.0, atol=2e-5 * res["v0"].max())
    if cell_id == "lev":
        assert H["liquidated"].sum() > 0
    for bi in range(len(res["books"])):
        ds = e5.daily_series(res, bi)
        assert np.allclose(np.cumprod(1 + ds["net"]) * res["v0"][bi], ds["nav"])


@pytest.mark.parametrize("move", [0.5, -0.5])
def test_hedged_book_is_delta_neutral_through_a_mark_gap_with_trade_fill(move):
    """A 24-hour mark gap during a price move: trade_fill values the short at the trade close and
    the hedged book stays flat; the legacy carry (ffill) shows the stale-mark swing of E4."""
    host, meta = synth(seed=7, vol=0.0, funding=0.0, spread=0.0)
    T = host["s_mark"].shape[0]
    path = np.ones(T)
    path[100:200] = np.linspace(1, 1 + move, 100)
    path[200:] = 1 + move
    for k in ("s_mark", "s_vwap", "p_mark", "p_mark_high", "p_mark_low", "p_vwap"):
        host[k] = (host[k] * path[:, None]).astype(np.float32)
    gap = np.arange(120, 144)
    out = {}
    for rule in ("trade_fill", "ffill"):
        h = with_mark_gaps(host, gap, [0, 1], rule)
        _, res = run5(h, meta, bks=[bks5()[0]])
        nav = res["hours"]["nav"][:, 0]
        out[rule] = np.max(np.abs(nav / nav[0] - 1))
        if rule == "trade_fill":
            assert np.max(res["hours"]["delta_abs"][:, 0] / nav) < 2e-3
            assert res["hours"]["liquidated"].sum() == 0
            assert res["mark_src_used"]["D1"]["trade_close"] == 2 * len(gap)
    assert out["trade_fill"] < 0.01
    assert out["ffill"] > 0.02


def test_liquidation_at_high_leverage_not_at_one():
    host, meta = synth(T=24 * 12, N=2, seed=8, vol=0.0, funding=0.0, spread=0.0)
    hs = e4.hour_index("2018-01-05") + 5
    host["p_mark_high"][hs] = host["p_mark"][hs] * 1.4
    _, r1 = run5(host, meta, bks=[bks5()[0]])
    assert r1["hours"]["liquidated"].sum() == 0
    _, r5 = run5(host, meta, bks=[bks5()[0]], cell={"id": "l5", "carry": {"perp_leverage": 5.0}})
    t = hs - (e4.hour_index("2018-01-02") - 1) - 1
    assert r5["hours"]["liquidated"][t, 0] >= 1 and r5["hours"]["spot_expo"][t, 0] > 0


def test_dead_contract_and_delisting():
    host, meta = synth(T=24 * 12, N=2, seed=9, vol=0.0, funding=1e-4, spread=0.0)
    hp = e4.hour_index("2018-01-05") + 3
    host["p_ok"][hp:, 1] = False
    host["p_exit"][hp + 1, 1] = True
    _, res = run5(host, meta, bks=[bks5()[0]])
    t = hp - (e4.hour_index("2018-01-02") - 1)
    H = res["hours"]
    assert H["spot_expo"][t + 2, 0] <= 0.5 * H["spot_expo"][t - 2, 0] * (1 + 1e-6)
    assert H["perp_expo"][t + 2, 0] <= 0.5 * H["perp_expo"][t - 2, 0] * (1 + 1e-6)
    host2, meta2 = synth(T=24 * 12, N=2, seed=9, vol=0.0, funding=1e-4, spread=0.0)
    he = e4.hour_index("2018-01-05") + 3
    host2["s_exit"][he, 0] = True
    _, r2 = run5(host2, meta2, bks=[bks5()[0]])
    t2 = he - (e4.hour_index("2018-01-02") - 1) - 1
    assert r2["hours"]["writeoff_loss"][t2, 0] > 0


def test_hold_band_and_working_window():
    host, meta = synth(T=24 * 12, N=2, seed=11, vol=0.0, funding=0.0, spread=0.0)
    _, res = run5(host, meta, bks=[bks5()[0]])
    tr = res["hours"]["traded"][:, 0]
    nz = np.nonzero(tr > 0)[0]
    assert nz.min() == 0 and nz[nz < 24 * 9].max() < 4
    assert 0.40 < e5.daily_series(res, 0)["spot_expo"][1] < 0.48


# --- stress transforms (synthetic paths) -------------------------------------------------------
def test_depeg_multiplies_usd_nav_on_exactly_the_stated_days():
    d0 = dt.date(2022, 6, 28)
    blocks = [("2022-01-01", "2022-07-01"), ("2022-07-01", "2023-01-01")]
    b0 = [dt.date(2022, 1, 1) + dt.timedelta(days=i) for i in range(181)]
    b1 = [dt.date(2022, 7, 1) + dt.timedelta(days=i) for i in range(184)]
    f0 = dt.date(2022, 1, 1)
    # recover: one 7-day episode on the calendar, spanning the block boundary
    u0, p0 = e5.usdt_usd("usdt_depeg_recover", b0, b0[0], d0, f0)
    u1, p1 = e5.usdt_usd("usdt_depeg_recover", b1, b1[0], d0, f0)
    days = b0 + b1
    u = np.concatenate([u0, u1])
    on = [d0 + dt.timedelta(days=i) for i in range(7)]
    assert [d for d, x in zip(days, u) if x != 1.0] == on and set(u[u != 1.0]) == {0.90}
    assert p0 == 1.0 and p1 == 0.90
    nav = np.full(181, 1e6)
    r0 = e5.usd_returns(nav, 1e6, u0, p0)
    r1 = e5.usd_returns(np.full(184, 1e6), 1e6, u1, p1)
    r = np.concatenate([r0, r1])
    nz = {days[i]: round(float(x), 6) for i, x in enumerate(r) if abs(x) > 1e-12}
    assert nz == {d0: -0.1, d0 + dt.timedelta(days=7): round(1 / 0.9 - 1, 6)}
    # loss: 0.95 from D0 to the end of D0's block, par in every other block
    l0, q0 = e5.usdt_usd("usdt_depeg_loss", b0, b0[0], d0, f0)
    l1, q1 = e5.usdt_usd("usdt_depeg_loss", b1, b1[0], d0, f0)
    assert [d for d, x in zip(b0, l0) if x != 1.0] == [d0, d0 + dt.timedelta(1),
                                                       d0 + dt.timedelta(2)]
    assert set(l0[l0 != 1.0]) == {0.95} and (l1 == 1.0).all() and q0 == q1 == 1.0
    rl = e5.usd_returns(nav, 1e6, l0, q0)
    assert np.isclose(rl[b0.index(d0)], -0.05) and np.isclose(np.prod(1 + rl), 0.95)
    # other cells: par
    ub, pb = e5.usdt_usd("base", b0, b0[0], d0, f0)
    assert (ub == 1.0).all() and pb == 1.0
    assert e5.block_of_day(d0, blocks) == 0


def _hour_once(frozen, W=150.0, qp=-1.0, qs=1.0, pool=50.0):
    """One hour of make_hour for one book and one asset, held hedged with excess wallet."""
    host, meta = synth(T=60, N=1, seed=0, vol=0.0, funding=0.0, spread=0.0)
    cfg = e4.carry_config(G5, {})
    data = CD.to_device(host)
    hour = e5.make_hour(cfg, data)
    frozen = bool(frozen)
    st = e4.init_state(1, 1, 10, 40)
    st = st._replace(qs=jnp.full((1, 1), qs, jnp.float32), W=jnp.full((1, 1), W, jnp.float32),
                     qp=jnp.full((1, 1), qp, jnp.float32))
    z = jnp.zeros((1, 1), bool)
    return hour(st, jnp.asarray([pool], jnp.float32), z, jnp.zeros((1, 1), jnp.float32),
                jnp.zeros((1, 1), jnp.float32), frozen), host


def test_frozen_hour_arithmetic_equals_e4_when_not_frozen():
    host, meta = synth(T=60, N=2, seed=2, vol=0.02, funding=1e-3, every=4, spread=5e-4)
    cfg = e4.carry_config(G5, {})
    data = CD.to_device(host)
    st = e4.init_state(2, 3, 10, 40)
    st = st._replace(qs=jnp.asarray([[1., 2.], [0., 1.], [3., 0.]], jnp.float32),
                     W=jnp.asarray([[90., 250.], [0., 80.], [400., 0.]], jnp.float32),
                     qp=jnp.asarray([[-1., -2.], [0., -1.], [-3., 0.]], jnp.float32))
    pool = jnp.asarray([500., 300., 50.], jnp.float32)
    trade = jnp.asarray([[True, False], [False, True], [True, True]])
    us = jnp.asarray([[2., 2.], [0., 0.], [1., 0.]], jnp.float32)
    a = e4.make_hour(cfg, data)(st, pool, trade, us, -us)
    b = e5.make_frozen_hour(cfg, data)(st, pool, trade, us, -us, jnp.asarray(False))
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=2e-6, atol=1e-3)


def test_outage_hour_freezes_topups_transfers_and_sweeps():
    (ns, pool, out), host = _hour_once(False)
    M = float(host["p_mark"][11, 0])
    assert float(ns.W[0, 0]) == pytest.approx(M)              # excess released and swept
    assert float(pool[0]) == pytest.approx(50.0 + 150.0 - M)
    (ns, pool, out), _ = _hour_once(True)
    assert float(ns.W[0, 0]) == pytest.approx(150.0)          # nothing released
    assert float(pool[0]) == pytest.approx(50.0)              # nothing swept
    # NAV = pool + spot + wallet (the wallet is marked to market): unchanged by the freeze
    assert float(out["nav"][0]) == pytest.approx(50.0 + 150.0 + float(host["s_mark"][11, 0]))
    # a deficit is not topped up in a frozen hour
    (ns, pool, out), _ = _hour_once(True, W=20.0)
    assert float(pool[0]) == pytest.approx(50.0) and float(out["topups"][0]) == 0.0
    (ns, pool, out), _ = _hour_once(False, W=20.0)
    assert float(out["topups"][0]) == 1.0


def test_outage_freezes_fills_for_exactly_24_hours_and_widens_marks():
    host, meta = synth(T=24 * 17, N=2, seed=13, vol=0.01, funding=1e-4, spread=1e-4)
    blk = ("2018-01-02", "2018-01-16")
    h_dec = e4.hour_index("2018-01-09") - 1          # weekly decision of block day 7
    hs = h_dec - 3
    dh = e5.outage_data(host, [hs])
    rows = e5.outage_rows(hs)
    assert list(rows) == list(range(hs, hs + 24))
    pre = host["p_mark"][hs - 1].astype(np.float64)
    assert (dh["p_mark_high"][rows] >= (1.25 * pre - 1e-3)).all()
    assert (dh["p_mark_low"][rows] <= (0.75 * pre + 1e-3)).all()
    assert np.isnan(dh["s_vwap"][rows]).all() and np.isnan(dh["p_vwap"][rows]).all()
    np.testing.assert_array_equal(dh["p_mark_high"][hs + 24:], host["p_mark_high"][hs + 24:])
    np.testing.assert_array_equal(dh["p_funding"], host["p_funding"])
    ev = {"frozen": sorted(e5.outage_frozen_decisions(hs))}
    assert ev["frozen"] == list(range(hs - 1, hs + 23))
    # the book is mid-rebalance at the outage: force trading need by a price drift
    _, res = run5(host, meta, block=blk, ev=ev, data_host=dh)
    _, ref = run5(host, meta, block=blk)
    h0 = e4.hour_index(blk[0]) - 1
    t = np.arange(len(res["hours"]["nav"])) + h0       # decision hour of each output row
    fz = (t >= hs - 1) & (t <= hs + 22)
    assert fz.sum() == 24 and res["log"]["frozen_hours"] == 24
    assert (res["hours"]["traded"][fz] == 0).all() and (res["hours"]["topups"][fz] == 0).all()
    assert res["hours"]["funding"][fz].sum() != 0                 # funding still accrues
    assert all(d["hour"] != h_dec for d in res["decisions"]["D1"])
    assert any(d["hour"] == h_dec for d in ref["decisions"]["D1"])
    assert {x["hour"] for x in res["log"]["skipped_decisions"] if x["book"] == "D1"} == {h_dec}
    # liquidation is checked against the widened marks: at leverage 5 the +25% wick liquidates
    _, r5 = run5(host, meta, block=blk, ev=ev, data_host=dh,
                 cell={"id": "l5", "carry": {"perp_leverage": 5.0}})
    assert r5["hours"]["liquidated"][fz, 0].sum() >= 1
    assert r5["hours"]["liquidated"][~fz, 0].sum() == 0


def test_adl_closes_shorts_without_cost_and_blocks_reentry_for_24_hours():
    host, meta = synth(T=24 * 17, N=2, seed=14, vol=0.01, funding=1e-4, spread=1e-4)
    blk = ("2018-01-02", "2018-01-16")
    h0 = e4.hour_index(blk[0]) - 1
    ha = h0 + 24 * 4 + 10
    ev = {"H_adl": ha, "adl_block": list(range(ha, ha + 24)), "adl_retarget": ha + 24}
    _, res = run5(host, meta, block=blk, ev=ev)
    _, ref = run5(host, meta, block=blk)
    H, R = res["hours"], ref["hours"]
    t = ha - h0 - 1                                   # output row of the hour closing at ha
    np.testing.assert_allclose(H["nav"][: t + 1], R["nav"][: t + 1], rtol=0, atol=1e-6)
    # closed at the close of ha (rows report the close before the ADL): no short from row t + 1
    assert H["perp_expo"][t + 1, 0] == 0 and R["perp_expo"][t + 1, 0] > 0
    assert H["spot_expo"][t + 1, 0] == pytest.approx(R["spot_expo"][t + 1, 0], rel=1e-3)
    assert [x["name"] for x in res["log"]["adl"] if x["book"] == "D1"] == ["BTCUSDT", "ETHUSDT"]
    blocked = slice(t + 1, t + 25)                     # decisions at ha .. ha + 23
    assert (H["traded"][blocked, 0] == 0).all() and (H["perp_expo"][blocked, 0] == 0).all()
    assert (H["cost_perp"][blocked, 0] == 0).all()
    re = [d for d in res["decisions"]["D1"] if d.get("adl_retarget")]
    assert len(re) == 1 and re[0]["hour"] == ha + 24
    assert H["traded"][t + 25, 0] > 0 and H["perp_expo"][t + 30, 0] > 0
    assert H["cost_perp"][t + 25: t + 29, 0].sum() > 0        # the re-hedge pays costs
    # the unhedged control is untouched by ADL
    np.testing.assert_allclose(H["nav"][:, 2], R["nav"][:, 2], rtol=1e-6)


def test_exchange_loss_scales_every_balance_by_08_at_d0():
    host, meta = synth(T=24 * 17, N=2, seed=15, vol=0.0, funding=0.0, spread=0.0)
    blk = ("2018-01-02", "2018-01-16")
    d0 = dt.date(2018, 1, 6)
    ev = e5.events_for("exchange_loss", e4.Panel(host, meta), blk, d0)
    assert ev["loss_hour"] == e4.hour_index("2018-01-06") - 1 and ev["loss"] == 0.2
    _, res = run5(host, meta, block=blk, ev=ev)
    _, ref = run5(host, meta, block=blk)
    h0 = e4.hour_index(blk[0]) - 1
    t = ev["loss_hour"] - h0                          # first hour of D0
    for bi in range(3):
        assert res["hours"]["nav"][t, bi] == pytest.approx(0.8 * ref["hours"]["nav"][t, bi],
                                                           rel=1e-5)
        for k in ("spot_expo", "perp_expo"):
            assert res["hours"][k][t, bi] == pytest.approx(0.8 * ref["hours"][k][t, bi],
                                                           rel=1e-5, abs=1e-3)
    np.testing.assert_array_equal(res["hours"]["nav"][:t], ref["hours"]["nav"][:t])
    ds = e5.daily_series(res, 0)
    assert ds["net"][4] == pytest.approx(-0.2, abs=1e-4)      # D0 = block day 4
    # outside its block the loss does nothing
    assert e5.events_for("exchange_loss", e4.Panel(host, meta), blk, dt.date(2019, 1, 1)) == {}
    # L*: (1 - L*) prod(1 + r) = prod(1 + rf)
    r, rf = np.full(10, 0.002), np.full(10, 0.001)
    ls = e5.l_star(r, rf)
    assert (1 - ls) * np.prod(1 + r) == pytest.approx(np.prod(1 + rf))
    assert e5.cumulative_excess(r, rf) > 0 and e5.cumulative_excess(rf, r) < 0


def test_funding_replay_maps_day_of_year_and_hour_including_29_february():
    assert e5.map_to_2022(e4.hour_index("2024-02-29") + 16) == e4.hour_index("2022-02-28") + 16
    assert e5.map_to_2022(e4.hour_index("2023-07-15") + 8) == e4.hour_index("2022-07-15") + 8
    assert e5.map_to_2022(e4.hour_index("2022-03-01")) == e4.hour_index("2022-03-01")
    T = e4.hour_index("2024-03-02")
    cols = ["BTCUSDT", "ETHUSDT", "AAAUSDT"]
    fr = np.zeros((T, 3), np.float32)
    ev = np.zeros((T, 3), bool)
    ev[7::8] = True                                    # funding at the close of 7:00, 15:00, 23:00
    fr[ev] = (np.arange(ev.sum()) % 97 + 1) * 1e-6
    a22 = e4.hour_index("2022-01-01")
    gap = e4.hour_index("2022-05-10") + 15
    ev[gap, 0] = False                                 # one 2022 event missing for BTC
    fr[gap, 0] = 0.0
    host = {"p_funding": fr, "p_event": ev, "p_seg": np.zeros((T, 3), np.int32)}
    out, counts = e5.funding_2022_data(host, cols, a22, T)
    f = out["p_funding"]
    h = e4.hour_index("2024-02-29") + 15
    assert f[h, 0] == fr[e4.hour_index("2022-02-28") + 15, 0]
    h = e4.hour_index("2023-10-03") + 23
    assert f[h, 1] == fr[e4.hour_index("2022-10-03") + 23, 1]
    assert f[e4.hour_index("2023-05-10") + 15, 0] == 0.0       # no 2022 counterpart: pays 0
    assert f[e4.hour_index("2023-05-10") + 15, 1] == fr[gap, 1]
    np.testing.assert_array_equal(f[a22:e4.hour_index("2023-01-01"), :2][ev[a22:e4.hour_index(
        "2023-01-01"), :2]], fr[a22:e4.hour_index("2023-01-01"), :2][ev[a22:e4.hour_index(
            "2023-01-01"), :2]])                                 # 2022 maps to itself
    np.testing.assert_array_equal(f[:, 2], fr[:, 2])          # other names unchanged
    np.testing.assert_array_equal(f[:a22], fr[:a22])          # outside the test rows unchanged
    assert counts["BTCUSDT"]["no_2022_counterpart"] == 1       # 2023-05-10 15:00 only
    assert counts["ETHUSDT"]["no_2022_counterpart"] == 0
    assert np.count_nonzero(f[~ev]) == 0                       # only event hours pay


# --- event dates: BTC prices of their own block only -------------------------------------------
def _long_panel(seed=0):
    T = e4.hour_index("2026-07-01")
    rng = np.random.default_rng(seed)
    N = 3
    S = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.003, (T, N)), 0))
    host = {"s_mark": S.astype(np.float32), "p_mark": (S * 1.0001).astype(np.float32),
            "s_ok": np.ones((T, N), bool), "p_ok": np.ones((T, N), bool),
            "known": np.ones((T, N), bool), "feat": np.zeros((T, N, 1), np.float32)}
    meta = {"columns": ["ETHUSDT", "BTCUSDT", "AAAUSDT"], "features": ["x"]}
    return host, meta


def test_event_dates_use_only_btc_prices_of_their_own_block():
    host, meta = _long_panel()
    i = 1
    blk = ("2023-01-01", "2023-07-01")
    a, b = e4.hour_index(blk[0]), e4.hour_index(blk[1])
    # designed events inside the block
    d = dt.date(2024, 3, 5)
    r = e5.day_close_row(d)
    host["s_mark"][r:, i] *= 0.7                                 # the largest daily fall
    hs = a + 24 * 50 + 7
    host["p_mark"][hs:, i] *= 1.2                                # the largest hourly change
    ha = a + 24 * 90 + 3
    host["p_mark"][ha, i] *= 0.85                                # one-hour dip: 24 h fall at ha
    # larger moves on the excluded first and last days, and before 2022, must not count
    host["p_mark"][a + 5:, i] *= 1.5
    host["p_mark"][b - 3:, i] *= 0.5
    host["s_mark"][e5.day_close_row(dt.date(2021, 5, 19)):, i] *= 0.4
    P = e4.Panel(host, meta)
    assert e5.d0_day(P)[0] == d
    assert e5.h_star(P, blk)[0] == hs
    assert e5.h_adl(P, blk)[0] == ha
    # other names, eligibility and everything outside the block do not move H* or H_adl
    pert = copy.deepcopy(host)
    rng = np.random.default_rng(3)
    for c in (0, 2):
        pert["s_mark"][:, c] *= np.exp(rng.normal(0, 0.2, pert["s_mark"].shape[0]))
        pert["p_mark"][:, c] *= np.exp(rng.normal(0, 0.2, pert["p_mark"].shape[0]))
    pert["p_mark"][:a, i] *= np.exp(rng.normal(0, 0.3, a))
    pert["p_mark"][b:, i] *= np.exp(rng.normal(0, 0.3, pert["p_mark"].shape[0] - b))
    pert["s_ok"][:] = False
    P2 = e4.Panel(pert, meta)
    assert e5.h_star(P2, blk) == e5.h_star(P, blk)
    assert e5.h_adl(P2, blk) == e5.h_adl(P, blk)
    assert e5.d0_day(P2)[0] == d          # D0 reads only the BTC spot close
    # D0 reads only days 2022-01-01 .. 2026-06-30 (and the close before the first)
    pert2 = copy.deepcopy(host)
    pert2["s_mark"][: e5.day_close_row(dt.date(2021, 12, 31)), i] *= 0.1
    assert e5.d0_day(e4.Panel(pert2, meta))[0] == d


def test_events_for_routes_the_rules():
    host, meta = _long_panel(1)
    P = e4.Panel(host, meta)
    blk = ("2024-01-01", "2024-07-01")
    ev = e5.events_for("outage", P, blk, dt.date(2024, 3, 1))
    assert ev["H_star"] == e5.h_star(P, blk)[0]
    assert ev["frozen"] == list(range(ev["H_star"] - 1, ev["H_star"] + 23))
    ev = e5.events_for("adl", P, blk, dt.date(2024, 3, 1))
    assert ev["adl_block"] == list(range(ev["H_adl"], ev["H_adl"] + 24))
    assert ev["adl_retarget"] == ev["H_adl"] + 24
    for c in ("base", "cost_x2", "usdt_depeg_recover", "usdt_depeg_loss", "funding_2022"):
        assert e5.events_for(c, P, blk, dt.date(2024, 3, 1)) == {}


def test_stress_params_record_every_cell():
    """Ledger metadata for every cell (attempt 1 of the run failed here: D0 given twice)."""
    host, meta = _long_panel(2)
    P = e4.Panel(host, meta)
    blk = ("2022-01-01", "2022-07-01")
    d0 = dt.date(2022, 3, 1)
    for c in G5["stress"]:
        ev = e5.events_for(c["id"], P, blk, d0)
        sp = run_e5.stress_params({"id": c["id"]}, d0, ev)
        assert sp["D0"] == "2022-03-01" and sp["id"] == c["id"]
        assert "frozen" not in sp and "adl_block" not in sp
        json.dumps(sp)


# --- risk-free --------------------------------------------------------------------------------
def test_riskfree_series_used_equals_daily_returns_on_the_block_days():
    rates = RF.load()
    sp = json.loads((ROOT / "experiments" / "data" / "splits.json").read_text())
    n = 0
    for f in sp["folds"]:
        block = tuple(f["test"])
        days = run_e5.block_days(block)
        rf, rate, rdate = run_e5.riskfree_block(block, rates)
        assert rf == RF.daily_returns(days, rates)
        for d, x, rd in zip(days, rate, rdate):
            assert dt.date.fromisoformat(rd) <= d - dt.timedelta(days=2)
            assert x / 100 / 365 == pytest.approx(rf[days.index(d)])
        n += len(days)
    assert n == 1642


# --- real panel: loader and data only (no book is run) ---------------------------------------
@pytest.fixture(scope="module")
def real():
    try:
        return e5.load_panel()
    except (FileNotFoundError, OSError):
        pytest.skip("panel not built")


def test_real_loader_is_the_preregistered_one(real):
    host, meta = real
    t_cut = e4.hour_index("2026-07-01")
    assert meta["mark_rule"] == "trade_fill" and meta["n_hours_loaded"] == t_cut
    assert meta["pit_k"] == 20 and meta["eligibility"] == "pit20"
    for k in e4.TIME_KEYS:
        if k in host:
            assert host[k].shape[0] == t_cut, k
    P = e4.Panel(host, meta)
    btc = P.cols.index("BTCUSDT")
    # the four whole BTC days of E4's amendment A1 are filled from trades (flag 1)
    for d in ("2022-07-31", "2022-10-02", "2023-02-24", "2026-06-29"):
        rows = np.arange(e4.hour_index(d), e4.hour_index(d) + 24)
        assert (host["p_mark_src"][rows, btc] == CD.MARK_SRC["trade_close"]).all(), d


def test_real_funding_publication_lag(real):
    host, meta = real
    P = e4.Panel(host, meta)
    fi = P.fi["funding_sum_24h"]
    rng = np.random.default_rng(0)
    btc = P.cols.index("BTCUSDT")
    checked = 0
    for h in rng.integers(e4.hour_index("2022-01-01"), host["feat"].shape[0] - 1, 300):
        x = host["feat"][h, btc, fi]
        if not np.isfinite(x) or (host["p_seg"][h - 30: h + 1, btc] != host["p_seg"][h, btc]).any():
            continue
        assert x == pytest.approx(host["p_funding"][h - 23: h, btc].astype(np.float64).sum(),
                                  abs=1e-7)
        checked += 1
    assert checked > 100


# --- the written ledger (after the run) ------------------------------------------------------
@pytest.fixture(scope="module")
def ledger():
    p = LEDGER_DIR / "ledger.jsonl.gz"
    q = LEDGER_DIR / "ledger.jsonl"
    if p.exists():
        text = gzip.open(p, "rt").read()
    elif q.exists():
        text = q.read_text()
    else:
        pytest.skip("E5 not run yet")
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def test_ledger_rows_and_commits(ledger):
    runs = [r for r in ledger if r["type"] == "run"]
    ctx = [r for r in ledger if r["type"] == "context"]
    assert len(ctx) == 9 and len(runs) == 3 * 9 * len(G5["stress"])
    assert all(r["status"] == "ok" for r in runs)
    assert {r["prereg_commit"] for r in ledger} == {run_e5.prereg_commit()}
    assert {r["runner_dirty"] for r in runs} == {False}
    assert {r["mark_rule"] for r in runs} == {"trade_fill"}


def test_ledger_excess_is_usd_return_minus_the_riskfree(ledger):
    rates = RF.load()
    for r in ledger:
        if r["type"] != "run":
            continue
        d = r["daily"]
        rf = run_e5.riskfree_block(tuple(r["block"]), rates)[0]
        assert np.allclose(d["rf"], rf, rtol=1e-8, atol=0)
        ex = np.array(d["net_usd"]) - np.array(rf)
        assert np.allclose(d["excess"], ex, rtol=1e-6, atol=1e-12)
        u = np.array(d["usdt_usd"])
        if r["cell"] in ("usdt_depeg_recover", "usdt_depeg_loss"):
            assert set(np.round(u, 6)) <= {1.0, 0.9, 0.95}
        else:
            assert (u == 1.0).all() and np.allclose(d["net_usd"], d["net"], rtol=1e-8, atol=0)
