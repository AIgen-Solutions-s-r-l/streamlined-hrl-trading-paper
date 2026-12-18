"""Tests of the E4 carry books (docs/protocol-real-e4.md section 9). Synthetic panels unless
marked; the real-panel tests skip when the data are not built."""
from __future__ import annotations

import copy
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import e4
from envs_carry import data as CD

jax.config.update("jax_platforms", "cpu")

FEATS = ["funding_sum_7d", "funding_sum_24h", "basis_mean_24h", "perp_adv_30d", "regime_trend"]
GRID = e4.load_grid()
BASE = {"id": "base", "carry": {}}


def synth(T=24 * 16, N=4, seed=0, vol=0.01, funding=1e-4, every=8, qv=1e9, spread=1e-4,
          f7=None):
    rng = np.random.default_rng(seed)
    S = 100.0 * np.exp(np.cumsum(rng.normal(0, vol, (T, N)), 0))
    fr = np.zeros((T, N))
    fr[every - 1::every] = funding
    ev = np.zeros((T, N), bool)
    ev[every - 1::every] = True
    feat = np.zeros((T, N, len(FEATS)), np.float32)
    feat[..., 0] = (rng.uniform(0.0, 0.4, (T, N)) * 7 / 365) if f7 is None else f7 * 7 / 365
    feat[..., 1] = rng.uniform(0.0, 1e-3, (T, N))
    feat[..., 2] = rng.uniform(0.0, 0.002, (T, N))
    feat[..., 3] = 1e9
    host = {
        "feat": feat,
        "s_mark": S.astype(np.float32), "s_vwap": S.astype(np.float32),
        "s_qv": np.full((T, N), qv, np.float32), "s_exit": np.zeros((T, N), bool),
        "s_ok": np.ones((T, N), bool), "s_adv": np.full((T, N), qv * 24, np.float32),
        "sigma": np.full((T, N), 0.03, np.float32),
        "p_mark": S.astype(np.float32), "p_mark_high": S.astype(np.float32),
        "p_mark_low": S.astype(np.float32), "p_vwap": S.astype(np.float32),
        "p_qv": np.full((T, N), qv, np.float32), "p_adv": np.full((T, N), qv * 24, np.float32),
        "p_funding": fr.astype(np.float32), "p_exit": np.zeros((T, N), bool),
        "p_ok": np.ones((T, N), bool), "known": np.ones((T, N), bool),
        "half_spread": np.full(N, spread, np.float32),
        "p_event": ev, "p_seg": np.zeros((T, N), np.int32),
    }
    cols = ["BTCUSDT", "ETHUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"][:N]
    meta = {"columns": cols, "features": FEATS}
    return host, meta


def run(host, meta, block=("2018-01-02", "2018-01-12"), cell=BASE, bks=None):
    P = e4.Panel(host, meta)
    data = CD.to_device(host)
    return P, e4.run_carry_block(P, data, GRID, cell, block, bks)


def book(sid):
    return [b for b in e4.books(GRID) if b.sid == sid]


# --- grid text states the constants used in code -----------------------------------------------
def test_grid_states_code_constants():
    g = json.dumps(GRID)
    p = GRID["portfolio"]
    assert p["deployable_fraction"] == e4.DEPLOY and p["no_trade_band"] == e4.BAND
    assert p["margin_trigger"] == e4.MARGIN_TRIGGER and p["working_window_hours"] == e4.WINDOW
    t = {x["id"]: x["rule"] for x in GRID["trials"]}
    assert "f7_ann > 0.10" in t["C2"] and "N = 10" in t["C2"] and "w = 0.10" in t["C2"]
    assert "f7_ann >= 0.05" in t["C3"] and "f7_ann > 0.15" in t["C3"]
    assert "0 <= basis <= 0.01" in t["C4"]
    assert "25,000,000" in t["C5"] and "0.005 x perp_adv" in t["C5"]
    assert "minus 10%" in p["terminal_residual"]
    assert GRID["statistics"]["threshold_value"] == 2.7912 and '"K": 16' in g


# --- look-ahead -----------------------------------------------------------------------------
@pytest.mark.parametrize("rule", ["c1", "c2", "c3", "c4", "c5", "spot_ew", "hedged_ew", "btc"])
def test_weights_ignore_the_future(rule):
    host, meta = synth(seed=3)
    P = e4.Panel(host, meta)
    rng = np.random.default_rng(0)
    for h in (30, 100, 200):
        held = rng.uniform(size=P.N) < 0.5
        w = e4.weights(P, h, rule, held)
        cut = e4.Panel(e4.truncate(host, h + 1), meta)
        assert np.array_equal(w, e4.weights(cut, h, rule, held))
        pert = copy.deepcopy(host)
        pert["feat"][h + 1:] = rng.normal(size=pert["feat"][h + 1:].shape)
        pert["s_ok"][h + 1:] = rng.uniform(size=pert["s_ok"][h + 1:].shape) < 0.5
        assert np.array_equal(w, e4.weights(e4.Panel(pert, meta), h, rule, held))


def test_book_path_ignores_the_future():
    """Decisions and NAV up to day 5 are unchanged when everything after day 5 is perturbed."""
    host, meta = synth(seed=4, vol=0.02)
    _, r1 = run(host, meta)
    pert = copy.deepcopy(host)
    cut = e4.hour_index("2018-01-07") + 1   # rows after the close of day-5's last hour (+fill)
    rng = np.random.default_rng(1)
    pert["feat"][cut:] = rng.normal(size=pert["feat"][cut:].shape)
    pert["s_mark"][cut:] *= 1.5
    pert["p_mark"][cut:] *= 1.5
    pert["p_funding"][cut:] = 0.01
    _, r2 = run(pert, meta)
    nh = 24 * 5
    assert np.allclose(r1["hours"]["nav"][:nh], r2["hours"]["nav"][:nh])
    for sid in r1["decisions"]:
        d1 = [d for d in r1["decisions"][sid] if d["day"] < 5]
        d2 = [d for d in r2["decisions"][sid] if d["day"] < 5]
        assert d1 == d2


# --- accounting -----------------------------------------------------------------------------
def test_accounting_identity_every_hour_with_costs_funding_liquidation_and_exits():
    host, meta = synth(seed=5, vol=0.03, funding=2e-3, every=4, spread=5e-4, qv=2e5)
    host["p_mark_high"] = host["p_mark"] * 1.08
    host["p_mark_low"] = host["p_mark"] * 0.92
    host["s_exit"][200, 2] = True
    host["s_ok"][190:, 2] = False
    host["p_ok"][190:, 2] = False
    host["p_exit"][150, 3] = True
    host["p_ok"][145:, 3] = False
    for cell in (BASE, {"id": "lev", "carry": {"perp_leverage": 10.0, "maint_margin": 0.05}}):
        _, res = run(host, meta, cell=cell)
        H = res["hours"]
        scale = np.maximum(np.abs(H["nav"]), 1.0)
        assert np.max(np.abs(H["recon"]) / scale) < 2e-5
        # NAV at the end of each hour = previous NAV + components
        comp = (H["pnl_spot"] + H["pnl_perp"] + H["funding"] - H["cost_spot"] - H["cost_perp"]
                - H["liq_fee"] + H["insurance"] - H["writeoff_loss"])
        prev = np.concatenate([res["v0"][None, :], H["nav"][:-1]], 0)
        assert np.allclose(H["nav"] - prev, comp, atol=2e-5 * res["v0"].max())
    assert H["liquidated"].sum() > 0      # the leveraged cell did liquidate


def test_daily_series_reconcile_with_hourly_nav():
    host, meta = synth(seed=6)
    _, res = run(host, meta)
    for bi in range(len(res["books"])):
        ds = e4.daily_series(res, bi)
        nav = np.concatenate([[res["v0"][bi]], ds["nav"]])
        assert np.allclose(np.cumprod(1 + ds["net"]) * res["v0"][bi], ds["nav"])
        assert np.allclose(ds["gross"] - ds["net"],
                           (ds["cost_spot"] + ds["cost_perp"]) / nav[:-1])


# --- hedge neutrality -------------------------------------------------------------------------
@pytest.mark.parametrize("move", [0.5, -0.5, 1.0])
def test_hedged_book_is_delta_neutral(move):
    host, meta = synth(seed=7, vol=0.0, funding=0.0, spread=0.0)
    T = host["s_mark"].shape[0]
    path = np.ones(T)
    path[100:200] = np.linspace(1, 1 + move, 100)
    path[200:] = 1 + move
    for k in ("s_mark", "s_vwap", "p_mark", "p_mark_high", "p_mark_low", "p_vwap"):
        host[k] = (host[k] * path[:, None]).astype(np.float32)
    bks = book("C1") + book("X_spot_ew") + book("X_hedged_ew")
    _, res = run(host, meta, bks=bks)
    H = res["hours"]
    nav = H["nav"]
    hedged = [0, 2]
    for bi in hedged:
        assert np.max(H["delta_abs"][:, bi] / nav[:, bi]) < 2e-3
        assert np.max(np.abs(nav[:, bi] / nav[0, bi] - 1)) < 0.01    # costs only
        assert H["liquidated"][:, bi].sum() == 0
    # the unhedged control does move with the price
    assert abs(nav[230, 1] / nav[90, 1] - 1) > 0.3 * abs(move)


# --- liquidation ------------------------------------------------------------------------------
def test_liquidation_at_high_leverage_not_at_one():
    host, meta = synth(T=24 * 12, N=2, seed=8, vol=0.0, funding=0.0, spread=0.0)
    hs = e4.hour_index("2018-01-05") + 5
    for k in ("p_mark_high",):
        host[k][hs] = host["p_mark"][hs] * 1.4      # 40% squeeze on the mark high, one hour
    bks = book("C1")
    _, r1 = run(host, meta, bks=bks)
    assert r1["hours"]["liquidated"].sum() == 0
    _, r5 = run(host, meta, bks=bks, cell={"id": "l5", "carry": {"perp_leverage": 5.0}})
    H = r5["hours"]
    t = hs - (e4.hour_index("2018-01-02") - 1) - 1
    assert H["liquidated"][t, 0] >= 1
    assert H["liq_fee"][t, 0] > 0
    assert H["spot_expo"][t, 0] > 0                  # spot leg kept
    assert H["perp_expo"][t, 0] < H["spot_expo"][t, 0]


# --- delisting / dead contracts ------------------------------------------------------------
def test_dead_contract_forces_exit_of_both_legs_and_spot_end_is_written_off():
    host, meta = synth(T=24 * 12, N=2, seed=9, vol=0.0, funding=1e-4, spread=0.0)
    hp = e4.hour_index("2018-01-05") + 3
    host["p_ok"][hp:, 1] = False
    host["p_exit"][hp + 1, 1] = True
    bks = book("C1")
    P, res = run(host, meta, bks=bks)
    # ETH (column 1) has no perp from hp: the book must be flat in ETH within a few hours
    st_hours = res["hours"]
    t = hp - (e4.hour_index("2018-01-02") - 1)
    # BTC and ETH had equal halves; after the exit only BTC's half is left, and no perp exposure
    # beyond BTC's hedge
    assert st_hours["spot_expo"][t + 2, 0] <= 0.5 * st_hours["spot_expo"][t - 2, 0] * (1 + 1e-6)
    assert st_hours["perp_expo"][t + 2, 0] <= 0.5 * st_hours["perp_expo"][t - 2, 0] * (1 + 1e-6)
    host2, meta2 = synth(T=24 * 12, N=2, seed=9, vol=0.0, funding=1e-4, spread=0.0)
    he = e4.hour_index("2018-01-05") + 3
    host2["s_exit"][he, 0] = True           # BTC spot episode ends without warning
    _, r2 = run(host2, meta2, bks=bks)
    t2 = he - (e4.hour_index("2018-01-02") - 1) - 1
    assert r2["hours"]["writeoff_loss"][t2, 0] > 0
    assert abs(r2["hours"]["recon"][t2, 0]) < 1.0


def test_funding_next_interval():
    T, N = 40, 2
    fr = np.zeros((T, N), np.float32)
    ev = np.zeros((T, N), bool)
    seg = np.zeros((T, N), np.int32)
    for t, r in ((7, 1e-4), (15, 2e-4), (23, 0.0), (31, -3e-4)):
        fr[t, 0] = r
        ev[t, 0] = True
    seg[28:, 0] = 1                  # new segment from hour 28: rate at 23 is not carried over
    fr[[5, 9], 1] = (5e-4, 6e-4)
    ev[[5, 9], 1] = True
    out = e4.funding_next_interval(fr, ev, seg)
    assert out[15, 0] == pytest.approx(1e-4) and out[23, 0] == pytest.approx(2e-4)
    assert out[31, 0] == 0.0 and out[7, 0] == 0.0
    assert out[9, 1] == pytest.approx(5e-4) and out[5, 1] == 0.0
    assert out.sum() == pytest.approx(1e-4 + 2e-4 + 5e-4)


# --- rules ----------------------------------------------------------------------------------
def test_hysteresis_and_filters():
    host, meta = synth(N=6)
    P = e4.Panel(host, meta)
    h = 50
    f7 = np.array([0.12, 0.04, 0.20, 0.30, 0.07, 0.16])
    host["feat"][h, :, 0] = f7 * 7 / 365
    held = np.array([True, True, False, False, True, False])
    w3 = e4.weights(P, h, "c3", held)
    assert list(w3 > 0) == [True, False, True, True, True, True]
    w2 = e4.weights(P, h, "c2", held)
    assert list(w2 > 0) == [True, False, True, True, False, True]
    host["feat"][h, :, 2] = [0.0, 0.0, -0.001, 0.02, 0.0, 0.005]
    w4 = e4.weights(P, h, "c4", held)
    assert list(w4 > 0) == [True, False, False, False, True, True]
    host["feat"][h, :, 3] = [1e9, 1e9, 1e9, 1e7, 1e9, 1e9]
    host["feat"][h, :, 1] = [1e-4, 1e-4, 1e-4, 1e-4, -1e-4, 1e-4]
    w5 = e4.weights(P, h, "c5", held)
    assert list(w5 > 0) == [True, False, True, False, False, True]


def test_c5_funding_exit_within_the_day():
    host, meta = synth(T=24 * 12, N=2, seed=10, vol=0.0, f7=0.3)
    host["feat"][..., 1] = 1e-4
    hx = e4.hour_index("2018-01-04") + 6
    host["feat"][hx, 1, 1] = -1e-4                  # ETH 24 h funding turns negative at hx
    bks = book("C5")
    P, res = run(host, meta, bks=bks)
    ex = [d for d in res["decisions"]["C5"] if "funding_exit" in d]
    assert ex and ex[0]["hour"] == hx and ex[0]["funding_exit"] == ["ETHUSDT"]


def test_no_trade_band_and_working_window():
    """With no price moves and full liquidity, a weekly book trades on day 0 only (band), and
    the four-hour window fills the targets."""
    host, meta = synth(T=24 * 12, N=2, seed=11, vol=0.0, funding=0.0, spread=0.0)
    _, res = run(host, meta, bks=book("C1"))
    tr = res["hours"]["traded"][:, 0]
    nz = np.nonzero(tr > 0)[0]
    assert nz.min() == 0 and nz[nz < 24 * 9].max() < 4
    ds = e4.daily_series(res, 0)
    assert 0.40 < ds["spot_expo"][1] < 0.48


# --- real panel --------------------------------------------------------------------------------
def _real():
    try:
        return e4.load_panel()
    except (FileNotFoundError, OSError):
        return None


@pytest.fixture(scope="module")
def real():
    r = _real()
    if r is None:
        pytest.skip("panel not built")
    return r


def test_real_cutoff_and_funding_publication_lag(real):
    host, meta = real
    assert host["feat"].shape[0] == e4.hour_index(e4.CUTOFF)
    P = e4.Panel(host, meta)
    fi = P.fi["funding_sum_24h"]
    rng = np.random.default_rng(0)
    btc = P.cols.index("BTCUSDT")
    checked = 0
    for h in rng.integers(e4.hour_index("2022-01-01"), host["feat"].shape[0] - 1, 300):
        x = host["feat"][h, btc, fi]
        if not np.isfinite(x) or (host["p_seg"][h - 30: h + 1, btc] != host["p_seg"][h, btc]).any():
            continue
        # rates settled at the close of hours h-23..h-1; the one at the close of h is excluded
        ref = host["p_funding"][h - 23: h, btc].astype(np.float64).sum()
        assert x == pytest.approx(ref, abs=1e-7)
        checked += 1
    assert checked > 100


def test_real_luna_collapse_books_reconcile(real):
    host, meta = real
    P = e4.Panel(host, meta)
    data = CD.to_device(host)
    res = e4.run_carry_block(P, data, GRID, BASE, ("2022-05-01", "2022-05-21"))
    H = res["hours"]
    assert np.max(np.abs(H["recon"]) / np.maximum(H["nav"], 1.0)) < 1e-5
