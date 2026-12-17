"""E1 runner tests: look-ahead, reused tickers, delisting, accounting (docs/protocol-real-e1.md §9)."""
from __future__ import annotations

import json

import jax
import numpy as np
import pytest

jax.config.update("jax_platforms", "cpu")

import e1  # noqa: E402
from envs_real import data as D  # noqa: E402

FEATS = ["ret_1h", "ret_24h", "ret_168h", "ret_90d", "vol_24h", "vol_168h", "sigma_1d_30d",
         "park_24h", "dvol_24h", "adv_30d", "taker_imb_24h", "missing_24h", "regime_trend",
         "regime_vol", "regime", "pit_rank"]
SYMS = ["BTCUSDT", "ETHUSDT"] + [f"A{i:02d}USDT" for i in range(8)]
BLOCK = ("2018-01-10", "2018-02-07")          # 28 days; synthetic only (check_segments=False)
GRID = e1.load_grid()


def synth(T=24 * 45, seed=0, qv=5e7):
    rng = np.random.default_rng(seed)
    N, F = len(SYMS), len(FEATS)
    T5 = 12 * T
    close5 = 100.0 * np.exp(np.cumsum(rng.normal(0, 2e-3, (T5, N)), 0))
    feat = rng.normal(0, 0.05, (T, N, F))
    fi = {n: i for i, n in enumerate(FEATS)}
    feat[:, :, fi["sigma_1d_30d"]] = rng.uniform(0.02, 0.08, (T, N))
    feat[:, :, fi["adv_30d"]] = rng.uniform(1e8, 1e9, (T, N))
    feat[:, :, fi["pit_rank"]] = np.arange(1, N + 1)[None, :]
    feat[:, :, fi["ret_90d"]] = rng.normal(0.05, 0.2, (T, N))
    host = {
        "feat": feat.astype(np.float32),
        "present_h": np.ones((T, N), bool), "eligible": np.ones((T, N), bool),
        "known": np.ones((T, N), bool),
        "adv": feat[:, :, fi["adv_30d"]].astype(np.float32),
        "sigma": feat[:, :, fi["sigma_1d_30d"]].astype(np.float32),
        "vwap5": close5.astype(np.float32), "qv5": np.full((T5, N), qv, np.float32),
        "mark5": close5.astype(np.float32), "exit5": np.zeros((T5, N), bool),
        "half_spread": np.array([2e-4, 2e-4] + [1e-3] * (N - 2), np.float32),
    }
    meta = {"columns": SYMS, "features": FEATS, "n_hours": T}
    return host, meta


def panel(host, meta):
    return e1.Panel(host, meta)


def run(host, meta, strats=None, cell=None, block=BLOCK, ridge=None):
    P = panel(host, meta)
    ridge = ridge or {"coef": [0.01, -0.02, -0.01, 0.005, 0.0]}
    return P, e1.run_block(P, D.to_device(host), GRID, 0, cell or GRID["stress"][0], ridge,
                           strats, block=block, check_segments=False)


# --- grid and schedule ---------------------------------------------------------------------
def test_grid_is_the_preregistered_one():
    assert [t["id"] for t in GRID["trials"]] == [f"T{i:02d}" for i in range(1, 11)]
    assert "0 <= w_i <= 0.2" in GRID["gemini_convex"]["problem"]
    assert "< 0.02" in GRID["gemini_convex"]["no_trade_band"]
    assert e1.CONVEX_CAP == 0.2 and e1.CONVEX_BAND == 0.02
    assert GRID["statistics"]["threshold_value"] == 2.7163
    assert all(not c.get("selectable", False) for c in [GRID["controls"]])


@pytest.mark.parametrize("n, reb_tail, ex_tail", [
    (181, [154, 161, 168], [167, 180]),
    (182, [161, 168, 175], [167, 181]),
    (184, [161, 168, 175], [167, 183]),
    (5, [], [4]),
])
def test_cycle_schedule(n, reb_tail, ex_tail):
    reb, ex = e1.common_schedule(n, GRID["schedule"])
    assert (reb[-len(reb_tail):] == reb_tail) if reb_tail else (reb == [])
    assert ex[-len(ex_tail):] == ex_tail
    m = e1.hour_modes(n, reb, ex)
    assert (m[24 * ex[-1]: 24 * ex[-1] + 24] == 2).all()
    assert not set(reb) & set(ex)


# --- look-ahead -------------------------------------------------------------------------------
def all_targets(P, h, ridge):
    strats = e1.strategies(GRID)
    B = len(strats)
    w_now = np.zeros((B, P.N))
    w_now[:, 3] = 0.15
    return e1.targets_at(P, h, strats, GRID, ridge, w_now, np.full(B, 1e6), np.zeros(B, bool))


def test_targets_do_not_read_the_future():
    host, meta = synth()
    ridge = {"coef": [0.01, -0.02, -0.01, 0.005, 0.003]}
    h = 24 * 20 - 1
    a = all_targets(panel(host, meta), h, ridge)
    assert (a.sum(1) > 0).sum() >= 10
    b = all_targets(panel(e1.truncate(host, h + 1), meta), h, ridge)       # truncation
    np.testing.assert_array_equal(a, b)
    fut = {k: v.copy() for k, v in host.items()}                           # perturbation
    rng = np.random.default_rng(1)
    fut["feat"][h + 1:] = rng.normal(size=fut["feat"][h + 1:].shape)
    fut["eligible"][h + 1:] = rng.random(fut["eligible"][h + 1:].shape) > 0.5
    fut["present_h"][h + 1:] = False
    fut["mark5"][12 * (h + 1):] *= 3.0
    fut["exit5"][12 * (h + 1):] = True
    c = all_targets(panel(fut, meta), h, ridge)
    np.testing.assert_array_equal(a, c)


def test_ridge_ignores_data_after_training_end():
    host, meta = synth(T=24 * 40)
    tr = ("2018-01-02", "2018-01-30")
    a = e1.fit_ridge(panel(host, meta), tr, 0.01)
    t_end = e1.hour_index(tr[1])
    fut = {k: v.copy() for k, v in host.items()}
    fut["feat"][t_end:] *= -7.0
    fut["eligible"][t_end:] = False
    fut["mark5"][12 * t_end:] *= 0.1
    fut["exit5"][12 * t_end:] = True
    b = e1.fit_ridge(panel(fut, meta), tr, 0.01)
    assert a["n_dates"] == b["n_dates"] == 22
    np.testing.assert_array_equal(a["coef"], b["coef"])
    # and moving the end earlier changes the sample (the boundary is binding)
    c = e1.fit_ridge(panel(host, meta), ("2018-01-02", "2018-01-29"), 0.01)
    assert c["n_dates"] == 21


def test_ridge_closed_form_matches_gradient_zero():
    host, meta = synth(T=24 * 40)
    P = panel(host, meta)
    r = e1.fit_ridge(P, ("2018-01-02", "2018-01-30"), 0.01)
    b = np.asarray(r["coef"])
    import datetime as dt
    g, n = np.zeros(5), 0
    d = dt.date(2018, 1, 2)
    while d + dt.timedelta(days=7) <= dt.date(2018, 1, 30):
        h = e1.hour_index(d) - 1
        idx, X = e1.ridge_design(P, h)
        y = e1.label_7d(P, h, idx)
        y = y - y.mean()
        g += -2 * X.T @ (y - X @ b) / len(idx)
        n += 1
        d += dt.timedelta(days=1)
    np.testing.assert_allclose(g / n + 0.02 * b, 0.0, atol=1e-12)


# --- delisting, reused ticker -----------------------------------------------------------------
def test_reused_ticker_and_full_writeoff():
    host, meta = synth()
    i = SYMS.index("A00USDT")
    t_ex = e1.hour_index("2018-01-15") + 5                  # episode ends inside cycle 0
    host["exit5"][12 * t_ex, i] = True
    host["mark5"][12 * t_ex:, i] *= 50.0                    # "new token" at another price
    host["vwap5"][12 * t_ex:, i] *= 50.0
    host["feat"][t_ex:t_ex + 24 * 6, i, :] = np.nan        # new episode: no history yet
    host["eligible"][t_ex:t_ex + 24 * 6, i] = False
    strats = [s for s in e1.strategies(GRID) if s.sid in ("C_ew", "T01", "M_T01")]
    P, res = run(host, meta, strats)
    b = [s.sid for s in strats].index("C_ew")
    H = res["hours"]
    k = t_ex - (e1.hour_index(BLOCK[0]) - 1) - 1            # block hour executing hour t_ex
    assert H["writeoffs"][k, b] == 1
    mark_prev = host["mark5"][12 * t_ex - 1, i]
    # haircut 1: loss = full value of the position at the last mark
    q_frac = 1.0 / len(SYMS)
    assert H["writeoff_loss"][k, b] == pytest.approx(
        H["value"][k - 1, b] * q_frac, rel=0.05)
    assert mark_prev > 0
    # the replacement token is not bought before it has features and eligibility
    for dec in res["decisions"]["C_ew"]:
        if t_ex <= dec["hour"] < t_ex + 24 * 6:
            assert "A00USDT" not in dec["targets"]
    # label of a window containing the write-off is -1
    h = e1.hour_index("2018-01-15") - 1
    y = e1.label_7d(P, h, np.array([i]), 1.0)
    assert y[0] == -1.0


def test_compulsory_exit_while_holding():
    host, meta = synth()
    i = SYMS.index("A01USDT")
    t_out = e1.hour_index("2018-01-12") + 3                  # leaves the top 20 mid-cycle
    host["eligible"][t_out:, i] = False
    strats = [s for s in e1.strategies(GRID) if s.sid == "C_ew"]
    P, res = run(host, meta, strats)
    q_hours = []
    # replay positions: the asset must be sold within a few hours of t_out
    d = res["decisions"]["C_ew"]
    assert "A01USDT" in d[0]["targets"]
    assert all("A01USDT" not in x["targets"] for x in d if x["hour"] >= t_out)
    k = t_out - (e1.hour_index(BLOCK[0]) - 1)
    assert res["hours"]["traded_notional"][k: k + 3, 0].sum() > 0     # sold in hold hours
    assert (res["hours"]["traded_notional"][k + 24: k + 48, 0] == 0).all()


# --- accounting -----------------------------------------------------------------------------
def test_accounting_reconciliation_with_costs():
    host, meta = synth(qv=2e6)               # thin bars: partial fills, impact, misses
    strats = e1.strategies(GRID)
    P, res = run(host, meta, strats)
    H = res["hours"]
    v0 = res["cfg"].initial_value
    assert np.max(np.abs(H["recon_residual"])) < 2.0       # USDT, float32 on 1e6
    for b in range(len(strats)):
        ds = e1.daily_series(res, b, v0)
        prev = np.concatenate([[v0], ds["nav"][:-1]])
        nav_change = ds["nav"] - prev
        identity = (ds["gross_pnl"] - (ds["fee"] + ds["spread"] + ds["impact"])
                    - ds["writeoff_loss"])
        identity[-1] -= ds["terminal_residual_loss"]
        np.testing.assert_allclose(nav_change, identity, atol=5.0)
        np.testing.assert_allclose(ds["gross"] - ds["net"],
                                   (ds["fee"] + ds["spread"] + ds["impact"]) / prev, atol=1e-12)
    # thin bars produce misses that are reported, not hidden
    assert sum(x["missed_orders"] for x in res["decisions"]["T01"]) > 0
    assert any(x["unfilled_notional"] > 0 for x in res["decisions"]["T01"])


def test_hold_hours_do_not_trade_and_exit_day_is_flat():
    host, meta = synth()
    strats = [s for s in e1.strategies(GRID) if s.sid in ("T01", "C_ew", "C_btc", "C_cash")]
    P, res = run(host, meta, strats)
    H = res["hours"]
    n = res["n_days"]
    m = e1.hour_modes(n, *e1.common_schedule(n, GRID["schedule"]))
    hold = np.nonzero(m == 0)[0]
    b = [s.sid for s in strats].index("T01")
    assert (H["traded_notional"][hold, b] == 0).all()
    # end of exit day 20: no holdings left (liquid synthetic market)
    assert H["gross_exposure"][24 * 21 - 1, b] == 0
    c = [s.sid for s in strats].index("C_cash")
    assert (H["value"][:, c] == res["cfg"].initial_value).all()


def test_matched_benchmark_has_trial_gross():
    host, meta = synth()
    strats = e1.strategies(GRID)
    P, res = run(host, meta, strats)
    for t in GRID["trials"]:
        a = [d["target_gross"] for d in res["decisions"][t["id"]]]
        b = [d["target_gross"] for d in res["decisions"]["M_" + t["id"]]]
        np.testing.assert_allclose(a, b, atol=1e-9)


def test_convex_respects_constraints_and_band():
    host, meta = synth()
    P = panel(host, meta)
    h = 24 * 20 - 1
    ridge = {"coef": [0.2, -0.1, -0.05, 0.05, 0.02]}
    w0 = np.zeros(P.N)
    w = e1.convex_weights(P, h, ridge, w0, 1e6, GRID["gemini_convex"], 1e-3, 0.1)
    assert (w >= 0).all() and (w <= 0.2 + 1e-12).all() and w.sum() <= 1 + 1e-9
    w1 = w.copy()
    w1[w1 > 0] += 0.01                                       # inside the band: unchanged
    w2 = e1.convex_weights(P, h, ridge, w1, 1e6, GRID["gemini_convex"], 1e-3, 0.1)
    idx, _ = e1.ridge_design(P, h)
    np.testing.assert_allclose(w2[idx][w1[idx] > 0], w1[idx][w1[idx] > 0])


# --- real panel (skipped without data) ------------------------------------------------------
@pytest.fixture(scope="module")
def real():
    if not (D.data_dir() / "panel" / "dense" / "meta.json").exists():
        pytest.skip("no panel")
    host, meta = e1.load_panel()
    return host, meta


def test_real_panel_is_truncated_before_unused(real):
    host, meta = real
    assert host["feat"].shape[0] == e1.hour_index("2026-07-01")
    assert host["mark5"].shape[0] == 12 * e1.hour_index("2026-07-01")
    sp = json.loads(D.SPLITS.read_text())
    assert sp["folds"][8]["test"][1] == "2026-07-01"


def test_real_luna_reused_ticker(real):
    """LUNAUSDT (Terra) ends in May 2022 and the ticker is reused: a position held into the
    collapse is written off; the new token is not a candidate until it has history."""
    host, meta = real
    P = e1.Panel(host, meta)
    i = P.cols.index("LUNAUSDT")
    ex = np.nonzero(host["exit5"][:, i])[0]
    ex = ex[(ex >= 12 * e1.hour_index("2022-05-01")) & (ex < 12 * e1.hour_index("2022-07-01"))]
    assert len(ex) >= 1
    t = ex[0] // 12
    for h in range(t, t + 24 * 7):
        assert not P.cand(h, ("ret_168h",))[i]
    # 7-day label over the collapse: the price is ~0 before the episode formally ends
    h = e1.hour_index("2022-05-09") - 1
    assert P.cand(h)[i]
    assert e1.label_7d(P, h, np.array([i]), 1.0)[0] < -0.9999
    # a window that contains the write-off (episode end 7 days after the last bar) gives -1,
    # if the asset was still eligible at that decision
    h2 = t - 72
    y = e1.label_7d(P, h2, np.array([i]), 1.0)[0]
    elig_through = host["eligible"][h2 + 1: t, i].all()
    if elig_through:
        assert y == -1.0
