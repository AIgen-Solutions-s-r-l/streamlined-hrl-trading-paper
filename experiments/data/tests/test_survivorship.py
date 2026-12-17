"""Survivorship: delisted pairs are selected point-in-time and present in their period."""
from __future__ import annotations

import json

import numpy as np
import pytest

import common as C
import universe as U
from conftest_data import dense_or_skip

UNI = json.loads((C.HERE / "universe.json").read_text())


def test_pit_ranking_synthetic():
    days = np.arange(C.T0_MS, C.T0_MS + 120 * U.DAY_MS, U.DAY_MS)
    qv = np.full((120, 3), np.nan)
    qv[:70, 0] = 5.0          # A: listed, delisted on day 69
    qv[:, 1] = 1.0            # B: always listed
    qv[45:, 2] = 100.0        # C: listed on day 45, very liquid
    months = ["2018-02", "2018-03", "2018-04"]
    r = U.pit_ranking(days, qv, months)
    assert r["2018-02"] == [0, 1]          # C not listed yet
    assert r["2018-03"] == [0, 1]          # C younger than 30 days on Mar 1 (day 59)
    assert r["2018-04"] == [2, 1]          # A delisted (no bar on the day before Apr 1)


def test_pit_ranking_relisted_ticker_starts_afresh():
    days = np.arange(C.T0_MS, C.T0_MS + 150 * U.DAY_MS, U.DAY_MS)
    qv = np.full((150, 2), np.nan)
    qv[:, 0] = 1.0
    qv[:50, 1] = 9.0          # B trades until day 49 ...
    qv[70:, 1] = 9.0          # ... and its ticker is reused from day 70 (gap of 20 days)
    r = U.pit_ranking(days, qv, ["2018-02", "2018-03", "2018-04", "2018-05"])
    assert r["2018-02"] == [1, 0]          # day 31: B listed and liquid
    assert r["2018-03"] == [0]             # day 59: B not trading
    assert r["2018-04"] == [0]             # day 90: new B only 20 days old
    assert r["2018-05"] == [1, 0]          # day 120: new B 50 days old


def test_pit_member_traded_on_the_day_before_the_rebalance():
    """BCHABC stopped on 2019-11-28 and must not rank on 2019-12-01 (review finding)."""
    assert "BCHABCUSDT" not in UNI["pit_top20_by_month"]["2019-12"]
    assert all(len(v) == 20 for m, v in UNI["pit_top20_by_month"].items() if m >= "2019-03")


def test_pit_ranking_ignores_the_future():
    rng = np.random.default_rng(0)
    days = np.arange(C.T0_MS, C.T0_MS + 200 * U.DAY_MS, U.DAY_MS)
    qv = rng.lognormal(0, 1, (200, 8))
    qv[rng.random(qv.shape) < 0.1] = np.nan
    months = ["2018-03", "2018-05"]
    base = U.pit_ranking(days, qv, months)
    d = int((C.month_start_ms("2018-05") - C.T0_MS) // U.DAY_MS)
    shuffled = qv.copy()
    shuffled[d:] = rng.permutation(qv[d:])
    assert U.pit_ranking(days, shuffled, months) == base


def test_delisted_pairs_are_in_the_universe():
    panel = {p["symbol"]: p for p in UNI["panel"]}
    delisted = [s for s, p in panel.items() if p["status"] == "delisted"]
    assert len(delisted) >= 10
    for s in ("BCCUSDT", "BCHABCUSDT", "MATICUSDT", "FTMUSDT", "EOSUSDT"):
        assert panel[s]["status"] == "delisted", s
    # LUNA (Terra) collapsed in May 2022; the ticker was reused: two episodes.
    assert panel["LUNAUSDT"]["episodes"][0][1] == "2022-05-13"
    assert len(panel["LUNAUSDT"]["episodes"]) == 2
    # Each delisted panel pair was in a monthly top 20 or in the period top 60 by rule.
    for s in delisted:
        assert panel[s]["months_in_pit_top20"] > 0 or panel[s]["in_top60"]
    # The point-in-time top 20 contains pairs that no longer trade.
    later_gone = {s for m, v in UNI["pit_top20_by_month"].items() for s in v
                  if UNI["candidates_first_last_status"][s][2] == "delisted"}
    assert len(later_gone) >= 10


def test_membership_only_while_listed():
    """Every member traded on the day before the month start, in a listing episode that had
    started at least MIN_AGE_DAYS earlier."""
    eps = {p["symbol"]: p["episodes"] for p in UNI["panel"]}
    for m, members in UNI["pit_top20_by_month"].items():
        start = np.datetime64(f"{m}-01")
        day_before = start - np.timedelta64(1, "D")
        for s in members:
            cur = [e for e in eps[s] if np.datetime64(e[0]) <= day_before <= np.datetime64(e[1])]
            assert len(cur) == 1, (m, s)
            assert np.datetime64(cur[0][0]) <= start - np.timedelta64(U.MIN_AGE_DAYS, "D"), (m, s)


def test_delisted_pairs_present_in_their_period_and_absent_after():
    dense, meta = dense_or_skip()
    close = np.load(dense / "h_close.npy", mmap_mode="r")
    ep = np.load(dense / "h_episode.npy", mmap_mode="r")
    rank = np.load(dense / "h_features.npy", mmap_mode="r")[:, :, meta["features"].index("pit_rank")]
    hour = lambda day: (np.datetime64(day, "ms").astype(np.int64) - C.T0_MS) // 3_600_000
    for p in UNI["panel"]:
        if p["status"] != "delisted":
            continue
        j = meta["symbols"].index(p["symbol"])
        a, b = hour(p["first_bar"]), hour(p["last_bar"]) + 24
        col = np.asarray(close[:, j])
        assert np.isfinite(col[a:b]).mean() > 0.9, p["symbol"]
        assert not np.isfinite(col[b + 24 * 8:]).any(), p["symbol"]  # nothing after delisting
        assert (np.asarray(ep[b + 24 * 8:, j]) == -1).all()
        if p["months_in_pit_top20"]:
            assert (np.asarray(rank[a:b, j]) > 0).any(), p["symbol"]
