"""Missing mark prices and other data gaps in the carry data layer (docs/autoresearch.md section 2,
docs/decisions/DATA.md 2026-12-18). Data only: no strategy is run and no return is computed."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from envs_carry import data as D
from envs_real.data import data_dir

NAN = np.nan
SRC = D.MARK_SRC


def col(*x):
    return np.array(x, dtype=np.float64).reshape(-1, 1)


def synthetic():
    """One column, two joined segments (hours 0-5 and 7-9), hour 6 outside.
    Mark missing at 2 (perp traded), 3 (no trade), 7 (segment start, traded), 8 (no trade)."""
    seg = np.array([0, 0, 0, 0, 0, 0, -1, 1, 1, 1]).reshape(-1, 1)
    mark = col(100, 101, NAN, NAN, 104, 105, NAN, NAN, NAN, 110)
    high = mark + 1
    low = mark - 1
    pc = col(100.2, 101.2, 150, NAN, 104.2, 105.2, NAN, 107, NAN, 110.2)
    ph = pc + 2
    pl = pc - 2
    pv = col(5, 5, 5, 0, 5, 5, 0, 5, 0, 5)
    return mark, high, low, seg, pc, ph, pl, pv


def test_trade_fill_uses_the_hours_trade_close_and_range():
    mark, high, low, seg, pc, ph, pl, pv = synthetic()
    m, hi, lo, src = D.fill_mark(mark, high, low, seg, pc, ph, pl, pv, "trade_fill")
    assert m[2, 0] == 150 and hi[2, 0] == 152 and lo[2, 0] == 148
    assert src[2, 0] == SRC["trade_close"]
    # no trade and no mark: carry the last value of the segment (here the filled one), flagged
    assert m[3, 0] == 150 and src[3, 0] == SRC["carried"]
    assert hi[3, 0] == lo[3, 0] == 150
    # published marks are kept, with their own high / low
    assert m[4, 0] == 104 and hi[4, 0] == 105 and src[4, 0] == SRC["published"]
    # outside a segment: nothing
    assert np.isnan(m[6, 0]) and src[6, 0] == SRC["outside_segment"]
    # a new segment never inherits the previous one's mark
    assert m[7, 0] == 107 and src[7, 0] == SRC["trade_close"]
    assert m[8, 0] == 107 and src[8, 0] == SRC["carried"]


def test_ffill_reproduces_the_legacy_rule():
    mark, high, low, seg, pc, ph, pl, pv = synthetic()
    m, hi, lo, src = D.fill_mark(mark, high, low, seg, pc, ph, pl, pv, "ffill")
    legacy = D.ffill_within(mark, seg)
    np.testing.assert_array_equal(np.where(seg >= 0, legacy, NAN), m)
    assert m[2, 0] == 101 and src[2, 0] == SRC["carried"]
    assert np.isnan(m[7, 0]) and src[7, 0] == SRC["unknown"]


def test_unknown_rule_raises():
    with pytest.raises(ValueError):
        D.fill_mark(*synthetic(), rule="interpolate")


@pytest.mark.parametrize("rule", D.MARK_RULES)
def test_fill_is_causal(rule):
    """Rows <= h do not change when every later row is perturbed or removed."""
    rng = np.random.default_rng(0)
    T, N = 400, 3
    seg = np.where(rng.random((T, N)) < 0.02, -1, 0).astype(np.int32)
    seg = np.cumsum(seg < 0, axis=0) * (seg >= 0) - (seg < 0)
    base = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0))
    mark = np.where(rng.random((T, N)) < 0.1, NAN, base)
    pv = np.where(rng.random((T, N)) < 0.2, 0.0, 1.0)
    pc = np.where(pv > 0, base * 1.001, NAN)
    args = (mark, mark * 1.01, mark * 0.99, seg, pc, pc * 1.02, pc * 0.98, pv)
    full = D.fill_mark(*args, rule)
    for h in (50, 199, 350):
        cut = D.fill_mark(*(a[: h + 1] for a in args), rule)
        noisy = [a.copy() for a in args]
        for a in noisy[:3] + noisy[4:7]:
            a[h + 1:] *= 3.0
        pert = D.fill_mark(*noisy, rule)
        for f, c, p in zip(full, cut, pert):
            np.testing.assert_array_equal(f[: h + 1], c)
            np.testing.assert_array_equal(f[: h + 1], p[: h + 1])


def test_missing_funding_events():
    T = 60
    fr = np.full((T, 1), NAN)
    iv = np.full((T, 1), NAN)
    seg = np.zeros((T, 1), dtype=np.int32)
    seg[40:] = 1
    for h in (7, 15, 39, 47):  # 8 h interval: 23 and 31 are missing; 39 -> 47 crosses no gap
        fr[h], iv[h] = 1e-4, 8
    out = D.missing_funding_events(fr, iv, seg)
    assert out[8, 0] == 0 and out[16, 0] == 2 and out.sum() == 2
    # 39 (segment 0) and 47 (segment 1) are in different segments, so nothing is implied there.
    # In one segment without the event at 39, the 32 h gap 15 -> 47 holds three missing events.
    seg[:] = 0
    fr[39] = NAN
    assert D.missing_funding_events(fr, iv, seg)[16, 0] == 2 + 1


# --- real panel --------------------------------------------------------------------------------
def hour(day: str) -> int:
    return int((dt.datetime.fromisoformat(day) - dt.datetime(2018, 1, 1)).total_seconds() // 3600)


CUT = hour("2026-07-01")


@pytest.fixture(scope="module")
def real():
    root = data_dir() / "panel"
    if not (root / "perp" / "dense" / "meta.json").exists():
        pytest.skip("no perp panel; run fetch_perp.py all and build_perp.py")
    return D.load_host(assets=["BTCUSDT", "ETHUSDT"], end_hour=CUT)


def test_real_end_hour_reads_nothing_later(real):
    host, meta = real
    assert meta["n_hours_loaded"] == CUT
    for k, v in host.items():
        if k != "half_spread":
            assert v.shape[0] == CUT, k


def test_real_end_hour_equals_a_cut_of_a_longer_load(real):
    """Causal arrays: loading to 2024-01-01 gives the first rows of the load to 2026-07-01."""
    host, _ = real
    t = hour("2024-01-01")
    short, _ = D.load_host(assets=["BTCUSDT", "ETHUSDT"], end_hour=t)
    for k, v in short.items():
        if k == "half_spread":
            continue
        np.testing.assert_array_equal(v, host[k][:t], err_msg=k)


def test_real_btc_mark_gap_days_are_filled_from_trades(real):
    """The four whole BTCUSDT days without a mark kline (E4 amendment A1)."""
    host, meta = real
    b = meta["columns"].index("BTCUSDT")
    legacy, _ = D.load_host(assets=["BTCUSDT", "ETHUSDT"], end_hour=CUT, mark_rule="ffill")
    for day in ("2022-07-31", "2022-10-02", "2023-02-24", "2026-06-29"):
        h = np.arange(hour(day), hour(day) + 24)
        assert (host["p_mark_src"][h, b] == SRC["trade_close"]).all(), day
        assert (legacy["p_mark_src"][h, b] == SRC["carried"]).all(), day
        # the filled mark tracks the spot close within 0.5%, the legacy one need not
        rel = np.abs(host["p_mark"][h, b] / host["s_mark"][h, b] - 1)
        assert rel.max() < 0.005, day
    # outside the gap days the two rules give the same arrays
    same = host["p_mark_src"][:, b] == SRC["published"]
    np.testing.assert_array_equal(host["p_mark"][same, b], legacy["p_mark"][same, b])


def test_real_flags_are_consistent(real):
    host, meta = real
    src = host["p_mark_src"]
    assert set(np.unique(src)) <= set(SRC.values())
    assert (host["p_mark"][src == SRC["outside_segment"]] == 0).all()
    assert (host["p_mark"][(src >= 0) & (src <= 2)] > 0).all()
    assert set(np.unique(host["s_mark_src"])) <= set(D.SPOT_SRC.values())
    assert host["p_funding_missing"].dtype == np.int16
    for s in ("BTCUSDT", "ETHUSDT"):  # gap_audit.json: no missing funding event for the majors
        assert host["p_funding_missing"][hour("2022-01-01"):, meta["columns"].index(s)].sum() == 0
