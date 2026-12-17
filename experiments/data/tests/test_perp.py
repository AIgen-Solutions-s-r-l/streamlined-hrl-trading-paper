"""Perpetual-futures pipeline: readers, funding alignment, as-of joins, no look-ahead, matching
and survivorship. Synthetic tests always run; data tests skip without the perp panel."""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest

import build_perp as BP
import common as C
import features as F
import fetch_perp as FP
import perp as P
import perp_features as PF

H = C.INTERVAL_MS["1h"]


def zbytes(text: str, name="X.csv") -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr(name, text)
    return b.getvalue()


# --- readers and paths ----------------------------------------------------------------------------
def test_paths():
    assert P.monthly_path("klines_1h", "BTCUSDT", "2020-01") == \
        "data/futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2020-01.zip"
    assert P.monthly_path("mark_1h", "BTCUSDT", "2020-01") == \
        "data/futures/um/monthly/markPriceKlines/BTCUSDT/1h/BTCUSDT-1h-2020-01.zip"
    assert P.monthly_path("funding", "BTCUSDT", "2020-01") == \
        "data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2020-01.zip"
    assert P.metrics_path("BTCUSDT", "2021-01-02") == \
        "data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2021-01-02.zip"


def test_read_funding_with_and_without_header():
    a = P.read_funding_zip(zbytes("calc_time,funding_interval_hours,last_funding_rate\n"
                                  "1577836800000,8,-0.00012359\n1577865600005,8,0.0001\n"))
    assert a.shape == (2, 3) and a[0, 1] == 8 and a[1, 2] == pytest.approx(1e-4)
    b = P.read_funding_zip(zbytes("1577836800000,-0.0001\n"))
    assert np.isnan(b[0, 1]) and b[0, 2] == -1e-4
    c = P.read_funding_zip(zbytes("1577836800000000,4,0.001\n"))  # microseconds
    assert c[0, 0] == 1577836800000


def test_read_metrics():
    a = P.read_metrics_zip(zbytes(
        "create_time,symbol,sum_open_interest,sum_open_interest_value,a,b,c,d\n"
        "2020-09-01 00:05:00,BTCUSDT,39080.2,456144339.2,1,1,1,1\n"))
    assert a[0, 0] == 1598918700000 and a[0, 2] == pytest.approx(456144339.2)


def test_snap_funding_times():
    t = np.array([1577836800000, 1577865600005, 1577894399990])
    np.testing.assert_array_equal(P.snap_funding_times(t),
                                  [1577836800000, 1577865600000, 1577894400000])
    with pytest.raises(ValueError, match="off the hour"):
        P.snap_funding_times(np.array([1577836800000 + 5 * 60_000]))


def test_candidates_and_perpetual_names():
    perps = {"BTCUSDT", "1000SHIBUSDT", "LUNAUSDT", "LUNA2USDT", "BCHUSDT", "BTCUSDT_230331"}
    assert P.candidates("BTCUSDT", perps) == [("BTCUSDT", 1.0)]
    assert P.candidates("SHIBUSDT", perps) == [("1000SHIBUSDT", 1000.0)]
    assert P.candidates("LUNAUSDT", perps) == [("LUNAUSDT", 1.0), ("LUNA2USDT", 1.0)]
    assert P.candidates("BCHABCUSDT", perps) == [("BCHUSDT", 1.0)]
    assert P.candidates("ETHUSDT", perps) == []
    assert not P.is_perpetual("BTCUSDT_230331") and P.is_perpetual("BTCUSDT")


def test_final_test_refused(tmp_path):
    with pytest.raises(SystemExit, match="frozen final test"):
        FP.main(["symbols", "--data-dir", str(tmp_path), "--last-month", "2027-01"])


# --- funding alignment ----------------------------------------------------------------------------
def test_funding_on_grid_places_event_at_the_hour_it_closes():
    t0 = C.T0_MS
    times = np.array([t0 + 8 * H, t0 + 16 * H, t0 + 16 * H, t0 - H])
    fr, iv = PF.funding_on_grid(times, np.array([1e-4, 2e-4, 9.0, 5.0]),
                                np.array([8.0, 8.0, 8.0, 8.0]), 30, t0)
    assert fr[7] == 1e-4 and fr[15] == 2e-4  # duplicate keeps the first; before T0 dropped
    assert np.isfinite(fr).sum() == 2 and iv[7] == 8


def test_funding_visible_one_bar_after_settlement():
    """Event settled at the close of hour k (tau = T0 + (k+1) h) with a 60 s lag: not in row k,
    in row k + 1 (t_avail(k+1) = tau + 1 h)."""
    n = 50
    fr = np.full(n, np.nan)
    iv = np.full(n, np.nan)
    fr[[7, 15, 23]] = [1e-4, -2e-4, 3e-4]
    iv[[7, 15, 23]] = 8
    one = np.ones(n)
    f = PF.segment_features(one, one, one, one * 0, one, fr, iv, one * np.nan,
                            PF.lag_bars(P.FUNDING_LAG_S))
    assert PF.lag_bars(60) == 1 and PF.lag_bars(0) == 0 and PF.lag_bars(3600) == 1
    assert np.isnan(f["funding_last"][7]) and f["funding_last"][8] == 1e-4
    assert f["funding_last"][15] == 1e-4 and f["funding_last"][16] == -2e-4
    assert f["funding_ann_last"][16] == pytest.approx(-2e-4 * 1095)
    # 24 h sums: complete only from row 23; row 24 sees events 7, 15, 23 (23 visible at 24)
    assert np.isnan(f["funding_sum_24h"][22]) and f["funding_sum_24h"][23] == pytest.approx(
        1e-4 - 2e-4)
    assert f["funding_sum_24h"][24] == pytest.approx(1e-4 - 2e-4 + 3e-4)
    # row 31: window k in (7, 30] -> events 15, 23
    assert f["funding_sum_24h"][31] == pytest.approx(-2e-4 + 3e-4)


def test_funding_sums_against_brute_force():
    rng = np.random.default_rng(0)
    n = 2000
    fr = np.where(rng.uniform(size=n) < 0.2, rng.normal(0, 1e-4, n), np.nan)
    iv = np.where(np.isfinite(fr), 4.0, np.nan)
    one = np.ones(n)
    for lag_s in (0, 60, 7200):
        lh = PF.lag_bars(lag_s)
        f = PF.segment_features(one, one, one, one, one, fr, iv, one, lh)
        for name, w in (("funding_sum_24h", 24), ("funding_sum_7d", 168),
                        ("funding_sum_30d", 720)):
            for h in rng.integers(0, n, 60):
                # event k is at tau = T0 + (k+1) h; visible iff tau + lag <= T0 + (h+1) h,
                # inside the window iff tau > T0 + (h+1) h - w hours.
                ks = [k for k in range(n) if np.isfinite(fr[k]) and (k + 1) * 3600 + lag_s
                      <= (h + 1) * 3600 and (k + 1) > (h + 1) - w]
                want = sum(fr[k] for k in ks) if h - w + 1 >= 0 else np.nan
                got = f[name][h]
                if np.isnan(want):
                    assert np.isnan(got)
                else:
                    assert got == pytest.approx(want, abs=1e-15)


# --- as-of joins ----------------------------------------------------------------------------------
def test_basis_joins_bars_with_the_same_open_time_and_never_fills():
    n = 40
    S = 100 + np.arange(n, dtype=float)
    Pp = S * 1.01
    Pp[10] = np.nan
    S2 = S.copy()
    S2[20] = np.nan
    nan = np.full(n, np.nan)
    f = PF.segment_features(S2, Pp, Pp, nan, nan, nan, nan, nan, 1)
    np.testing.assert_allclose(f["basis_1h"][~np.isnan(f["basis_1h"])], np.log(1.01))
    assert np.isnan(f["basis_1h"][10]) and np.isnan(f["basis_1h"][20])
    # Shifting the perp by one bar is detected: a 1-bar shift changes the basis.
    g = PF.segment_features(S, np.r_[np.nan, Pp[:-1]], Pp, nan, nan, nan, nan, nan, 1)
    assert not np.allclose(g["basis_1h"][1:9], np.log(1.01))


def test_oi_asof_against_brute_force():
    rng = np.random.default_rng(1)
    n = 300
    t0 = C.T0_MS
    snaps = np.sort(rng.integers(t0, t0 + n * H, 600))
    val = rng.uniform(1e6, 2e6, snaps.size)
    out = PF.oi_asof(snaps, val, n, t0, lag_s=900, max_age_s=7200)
    for h in range(n):
        q = t0 + (h + 1) * H
        ok = np.nonzero(snaps + 900_000 <= q)[0]
        if ok.size == 0 or q - snaps[ok[-1]] > 7_200_000:
            assert np.isnan(out[h])
        else:
            # the last snapshot by time (ties: the last in sorted order)
            assert out[h] == pytest.approx(np.log(val[ok[-1]]))


def test_asof_index_matches_spot_helper():
    q = np.array([0, 5, 10, 11])
    np.testing.assert_array_equal(F.asof_index(q, np.array([1, 5, 10])), [-1, 1, 2, 2])


# --- no look-ahead and segments -------------------------------------------------------------------
def synth_column(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    S = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    Pp = S * np.exp(rng.normal(0, 1e-3, n))
    M = S * np.exp(rng.normal(0, 5e-4, n))
    prem = rng.normal(0, 1e-4, n)
    qv = rng.uniform(1e6, 2e6, n)
    fr = np.full(n, np.nan)
    fr[7::8] = rng.normal(1e-4, 1e-4, fr[7::8].size)
    iv = np.where(np.isfinite(fr), 8.0, np.nan)
    oi = np.log(rng.uniform(1e8, 2e8, n))
    for x in (S, Pp, M, qv):
        x[rng.integers(0, n, 30)] = np.nan
    jid = np.zeros(n, np.int32)
    jid[:200] = -1
    jid[1500:1700] = -1  # a gap between two segments
    jid[1700:] = 1
    return jid, S, Pp, M, prem, qv, fr, iv, oi


def test_shuffling_the_future_leaves_the_past_unchanged():
    args = synth_column()
    base = PF.column_features(*args)
    rng = np.random.default_rng(5)
    for t in (250, 1000, 1499, 1700, 2500):
        mod = [a.copy() for a in args]
        perm = rng.permutation(np.arange(t + 1, len(args[0])))
        for a in mod[1:]:
            a[t + 1:] = a[perm]
        got = PF.column_features(*mod)
        np.testing.assert_array_equal(np.isnan(got[: t + 1]), np.isnan(base[: t + 1]))
        np.testing.assert_allclose(got[: t + 1], base[: t + 1], rtol=0, atol=0, equal_nan=True)


def test_truncation_gives_the_same_features():
    args = synth_column(seed=3)
    full = PF.column_features(*args)
    for t in (900, 2200):
        part = PF.column_features(*[a[:t] for a in args])
        np.testing.assert_allclose(part, full[:t], equal_nan=True)


def test_no_window_crosses_a_segment_start():
    jid, *rest = synth_column(seed=2)
    full = PF.column_features(jid, *rest)
    assert np.isnan(full[:200]).all() and np.isnan(full[1500:1700]).all()
    alone = PF.column_features(jid[1700:], *[a[1700:] for a in rest])
    np.testing.assert_allclose(full[1700:], alone, equal_nan=True)
    k = PF.NAMES.index("funding_sum_30d")
    assert np.isnan(full[1700:1700 + 719, k]).all() and np.isfinite(full[1700 + 719, k])
    assert PF.segment_runs(np.array([-1, 0, 0, -1, 1, 1, 2])) == [(1, 3, 0), (4, 6, 1), (6, 7, 2)]


# --- matching and survivorship (synthetic) --------------------------------------------------------
def test_match_segments_ticker_reuse_and_multiplier():
    n = 600
    S = np.full(n, np.nan)
    ep = np.full(n, -1)
    S[0:200], ep[0:200] = 50.0, 0           # old token
    S[300:600], ep[300:600] = 0.5, 1        # a new token reuses the ticker
    perp_old = np.full(n, np.nan)
    pe_old = np.full(n, -1)
    perp_old[50:200], pe_old[50:200] = 50.2, 0
    perp_new = np.full(n, np.nan)
    pe_new = np.full(n, -1)
    perp_new[320:600], pe_new[320:600] = 500.0, 0  # quoted per 1000 units
    m_old = BP.match_segments(S, ep, perp_old, pe_old, 1.0)
    assert [(m["spot_episode"], m["matched"]) for m in m_old] == [(0, True)]
    assert m_old[0]["first_hour"] == 50 and m_old[0]["last_hour"] == 199
    assert BP.match_segments(S, ep, perp_new, pe_new, 1.0)[0]["matched"] is False
    m_new = BP.match_segments(S, ep, perp_new, pe_new, 1000.0)
    assert [(m["spot_episode"], m["matched"]) for m in m_new] == [(1, True)]
    # a contract of a different token with an overlapping ticker is rejected by price
    wrong = np.where(np.isfinite(perp_new), 7.0, np.nan)
    assert BP.match_segments(S, ep, wrong, pe_new, 1.0)[0]["matched"] is False


def test_perp_episodes_follow_the_spot_rule():
    pres = np.zeros(1000, bool)
    pres[10:100] = True
    pres[100 + 169:400] = True  # gap of 169 hours: a new episode
    ep = F.episodes_from_presence(pres)
    assert ep[50] == 0 and ep[300] == 1 and ep[100 + 168] == -1


# --- data tests (skip without the perp panel) -----------------------------------------------------
def perp_or_skip():
    d = C.data_dir() / "panel" / "perp" / "dense"
    if not (d / "meta.json").exists():
        pytest.skip(f"no perp panel at {d}; run fetch_perp.py all and build_perp.py")
    return d, json.loads((d / "meta.json").read_text())


def test_manifest_checksums_on_disk():
    man = C.HERE / "manifest_perp.json"
    if not man.exists():
        pytest.skip("no manifest_perp.json")
    m = json.loads(man.read_text())
    raw = C.data_dir() / "raw"
    if not (raw / "perp" / "symbols.json").exists():
        pytest.skip("no perp data on disk")
    rng = np.random.default_rng(0)
    for ds in P.DATASETS:
        rows = m["files"][ds]
        for i in rng.choice(len(rows), min(200, len(rows)), replace=False):
            s, mo, sha = rows[i][:3]
            p = raw / P.monthly_path(ds, s, mo)
            assert C.sha256_file(p) == sha
            want, _ = C.parse_checksum(p.with_name(p.name + ".CHECKSUM").read_text())
            assert want == sha
    if "metrics" in m["files"]:
        for i in rng.choice(len(m["files"]["metrics"]), 20, replace=False):
            s, mo, nd, rows, first, last, dig = m["files"]["metrics"][i]
            lst = json.loads((raw / "perp" / "listing_metrics.json").read_text())["months"][s]
            days = [d for d in lst if d.startswith(mo)]
            assert len(days) == nd
            assert FP.metrics_digest(C.data_dir(), s, days)[4] == dig


def test_universe_luna_and_delisted_contracts():
    d, meta = perp_or_skip()
    uni = json.loads((C.HERE / "perp_universe.json").read_text())
    segs = [g for g in uni["segments"] if g["spot"] == "LUNAUSDT"]
    assert [(g["spot_episode"], g["perp"]) for g in segs] == [(0, "LUNAUSDT"), (1, "LUNA2USDT")]
    assert segs[0]["last_hour"] < "2022-06" and segs[1]["first_hour"] > "2022-05-28"
    assert any(g["perp_status"] == "delisted" for g in uni["segments"])
    assert uni["contracts"]["LUNAUSDT"]["episodes"][-1]["status"] == "delisted"
    # every matched pair agrees on price; rejected candidates are recorded
    assert all(g["median_abs_log_ratio"] <= P.MATCH_TOL for g in uni["segments"])
    shib = [g for g in uni["segments"] if g["spot"] == "SHIBUSDT"]
    assert shib and shib[0]["mult"] == 1000.0


def test_dense_segments_and_no_final_test():
    d, meta = perp_or_skip()
    seg = np.load(d / "p_segment.npy", mmap_mode="r")
    assert seg.shape == (meta["n_hours"], len(meta["symbols"]))
    t_end = C.T0_MS + meta["n_hours"] * H
    assert t_end <= int(C.FINAL_TEST_START.timestamp() * 1000)
    close = np.load(d / "p_close.npy", mmap_mode="r")
    assert np.all(np.isnan(np.asarray(close)[np.asarray(seg) < 0]))
    j = meta["symbols"].index("BTCUSDT")
    sc = np.load(d.parent.parent / "dense" / "h_close.npy", mmap_mode="r")[:, j]
    pc = np.asarray(close[:, j])
    ok = np.isfinite(sc) & np.isfinite(pc)
    assert np.median(np.abs(np.log(pc[ok] / sc[ok]))) < 2e-3  # same open time: tiny basis
    # shifting the perp by one hour makes the median basis larger: the join is not off by one
    ok1 = np.isfinite(sc[1:]) & np.isfinite(pc[:-1])
    assert np.median(np.abs(np.log(pc[:-1][ok1] / sc[1:][ok1]))) > \
        2 * np.median(np.abs(np.log(pc[ok] / sc[ok])))


def test_real_funding_times_intervals_and_features():
    d, meta = perp_or_skip()
    import pyarrow.parquet as pq

    fu = pq.read_table(d.parent / "funding.parquet").to_pandas()
    t = fu["funding_time"].to_numpy().astype("datetime64[ms]").astype(np.int64)
    assert (t % H == 0).all()
    assert (np.abs(fu["calc_time_ms"] - t) <= P.FUNDING_SNAP_S * 1000).all()
    btc = fu[fu.symbol == "BTCUSDT"]
    assert (btc["interval_h"].dropna() == 8).mean() > 0.99
    uni = json.loads((C.HERE / "perp_universe.json").read_text())
    changed = [s for s, c in uni["contracts"].items()
               if len({x[1] for x in c["funding_interval_history"]}) > 1]
    assert changed  # some contracts changed interval; recorded with dates
    # Features: funding_last at row h equals the last event settled at least one bar before.
    rate = np.load(d / "p_funding_rate.npy", mmap_mode="r")
    feats = np.load(d / "p_features.npy", mmap_mode="r")
    seg = np.load(d / "p_segment.npy", mmap_mode="r")
    j = meta["symbols"].index("ETHUSDT")
    r = np.asarray(rate[:, j])
    fl = np.asarray(feats[:, j, PF.NAMES.index("funding_last")])
    sg = np.asarray(seg[:, j])
    hs = np.nonzero(np.isfinite(r) & (sg >= 0))[0][100:110]
    ev = np.nonzero(np.isfinite(r) & (sg >= 0))[0]
    for k in hs:
        assert fl[k + 1] == pytest.approx(r[k], rel=1e-6)
        prev = ev[ev < k][-1]  # in its own row only the previous event is visible
        assert fl[k] == pytest.approx(r[prev], rel=1e-6)


def test_real_shuffle_future_btc():
    d, meta = perp_or_skip()
    j = meta["symbols"].index("BTCUSDT")
    sd = d.parent.parent / "dense"
    L = lambda p, n: np.asarray(np.load(p / f"{n}.npy", mmap_mode="r")[:, j]).astype(np.float64)
    seg = np.asarray(np.load(d / "p_segment.npy", mmap_mode="r")[:, j]).astype(np.int32)
    args = [seg, L(sd, "h_close"), L(d, "p_close"), L(d, "p_mark_close"),
            L(d, "p_premium_close"), L(d, "p_quote_volume"), L(d, "p_funding_rate"),
            L(d, "p_funding_interval"), L(d, "p_oi_value_log")]
    base = PF.column_features(*args)
    stored = np.asarray(np.load(d / "p_features.npy", mmap_mode="r")[:, j]).astype(np.float64)
    np.testing.assert_allclose(base, stored, rtol=1e-5, atol=1e-7, equal_nan=True)
    t = int(np.nonzero(seg >= 0)[0][0]) + 20_000
    rng = np.random.default_rng(0)
    perm = rng.permutation(np.arange(t + 1, seg.size))
    mod = [a.copy() for a in args]
    for a in mod[1:]:
        a[t + 1:] = a[perm]
    got = PF.column_features(*mod)
    np.testing.assert_allclose(got[: t + 1], base[: t + 1], equal_nan=True, rtol=0, atol=0)
