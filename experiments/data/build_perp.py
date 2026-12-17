"""Build the perpetual-futures panel, its point-in-time universe and the dense arrays aligned to the
spot panel's columns (batch E4 preparation; issues #1, #8).

    uv run python build_perp.py                # needs build.py's spot panel and fetch_perp.py
    uv run python build_perp.py --features-md  # regenerate FEATURES.md only

Inputs: verified zips under $HRL_DATA_DIR/raw/data/futures/um (fetch_perp.py), the spot dense
panel ($HRL_DATA_DIR/panel/dense, build.py), universe.json, manifest_perp.json.
Outputs, in $HRL_DATA_DIR/panel/perp (not in git):
  bars_perp_1h.parquet, bars_perp_5m.parquet  per contract, rows inside its listing episodes
  funding.parquet, oi_5m.parquet               settled funding events; open-interest snapshots
  features_perp_1h.parquet                     perp_features.py, keyed by spot symbol
  dense/                                       float32 [time, spot column] arrays + meta.json
Committed: perp_universe.json (listing episodes, matches, funding-interval history) and
build_report_perp.json (counts and checks, no market data).

Rules as build.py: UTC grid from 2018-01-01, a bar at its open time and available at its close,
no forward fill in the panel, bars at or after the frozen final test are refused.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import build as B
import common as C
import features as F
import perp as P
import perp_features as PF

HOUR = C.INTERVAL_MS["1h"]
KFIELDS = ("open", "high", "low", "close", "volume", "quote_volume", "trades",
           "taker_buy_base", "taker_buy_quote")
OHLC = ("open", "high", "low", "close")
UNIVERSE = C.HERE / "perp_universe.json"
REPORT = C.HERE / "build_report_perp.json"


def load_klines(ddir: Path, dataset: str, symbol: str, months: list[str], n_bars: int,
                fields=KFIELDS) -> tuple[dict, dict]:
    interval = P.DATASETS[dataset][1]
    step = C.INTERVAL_MS[interval]
    parts = [B.read_zip_fast(ddir / "raw" / P.monthly_path(dataset, symbol, m)) for m in months]
    arr = np.concatenate(parts) if parts else np.zeros((0, 11))
    ot = arr[:, 0].astype(np.int64)
    if np.any(ot >= int(C.FINAL_TEST_START.timestamp() * 1000)):
        raise SystemExit(f"{symbol} {dataset}: bars in the frozen final test period")
    ok = ((ot - C.T0_MS) % step == 0) & (ot >= C.T0_MS)
    st = {"rows": int(ot.size), "misaligned": int((~ok).sum())}
    arr, ot = arr[ok], ot[ok]
    idx = (ot - C.T0_MS) // step
    ok = idx < n_bars
    st["after_end"] = int((~ok).sum())
    arr, idx = arr[ok], idx[ok]
    _, first = np.unique(idx, return_index=True)
    st["duplicates"] = int(idx.size - first.size)
    arr, idx = arr[first], idx[first]
    out = {}
    for f in fields:
        col = np.full(n_bars, np.nan)
        col[idx] = arr[:, B.FIELD_COL[f]]
        out[f] = col
    return out, st


def load_funding(ddir: Path, symbol: str, months: list[str]) -> tuple[np.ndarray, dict]:
    """[events, 4]: funding_time (on the hour), calc_time, interval_h, rate; and stats.
    Missing intervals (older files) are inferred from the spacing to the previous event."""
    parts = [P.read_funding_zip(ddir / "raw" / P.monthly_path("funding", symbol, m))
             for m in months]
    a = np.concatenate(parts) if parts else np.zeros((0, 3))
    a = a[np.argsort(a[:, 0], kind="stable")]
    calc = a[:, 0].astype(np.int64)
    snapped = P.snap_funding_times(calc)
    _, first = np.unique(snapped, return_index=True)
    st = {"events": int(calc.size), "duplicates": int(calc.size - first.size),
          "max_offset_ms": int(np.abs(calc - snapped).max()) if calc.size else 0}
    a, calc, snapped = a[first], calc[first], snapped[first]
    iv = a[:, 1].copy()
    src = np.where(np.isfinite(iv), 0, 1)  # 0 published, 1 inferred
    gap = np.r_[np.nan, np.diff(snapped) / HOUR]
    iv = np.where(np.isfinite(iv), iv, gap)
    st["interval_inferred"] = int(src.sum())
    if np.any(snapped >= int(C.FINAL_TEST_START.timestamp() * 1000)):
        raise SystemExit(f"{symbol}: funding in the frozen final test period")
    return np.stack([snapped, calc, iv, a[:, 2], src], 1), st


def interval_history(ev: np.ndarray) -> list[list]:
    """[[first funding time, interval_h, source], ...] each time the interval changes."""
    out = []
    prev = None
    for t, iv, src in zip(ev[:, 0], ev[:, 2], ev[:, 4]):
        key = None if not np.isfinite(iv) else float(iv)
        if key != prev:
            out.append([B_iso(int(t)), key, "published" if src == 0 else "inferred"])
            prev = key
    return out


def B_iso(ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M", time.gmtime(ms / 1000))


def load_oi(ddir: Path, symbol: str, days: list[str]) -> np.ndarray:
    parts = [P.read_metrics_zip(ddir / "raw" / P.metrics_path(symbol, d)) for d in days]
    a = np.concatenate(parts) if parts else np.zeros((0, 3))
    a = a[np.argsort(a[:, 0], kind="stable")]
    if a.size:
        _, first = np.unique(a[:, 0], return_index=True)
        a = a[first]
    return a


def load_contract(args):
    ddir, sym, lst, n_h = args
    kl, st1 = load_klines(ddir, "klines_1h", sym, lst["klines_1h"].get(sym, []), n_h)
    mk, stm = load_klines(ddir, "mark_1h", sym, lst["mark_1h"].get(sym, []), n_h, OHLC)
    pr, stp = load_klines(ddir, "premium_1h", sym, lst["premium_1h"].get(sym, []), n_h, OHLC)
    fu, stf = load_funding(ddir, sym, lst["funding"].get(sym, []))
    oi = load_oi(ddir, sym, lst.get("metrics", {}).get(sym, []))
    return sym, kl, mk, pr, fu, oi, {"klines_1h": st1, "mark_1h": stm, "premium_1h": stp,
                                     "funding": stf, "oi_snapshots": int(oi.shape[0])}


def load_5m(args):
    ddir, sym, months, n5 = args
    kl, st = load_klines(ddir, "klines_5m", sym, months, n5)
    return sym, kl, st


def match_segments(spot_close: np.ndarray, spot_ep: np.ndarray, perp_close: np.ndarray,
                   perp_ep: np.ndarray, mult: float) -> list[dict]:
    """Every (spot episode, perp episode) with common hours, and whether prices say they are the
    same token: median |log(P / (mult S))| <= MATCH_TOL over >= MATCH_MIN_HOURS common hours."""
    out = []
    both = (spot_ep >= 0) & (perp_ep >= 0)
    pairs = np.unique(np.stack([spot_ep[both], perp_ep[both]], 1), axis=0) if both.any() \
        else np.zeros((0, 2), int)
    for es, ep in pairs.tolist():
        span = (spot_ep == es) & (perp_ep == ep)
        common = span & np.isfinite(spot_close) & np.isfinite(perp_close)
        n = int(common.sum())
        med = float(np.median(np.abs(np.log(perp_close[common] / (mult * spot_close[common]))))) \
            if n else float("nan")
        hours = np.nonzero(span)[0]
        out.append({"spot_episode": int(es), "perp_episode": int(ep), "common_hours": n,
                    "median_abs_log_ratio": round(med, 6) if n else None,
                    "matched": bool(n >= P.MATCH_MIN_HOURS and med <= P.MATCH_TOL),
                    "first_hour": int(hours[0]), "last_hour": int(hours[-1])})
    return out


def iso_h(h: int) -> str:
    return B_iso(C.T0_MS + int(h) * HOUR)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--features-md", action="store_true")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--no-5m", action="store_true", help="skip the 5-minute tables (tests)")
    ap.add_argument("--no-oi", action="store_true", help="ignore open interest (metrics)")
    a = ap.parse_args(argv)
    if a.features_md:
        B.write_features_md()
        print("wrote FEATURES.md")
        return
    t_start = time.time()
    ddir = a.data_dir or C.data_dir()
    sdense = ddir / "panel" / "dense"
    out = ddir / "panel" / "perp"
    dense = out / "dense"
    dense.mkdir(parents=True, exist_ok=True)
    smeta = json.loads((sdense / "meta.json").read_text())
    last = smeta["last_month"]
    C.assert_before_final_test(last)
    symbols = smeta["symbols"]
    n_h, n_5 = smeta["n_hours"], smeta["n_5m"]
    s_close = np.load(sdense / "h_close.npy")
    s_ep = np.load(sdense / "h_episode.npy").astype(np.int32)
    raw = ddir / "raw" / "perp"
    cand = json.loads((raw / "candidates.json").read_text())
    lst = {ds: json.loads((raw / f"listing_{ds}.json").read_text())["months"]
           for ds in list(P.DATASETS)}
    mpath = raw / f"listing_{P.METRICS}.json"
    lst["metrics"] = json.loads(mpath.read_text())["months"] if mpath.exists() and not a.no_oi \
        else {}
    contracts = cand["fetch"]
    report: dict = {"last_month": last, "spot_columns": len(symbols), "contracts": len(contracts)}

    # 1. Contracts: hourly klines, mark, premium, funding, open interest.
    C_ = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for sym, kl, mk, pr, fu, oi, st in ex.map(
                load_contract, [(ddir, s, lst, n_h) for s in contracts]):
            C_[sym] = {"kl": kl, "mk": mk, "pr": pr, "fu": fu, "oi": oi, "st": st}
    report["load"] = {
        "klines_1h_rows": sum(c["st"]["klines_1h"]["rows"] for c in C_.values()),
        "klines_1h_duplicates": sum(c["st"]["klines_1h"]["duplicates"] for c in C_.values()),
        "klines_1h_misaligned": sum(c["st"]["klines_1h"]["misaligned"] for c in C_.values()),
        "mark_1h_rows": sum(c["st"]["mark_1h"]["rows"] for c in C_.values()),
        "premium_1h_rows": sum(c["st"]["premium_1h"]["rows"] for c in C_.values()),
        "funding_events": sum(c["st"]["funding"]["events"] for c in C_.values()),
        "funding_duplicates": sum(c["st"]["funding"]["duplicates"] for c in C_.values()),
        "funding_max_offset_ms": max(c["st"]["funding"]["max_offset_ms"] for c in C_.values()),
        "funding_interval_inferred": sum(c["st"]["funding"]["interval_inferred"]
                                         for c in C_.values()),
        "oi_snapshots": sum(c["st"]["oi_snapshots"] for c in C_.values()),
    }
    print(f"contracts loaded ({time.time() - t_start:.0f}s): {report['load']}")

    # 2. Perp listing episodes (causal, the spot rule) and the point-in-time universe.
    # A bar counts as presence only if it has trades: the archive keeps publishing flat,
    # zero-trade bars for months or years after some contracts stop trading (FTTUSDT from
    # 2022-11-14 to the end, 28 contracts in all; decision 2026-12-17, DATA.md).
    traded = {s: np.isfinite(C_[s]["kl"]["close"]) & (C_[s]["kl"]["trades"] > 0)
              for s in contracts}
    report["zero_trade_bars_1h"] = int(sum(
        (np.isfinite(C_[s]["kl"]["close"]) & ~traded[s]).sum() for s in contracts))
    p_ep = {s: F.episodes_from_presence(traded[s]) for s in contracts}
    for s in contracts:  # dense and feature prices: a zero-trade bar has no price
        C_[s]["kl_raw"] = dict(C_[s]["kl"])  # the parquet keeps the bars as published
        for f in KFIELDS:
            C_[s]["kl"][f] = np.where(traded[s], C_[s]["kl"][f], np.nan)
    end_h = n_h - 1
    contracts_info = {}
    for s in contracts:
        pres = np.nonzero(traded[s])[0]
        eps = []
        for e in range(int(p_ep[s].max()) + 1 if pres.size else 0):
            hrs = pres[p_ep[s][pres] == e]
            eps.append({"episode": e, "first_bar": iso_h(hrs[0]), "last_bar": iso_h(hrs[-1]),
                        "status": "listed" if end_h - hrs[-1] <= F.EPISODE_GAP_HOURS
                        else "delisted"})
        fu = C_[s]["fu"]
        contracts_info[s] = {
            "episodes": eps,
            "funding_events": int(fu.shape[0]),
            "funding_first": B_iso(int(fu[0, 0])) if fu.shape[0] else None,
            "funding_last": B_iso(int(fu[-1, 0])) if fu.shape[0] else None,
            "funding_interval_history": interval_history(fu),
            "mark_first": iso_h(np.nonzero(~np.isnan(C_[s]["mk"]["close"]))[0][0])
            if np.isfinite(C_[s]["mk"]["close"]).any() else None,
            "premium_first": iso_h(np.nonzero(~np.isnan(C_[s]["pr"]["close"]))[0][0])
            if np.isfinite(C_[s]["pr"]["close"]).any() else None,
            "oi_first": B_iso(int(C_[s]["oi"][0, 0])) if C_[s]["oi"].shape[0] else None,
        }

    segments = []  # global joined-segment table
    per_spot = {}
    jid = np.full((n_h, len(symbols)), -1, dtype=np.int32)
    for j, s in enumerate(symbols):
        entry = {"candidates": [], "segments": []}
        for psym, mult in cand["candidates"].get(s, []):
            for m in match_segments(s_close[:, j].astype(np.float64), s_ep[:, j],
                                    C_[psym]["kl"]["close"], p_ep[psym], mult):
                entry["candidates"].append({"perp": psym, "mult": mult, **m,
                                            "first_hour": iso_h(m["first_hour"]),
                                            "last_hour": iso_h(m["last_hour"])})
                if not m["matched"]:
                    continue
                span = (s_ep[:, j] == m["spot_episode"]) & (p_ep[psym] == m["perp_episode"])
                if np.any(span & (jid[:, j] >= 0)):
                    raise SystemExit(f"{s}: two perpetuals match the same hours")
                k = len(segments)
                jid[span, j] = k
                seg = {"segment": k, "spot": s, "spot_episode": m["spot_episode"], "perp": psym,
                       "perp_episode": m["perp_episode"], "mult": mult,
                       "first_hour": iso_h(m["first_hour"]), "last_hour": iso_h(m["last_hour"]),
                       "hours": int(span.sum()),
                       "median_abs_log_ratio": m["median_abs_log_ratio"],
                       "perp_status": contracts_info[psym]["episodes"][m["perp_episode"]]["status"]}
                segments.append(seg)
                entry["segments"].append(k)
        per_spot[s] = entry
    matched_spot = sorted({g["spot"] for g in segments})
    report["universe"] = {
        "spot_pairs_with_candidate": len(cand["candidates"]),
        "spot_pairs_matched": len(matched_spot),
        "spot_pairs_without_perpetual": sorted(set(symbols) - set(matched_spot)),
        "joined_segments": len(segments),
        "delisted_perp_segments": sum(g["perp_status"] == "delisted" for g in segments),
        "rejected_candidate_episodes": sum(not c["matched"] for e in per_spot.values()
                                           for c in e["candidates"]),
        "joined_hours": int((jid >= 0).sum()),
    }
    print(f"universe: {report['universe']}")

    # 3. Dense arrays per spot column (prices per spot unit), funding on the grid, features.
    def per_col(fn, dtype=np.float32, fill=np.nan):
        arr = np.full((n_h, len(symbols)), fill, dtype=dtype)
        for g in segments:
            j = symbols.index(g["spot"])
            span = jid[:, j] == g["segment"]
            arr[span, j] = fn(g)[span]
        return arr

    dn = {}
    for f in ("open", "high", "low", "close"):
        dn[f"p_{f}"] = per_col(lambda g, f=f: C_[g["perp"]]["kl"][f] / g["mult"])
    dn["p_volume"] = per_col(lambda g: C_[g["perp"]]["kl"]["volume"] * g["mult"])
    dn["p_quote_volume"] = per_col(lambda g: C_[g["perp"]]["kl"]["quote_volume"])
    dn["p_trades"] = per_col(lambda g: C_[g["perp"]]["kl"]["trades"])
    for f in OHLC:
        dn[f"p_mark_{f}"] = per_col(lambda g, f=f: C_[g["perp"]]["mk"][f] / g["mult"])
    dn["p_premium_close"] = per_col(lambda g: C_[g["perp"]]["pr"]["close"])
    grids = {}
    for s in contracts:
        fu = C_[s]["fu"]
        grids[s] = PF.funding_on_grid(fu[:, 0], fu[:, 3], fu[:, 2], n_h, C.T0_MS)
    dn["p_funding_rate"] = per_col(lambda g: grids[g["perp"]][0])
    dn["p_funding_interval"] = per_col(lambda g: grids[g["perp"]][1])
    oi_log = {s: PF.oi_asof(C_[s]["oi"][:, 0], C_[s]["oi"][:, 2], n_h, C.T0_MS)
              if C_[s]["oi"].shape[0] else np.full(n_h, np.nan) for s in contracts}
    dn["p_oi_value_log"] = per_col(lambda g: oi_log[g["perp"]])
    dn["p_segment"] = jid.astype(np.int16)
    # Causal perp listing episode of the matched contract (exit flags in envs_carry).
    dn["p_episode"] = per_col(lambda g: p_ep[g["perp"]].astype(np.float64), np.int16, -1)

    feats = np.full((n_h, len(symbols), len(PF.NAMES)), np.nan, dtype=np.float32)
    for j in range(len(symbols)):
        if not (jid[:, j] >= 0).any():
            continue
        feats[:, j, :] = PF.column_features(
            jid[:, j], s_close[:, j].astype(np.float64), dn["p_close"][:, j].astype(np.float64),
            dn["p_mark_close"][:, j].astype(np.float64),
            dn["p_premium_close"][:, j].astype(np.float64),
            dn["p_quote_volume"][:, j].astype(np.float64),
            dn["p_funding_rate"][:, j].astype(np.float64),
            dn["p_funding_interval"][:, j].astype(np.float64),
            dn["p_oi_value_log"][:, j].astype(np.float64))
    print(f"features done ({time.time() - t_start:.0f}s)")
    for k, v in dn.items():
        np.save(dense / f"{k}.npy", v)
    np.save(dense / "p_features.npy", feats)
    inside = jid >= 0
    report["joined_coverage"] = {
        "perp_bar_missing_in_segment": int((inside & np.isnan(dn["p_close"])).sum()),
        "spot_bar_missing_in_segment": int((inside & np.isnan(s_close)).sum()),
        "mark_missing_in_segment": int((inside & np.isnan(dn["p_mark_close"])).sum()),
        "premium_missing_in_segment": int((inside & np.isnan(dn["p_premium_close"])).sum()),
        "funding_events_in_segments": int((inside & np.isfinite(dn["p_funding_rate"])).sum()),
    }
    report["feature_coverage_non_nan"] = {
        n: float(np.mean(~np.isnan(feats[:, :, k][inside]))) for k, n in enumerate(PF.NAMES)}
    fr = dn["p_funding_rate"][inside]
    fr = fr[np.isfinite(fr)]
    iv = dn["p_funding_interval"][inside]
    iv = iv[np.isfinite(iv)]
    report["funding_in_segments"] = {
        "events": int(fr.size),
        "interval_hours_counts": {str(int(k)): int(v) for k, v in
                                  zip(*np.unique(iv, return_counts=True))},
        "share_positive": float(np.mean(fr > 0)), "share_zero": float(np.mean(fr == 0)),
        "share_negative": float(np.mean(fr < 0)),
    }

    # 4. 5-minute perp bars (per spot column, per spot unit) for later execution models.
    if not a.no_5m:
        c5 = {}
        with ProcessPoolExecutor(a.workers) as ex:
            for sym, kl, st in ex.map(load_5m, [(ddir, s, lst["klines_5m"].get(s, []), n_5)
                                                for s in contracts]):
                c5[sym] = kl
        jid5 = np.repeat(jid, 12, axis=0)
        for f, scale in (("close", "price"), ("volume", "base"), ("quote_volume", None)):
            arr = np.full((n_5, len(symbols)), np.nan, dtype=np.float32)
            for g in segments:
                j = symbols.index(g["spot"])
                span = jid5[:, j] == g["segment"]
                x = np.where(c5[g["perp"]]["trades"] > 0, c5[g["perp"]][f], np.nan)
                x = x / g["mult"] if scale == "price" else x * g["mult"] if scale == "base" else x
                arr[span, j] = x[span]
            np.save(dense / f"m5p_{f}.npy", arr)
        report["missing_5m_in_segments"] = int(
            (jid5 >= 0).sum() - np.isfinite(np.load(dense / "m5p_close.npy", mmap_mode="r")).sum())
        write_contract_table(out / "bars_perp_5m.parquet", contracts, c5, p_ep, 12, None)
        del c5
        print(f"5m done ({time.time() - t_start:.0f}s)")

    # 5. Long tables.
    write_contract_table(out / "bars_perp_1h.parquet", contracts,
                         {s: C_[s]["kl_raw"] for s in contracts}, p_ep, 1,
                         {s: (C_[s]["mk"], C_[s]["pr"]) for s in contracts})
    fu_rows = [(s, *r) for s in contracts for r in C_[s]["fu"].tolist()]
    pq.write_table(pa.table({
        "symbol": pa.array([r[0] for r in fu_rows], pa.string()),
        "funding_time": pa.array(np.array([int(r[1]) for r in fu_rows], dtype=np.int64).astype("datetime64[ms]"),
                                 pa.timestamp("ms", tz="UTC")),
        "calc_time_ms": pa.array([int(r[2]) for r in fu_rows], pa.int64()),
        "interval_h": pa.array([r[3] for r in fu_rows], pa.float64()),
        "rate": pa.array([r[4] for r in fu_rows], pa.float64()),
        "interval_source": pa.array(["published" if r[5] == 0 else "inferred" for r in fu_rows]),
    }), out / "funding.parquet", compression="zstd")
    oi_rows = [(s, r) for s in contracts for r in C_[s]["oi"].tolist()]
    pq.write_table(pa.table({
        "symbol": pa.array([r[0] for r in oi_rows], pa.string()),
        "create_time": pa.array(np.array([int(r[1][0]) for r in oi_rows], dtype=np.int64).astype("datetime64[ms]"),
                                pa.timestamp("ms", tz="UTC")),
        "sum_open_interest": pa.array([r[1][1] for r in oi_rows], pa.float64()),
        "sum_open_interest_value": pa.array([r[1][2] for r in oi_rows], pa.float64()),
    }), out / "oi_5m.parquet", compression="zstd")
    fdict = {n: feats[:, :, k] for k, n in enumerate(PF.NAMES)}
    B.write_long(out / "features_perp_1h.parquet", "1h", symbols,
                 {"close": {s: dn["p_close"][:, j] for j, s in enumerate(symbols)}},
                 jid, extra=fdict)

    meta = {
        "symbols": symbols, "t0": C.T0.isoformat(), "n_hours": n_h, "n_5m": n_5,
        "last_month": last, "features": list(PF.NAMES),
        "dense_1h": sorted(dn), "dense_5m": ["m5p_close", "m5p_volume", "m5p_quote_volume"],
        "prices": "per unit of the spot token (contract price / multiplier)",
        "segments": segments,
        "lags_s": {"kline": P.KLINE_LAG_S, "funding": P.FUNDING_LAG_S,
                   "metrics": P.METRICS_LAG_S},
        "spot_meta_sha256": C.sha256_file(sdense / "meta.json"),
        "perp_universe_sha256": None,
        "manifest_perp_sha256": C.sha256_file(C.HERE / "manifest_perp.json")
        if (C.HERE / "manifest_perp.json").exists() else None,
        "splits_sha256": C.sha256_file(C.HERE / "splits.json"),
    }
    uni = {
        "rule": "a spot pair of the panel (universe.json) is joined to a USDT perpetual of the "
                "same token on the hours where the spot pair's causal listing episode and the "
                "perpetual's causal listing episode overlap, if the median |log(perp close / "
                f"(multiplier x spot close))| over their common hours is <= {P.MATCH_TOL} with "
                f">= {P.MATCH_MIN_HOURS} common hours (perp.py, build_perp.py)",
        "candidate_names": "same base; 1000/10000/1000000/1M multiples; aliases "
                           + json.dumps(P.ALIASES),
        "listing": "first and last hourly trade bar of the contract on the source; a gap of more "
                   "than 168 hours starts a new episode (the spot rule, features.py)",
        "last_month": last,
        "segments": segments,
        "per_spot": per_spot,
        "contracts": contracts_info,
    }
    UNIVERSE.write_text(json.dumps(uni, indent=1) + "\n")
    meta["perp_universe_sha256"] = C.sha256_file(UNIVERSE)
    (dense / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    report["panel_files_sha256"] = {p.name: C.sha256_file(p) for p in sorted(out.glob("*.parquet"))}
    report["build_seconds"] = round(time.time() - t_start)
    REPORT.write_text(json.dumps(report, indent=1) + "\n")
    B.write_features_md()
    print(f"done in {time.time() - t_start:.0f}s")


def write_contract_table(path: Path, contracts: list[str], cols: dict, p_ep: dict, sub: int,
                         extra: dict | None) -> int:
    """Long table per contract: rows inside the contract's listing episodes (1h episodes,
    repeated 12x for 5-minute bars)."""
    step = HOUR // sub
    writer, rows = None, 0
    for s in contracts:
        ep = np.repeat(p_ep[s], sub) if sub > 1 else p_ep[s]
        keep = np.nonzero(ep >= 0)[0]
        if keep.size == 0:
            continue
        t = C.T0_MS + keep.astype(np.int64) * step
        data = {
            "ts": pa.array(t.astype("datetime64[ms]"), pa.timestamp("ms", tz="UTC")),
            "ts_avail": pa.array((t + step).astype("datetime64[ms]"), pa.timestamp("ms", tz="UTC")),
            "symbol": pa.array([s] * keep.size, pa.string()),
            "episode": pa.array(ep[keep].astype(np.int16)),
            "missing": pa.array(np.isnan(cols[s]["close"][keep])),
            "zero_trade": pa.array(cols[s]["trades"][keep] == 0),
        }
        for f in KFIELDS:
            data[f] = pa.array(cols[s][f][keep])
        if extra:
            mk, pr = extra[s]
            for f in OHLC:
                data[f"mark_{f}"] = pa.array(mk[f][keep])
            for f in OHLC:
                data[f"premium_{f}"] = pa.array(pr[f][keep])
        table = pa.table(data)
        if writer is None:
            writer = pq.ParquetWriter(path, table.schema, compression="zstd")
        writer.write_table(table)
        rows += keep.size
    if writer:
        writer.close()
    return rows


if __name__ == "__main__":
    main()
