"""Build the clean panel (Parquet) and the dense arrays the replay environment loads.

    uv run python build.py                # panel + features + dense arrays + build_report.json
    uv run python build.py --features-md  # regenerate FEATURES.md only

Inputs: the verified zips under $HRL_DATA_DIR/raw (fetch.py), universe.json, manifest.json.
Outputs, in $HRL_DATA_DIR/panel (not in git):
  bars_1h.parquet, bars_5m.parquet  long format, one row per (symbol, bar) inside a listing
                                    episode; missing bars are rows with NaN values and missing=True
  features_1h.parquet               causal features (features.py), keyed by ts_avail
  dense/                            float32 [time, asset] arrays + meta.json for envs_real
and experiments/data/build_report.json (committed: counts and checks, no market data).

Rules: UTC event time on a fixed grid from 2018-01-01; a bar is placed at its open time and is
available at its close; no forward fill anywhere in the panel; no price adjustment (spot pairs
have no splits or dividends; redenominations appear as new symbols and are not chained); bars at
or after the frozen final test start are refused.
"""
from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import common as C
import features as F

FIELDS = ("open", "high", "low", "close", "volume", "quote_volume", "trades",
          "taker_buy_base", "taker_buy_quote")
# Column of each field in common.KLINE_COLUMNS (0 is open_time, 6 close_time, 11 dropped).
FIELD_COL = {f: C.KLINE_COLUMNS.index(f) for f in FIELDS}
DENSE_1H = ("open", "high", "low", "close", "volume", "quote_volume", "trades")
DENSE_5M = ("close", "volume", "quote_volume")


def read_zip_fast(path: Path) -> np.ndarray:
    """As common.read_kline_zip, with pandas' C parser (same output)."""
    with zipfile.ZipFile(path) as z:
        (name,) = [n for n in z.namelist() if n.endswith(".csv")]
        raw = z.read(name)
    if not raw:
        return np.zeros((0, 11))
    skip = 0 if raw[:1].isdigit() else 1
    df = pd.read_csv(io.BytesIO(raw), header=None, skiprows=skip, usecols=range(11),
                     dtype=np.float64)
    arr = df.to_numpy()
    for c in (0, 6):
        t = arr[:, c].astype(np.int64)
        arr[:, c] = np.where(t > 10**15, t // 1000, t)
    return arr


def load_symbol(args) -> tuple[str, dict[str, np.ndarray], dict]:
    ddir, symbol, interval, months, n_bars = args
    step = C.INTERVAL_MS[interval]
    parts = [read_zip_fast(ddir / "raw" / C.kline_path(symbol, interval, m)) for m in months]
    arr = np.concatenate(parts) if parts else np.zeros((0, 11))
    ot = arr[:, 0].astype(np.int64)
    stats = {"rows": int(ot.size)}
    final_ms = int(C.FINAL_TEST_START.timestamp() * 1000)
    if np.any(ot >= final_ms):
        raise SystemExit(f"{symbol} {interval}: bars in the frozen final test period")
    ok = ((ot - C.T0_MS) % step == 0) & (ot >= C.T0_MS)
    stats["misaligned"] = int((~ok).sum())
    arr, ot = arr[ok], ot[ok]
    idx = (ot - C.T0_MS) // step
    ok = idx < n_bars
    stats["after_end"] = int((~ok).sum())
    arr, idx = arr[ok], idx[ok]
    _, first = np.unique(idx, return_index=True)  # duplicates: keep the first occurrence
    stats["duplicates"] = int(idx.size - first.size)
    arr, idx = arr[first], idx[first]
    out = {}
    for f in FIELDS:
        col = np.full(n_bars, np.nan)
        col[idx] = arr[:, FIELD_COL[f]]
        out[f] = col
    return symbol, out, stats


def hours_total(last: str) -> int:
    return (C.month_start_ms(C.next_month(last)) - C.T0_MS) // C.INTERVAL_MS["1h"]


def pit_rank_matrix(uni: dict, symbols: list[str], n_hours: int,
                    episode: np.ndarray | None = None) -> np.ndarray:
    """[T, A] point-in-time top-20 rank (0 = not a member), as-of on the month start.

    With `episode` ([T, A] causal listing episodes), a rank is valid only in the episode that
    held it at the month start (the bar before it), so a relisted ticker does not inherit it."""
    months = sorted(uni["pit_top20_by_month"])
    starts = np.array([C.month_start_ms(m) for m in months], dtype=np.int64)
    t_avail = C.T0_MS + (np.arange(n_hours, dtype=np.int64) + 1) * C.INTERVAL_MS["1h"] \
        + F.PUBLICATION_LAG_S * 1000
    which = F.asof_index(t_avail, starts)
    col = {s: j for j, s in enumerate(symbols)}
    table = np.zeros((len(months), len(symbols)), dtype=np.float32)
    for i, m in enumerate(months):
        for r, s in enumerate(uni["pit_top20_by_month"][m], 1):
            if s in col:
                table[i, col[s]] = r
    out = np.zeros((n_hours, len(symbols)), dtype=np.float32)
    has = which >= 0
    out[has] = table[which[has]]
    if episode is not None:
        # Hour whose close is the month start: the last bar before the rebalance.
        h_reb = (starts - C.T0_MS) // C.INTERVAL_MS["1h"] - 1
        ref = np.full((n_hours, len(symbols)), -2, dtype=np.int64)
        ok = has & (h_reb[np.maximum(which, 0)] >= 0)
        ref[ok] = episode[h_reb[which[ok]]]
        out = np.where((episode >= 0) & (episode == ref), out, 0.0).astype(np.float32)
    return out


def feature_job(args):
    j, cols, pit = args
    return j, F.asset_features(cols["close"], cols["high"], cols["low"], cols["quote_volume"],
                               cols["taker_buy_quote"], pit)


def ts_array(n: int, step: int, offset_ms: int = 0) -> pa.Array:
    t = C.T0_MS + np.arange(n, dtype=np.int64) * step + offset_ms
    return pa.array(t.astype("datetime64[ms]"), type=pa.timestamp("ms", tz="UTC"))


def write_long(path: Path, interval: str, symbols: list[str], cols: dict, episode: np.ndarray,
               extra: dict | None = None) -> int:
    """One row group per symbol; rows inside listing episodes only."""
    step = C.INTERVAL_MS[interval]
    n = episode.shape[0]
    ts_all = ts_array(n, step)
    avail_all = ts_array(n, step, step + F.PUBLICATION_LAG_S * 1000)
    writer, rows = None, 0
    for j, s in enumerate(symbols):
        keep = np.nonzero(episode[:, j] >= 0)[0]
        if keep.size == 0:
            continue
        data = {
            "ts": ts_all.take(pa.array(keep)),
            "ts_avail": avail_all.take(pa.array(keep)),
            "symbol": pa.array([s] * keep.size, type=pa.string()),
            "episode": pa.array(episode[keep, j].astype(np.int16)),
            "missing": pa.array(np.isnan(cols["close"][s][keep])),
        }
        if "trades" in cols:
            data["zero_trade"] = pa.array(cols["trades"][s][keep] == 0)
        for f, v in cols.items():
            data[f] = pa.array(v[s][keep])
        for f, v in (extra or {}).items():
            data[f] = pa.array(v[keep, j])
        table = pa.table(data)
        if writer is None:
            writer = pq.ParquetWriter(path, table.schema, compression="zstd")
        writer.write_table(table)
        rows += keep.size
    if writer:
        writer.close()
    return rows


def sha(path: Path) -> str:
    return C.sha256_file(path)


def consistency_5m_vs_1h(c1: dict, c5: dict, s: str) -> dict:
    """Aggregate complete hours of 5m bars and compare with the 1h bar of the same hour."""
    n = c1["close"][s].shape[0]
    q5 = c5["quote_volume"][s][: n * 12].reshape(n, 12)
    cl5 = c5["close"][s][: n * 12].reshape(n, 12)
    hi5 = c5["high"][s][: n * 12].reshape(n, 12)
    full = ~np.isnan(cl5).any(1) & ~np.isnan(c1["close"][s])
    if not full.any():
        return {"hours_compared": 0}
    d_close = np.abs(cl5[full, -1] / c1["close"][s][full] - 1)
    d_high = np.abs(hi5[full].max(1) / c1["high"][s][full] - 1)
    qv1 = c1["quote_volume"][s][full]
    with np.errstate(invalid="ignore", divide="ignore"):
        d_qv = np.abs(q5[full].sum(1) - qv1) / np.maximum(qv1, 1.0)
    return {"hours_compared": int(full.sum()),
            "close_mismatch": int((d_close > 1e-9).sum()),
            "high_mismatch": int((d_high > 1e-9).sum()),
            "quote_volume_rel_diff_gt_1e-6": int((d_qv > 1e-6).sum())}


def write_features_md() -> None:
    """FEATURES.md: the spot lineage (features.py) and the perpetual one (perp_features.py)."""
    import perp_features as PF

    (C.HERE / "FEATURES.md").write_text(F.lineage_markdown() + PF.lineage_markdown())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--features-md", action="store_true")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args(argv)
    if a.features_md:
        write_features_md()
        print("wrote FEATURES.md")
        return
    t_start = time.time()
    ddir = a.data_dir or C.data_dir()
    out = ddir / "panel"
    dense = out / "dense"
    dense.mkdir(parents=True, exist_ok=True)
    uni = json.loads((C.HERE / "universe.json").read_text())
    last = uni["last_month"]
    C.assert_before_final_test(last)
    symbols = [p["symbol"] for p in uni["panel"]]
    n_h = hours_total(last)
    n_5 = n_h * 12
    report: dict = {"last_month": last, "symbols": len(symbols), "hours": n_h, "bars_5m": n_5}

    cols: dict[str, dict] = {}
    for interval, n in (("1h", n_h), ("5m", n_5)):
        lst = json.loads((ddir / "raw" / f"listing_{interval}.json").read_text())["months"]
        jobs = [(ddir, s, interval, lst[s], n) for s in symbols]
        cols[interval] = {f: {} for f in FIELDS}
        st = {}
        with ProcessPoolExecutor(a.workers) as ex:
            for s, arrs, stats in ex.map(load_symbol, jobs):
                for f in FIELDS:
                    cols[interval][f][s] = arrs[f]
                st[s] = stats
        report[f"load_{interval}"] = {k: int(sum(v[k] for v in st.values()))
                                      for k in next(iter(st.values()))}
        print(f"loaded {interval}: {report[f'load_{interval}']} ({time.time() - t_start:.0f}s)")

    # Listing episodes from hourly presence; 5-minute bars inherit their hour's episode.
    ep1 = np.stack([F.episodes_from_presence(~np.isnan(cols["1h"]["close"][s])) for s in symbols], 1)
    ep5 = np.repeat(ep1, 12, axis=0)
    orphan5 = sum(int((~np.isnan(cols["5m"]["close"][s]) & (ep5[:, j] < 0)).sum())
                  for j, s in enumerate(symbols))
    report["episodes"] = {s: int(ep1[:, j].max() + 1) for j, s in enumerate(symbols)
                          if ep1[:, j].max() > 0}
    report["orphan_5m_bars_outside_hourly_episodes"] = orphan5
    report["missing_1h_inside_episodes"] = int(sum(
        (np.isnan(cols["1h"]["close"][s]) & (ep1[:, j] >= 0)).sum() for j, s in enumerate(symbols)))
    report["missing_5m_inside_episodes"] = int(sum(
        (np.isnan(cols["5m"]["close"][s]) & (ep5[:, j] >= 0)).sum() for j, s in enumerate(symbols)))
    cons = {s: consistency_5m_vs_1h(cols["1h"], cols["5m"], s) for s in symbols}
    report["check_5m_aggregates_vs_1h"] = {
        k: int(sum(v.get(k, 0) for v in cons.values()))
        for k in ("hours_compared", "close_mismatch", "high_mismatch",
                  "quote_volume_rel_diff_gt_1e-6")}
    print(f"episodes/consistency done ({time.time() - t_start:.0f}s): "
          f"{report['check_5m_aggregates_vs_1h']}")

    # Features
    pit = pit_rank_matrix(uni, symbols, n_h, ep1)
    feats = np.full((n_h, len(symbols), len(F.NAMES)), np.nan, dtype=np.float32)
    fjobs = [(j, {k: cols["1h"][k][s] for k in ("close", "high", "low", "quote_volume",
                                                  "taker_buy_quote")}, pit[:, j])
             for j, s in enumerate(symbols)]
    with ProcessPoolExecutor(a.workers) as ex:
        for j, fx in ex.map(feature_job, fjobs):
            feats[:, j, :] = fx
    print(f"features done ({time.time() - t_start:.0f}s)")

    # Parquet panel
    rows1 = write_long(out / "bars_1h.parquet", "1h", symbols, cols["1h"], ep1)
    rows5 = write_long(out / "bars_5m.parquet", "5m", symbols, cols["5m"], ep5)
    fdict = {n: feats[:, :, k] for k, n in enumerate(F.NAMES)}
    rowsf = write_long(out / "features_1h.parquet", "1h", symbols,
                       {"close": cols["1h"]["close"]}, ep1, extra=fdict)
    report["parquet_rows"] = {"bars_1h": rows1, "bars_5m": rows5, "features_1h": rowsf}
    print(f"parquet done ({time.time() - t_start:.0f}s): {report['parquet_rows']}")

    # Dense arrays for envs_real (float32, NaN = no bar; nothing filled)
    for f in DENSE_1H:
        np.save(dense / f"h_{f}.npy", np.stack([cols["1h"][f][s] for s in symbols], 1)
                .astype(np.float32))
    np.save(dense / "h_episode.npy", ep1.astype(np.int16))
    np.save(dense / "h_features.npy", feats)
    for f in DENSE_5M:
        np.save(dense / f"m5_{f}.npy", np.stack([cols["5m"][f][s] for s in symbols], 1)
                .astype(np.float32))
    meta = {
        "symbols": symbols, "t0": C.T0.isoformat(), "n_hours": n_h, "n_5m": n_5,
        "last_month": last, "publication_lag_s": F.PUBLICATION_LAG_S,
        "features": list(F.NAMES),
        "dense_1h": list(DENSE_1H), "dense_5m": list(DENSE_5M),
        "top60": uni["top60"], "pit_top20_union": uni["pit_top20_union"],
        "universe_sha256": sha(C.HERE / "universe.json"),
        "manifest_sha256": sha(C.HERE / "manifest.json") if (C.HERE / "manifest.json").exists()
        else None,
        "splits_sha256": sha(C.HERE / "splits.json"),
    }
    (dense / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    # Survivorship: delisted pairs and the rows they contribute
    delisted = [p for p in uni["panel"] if p["status"] == "delisted"]
    report["delisted_in_panel"] = len(delisted)
    report["feature_coverage_non_nan"] = {
        n: float(np.mean(~np.isnan(feats[:, :, k][ep1 >= 0]))) for k, n in enumerate(F.NAMES)}
    report["panel_files_sha256"] = {p.name: sha(p) for p in sorted(out.glob("*.parquet"))}
    report["build_seconds"] = round(time.time() - t_start)
    (C.HERE / "build_report.json").write_text(json.dumps(report, indent=1) + "\n")
    write_features_md()
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
