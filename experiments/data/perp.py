"""Binance USDⓈ-M perpetual futures: what is downloaded, how each file is read, and how a perpetual
is matched to a spot pair of the panel (batch E4 preparation; issues #1, #8).

Shared by fetch_perp.py, build_perp.py, perp_features.py and the tests, as common.py is for spot.

Source: https://data.binance.vision/data/futures/um/ (public, no key). Monthly files:
  klines/<SYM>/<1h|5m>/<SYM>-<i>-YYYY-MM.zip           trade-price OHLCV (12 kline columns)
  markPriceKlines/<SYM>/1h/<SYM>-1h-YYYY-MM.zip         mark price OHLC (volume columns are 0)
  premiumIndexKlines/<SYM>/1h/<SYM>-1h-YYYY-MM.zip      premium index OHLC
  fundingRate/<SYM>/<SYM>-fundingRate-YYYY-MM.zip       calc_time, funding_interval_hours,
                                                        last_funding_rate (settled rates)
Daily files (open interest is only published as daily files):
  metrics/<SYM>/<SYM>-metrics-YYYY-MM-DD.zip            5-minute open interest snapshots
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np

import common as C

UM = "data/futures/um"
# Requested first month. The archive has nothing before 2020-01 (BTCUSDT's perpetual started
# 2019-09-08; its first monthly and daily files are 2020-01 / 2019-12-31): recorded, not filled.
START_MONTH = "2019-09"

DATASETS = {
    # name: (monthly prefix template, interval or None)
    "klines_1h": ("klines/{s}/1h", "1h"),
    "klines_5m": ("klines/{s}/5m", "5m"),
    "mark_1h": ("markPriceKlines/{s}/1h", "1h"),
    "premium_1h": ("premiumIndexKlines/{s}/1h", "1h"),
    "funding": ("fundingRate/{s}", None),
}
METRICS = "metrics"  # daily

# --- Matching a perpetual to a spot pair --------------------------------------------------------
# Contract names that quote a multiple of the spot token (1000SHIBUSDT = 1000 SHIB).
PREFIX_MULT = (("", 1.0), ("1000", 1e3), ("10000", 1e4), ("1000000", 1e6), ("1M", 1e6))
# Renamed contracts: the spot ticker and the perpetual's differ (decision 2026-12-17, DATA.md).
# LUNA2USDT is the perpetual of the token that took the LUNA spot ticker in 2022-05; BCHUSDT was
# the perpetual of Bitcoin Cash while its spot pair was named BCHABCUSDT (2019-11..2020-11).
ALIASES = {"LUNAUSDT": ("LUNA2USDT",), "BCHABCUSDT": ("BCHUSDT",)}
# A (spot episode, perp episode) pair is matched if the median absolute log ratio of the perp
# close to mult x spot close over their common hours is at most MATCH_TOL, with at least
# MATCH_MIN_HOURS common hours. Identity check only; it does not use returns.
MATCH_TOL = 0.02
MATCH_MIN_HOURS = 24

# --- Publication lags (seconds), see FEATURES.md --------------------------------------------------
KLINE_LAG_S = 0      # trade, mark and premium klines: published at the bar close, as spot
FUNDING_LAG_S = 60   # a settled rate is used from 1 minute after its funding time (conservative)
METRICS_LAG_S = 900  # open-interest snapshot used from 15 minutes after its create_time (assumed)
FUNDING_SNAP_S = 60  # funding times are on the hour up to a few ms; larger offsets raise


def candidates(spot_symbol: str, perp_symbols: set[str]) -> list[tuple[str, float]]:
    """(perp symbol, multiplier) candidates for a spot pair, before the price check."""
    base = spot_symbol[: -len(C.QUOTE)]
    out = [(p + base + C.QUOTE, m) for p, m in PREFIX_MULT if p + base + C.QUOTE in perp_symbols]
    out += [(a, 1.0) for a in ALIASES.get(spot_symbol, ()) if a in perp_symbols]
    return out


def is_perpetual(symbol: str) -> bool:
    """USDT-margined perpetual: quote USDT, no delivery date suffix (BTCUSDT_230331)."""
    return symbol.endswith(C.QUOTE) and "_" not in symbol


def monthly_path(dataset: str, symbol: str, month: str) -> str:
    tmpl, interval = DATASETS[dataset]
    d = tmpl.format(s=symbol)
    name = f"{symbol}-{interval}-{month}.zip" if interval else f"{symbol}-fundingRate-{month}.zip"
    return f"{UM}/monthly/{d}/{name}"


def monthly_prefix(dataset: str, symbol: str) -> str:
    return f"{UM}/monthly/{DATASETS[dataset][0].format(s=symbol)}/"


def metrics_path(symbol: str, day: str) -> str:
    return f"{UM}/daily/{METRICS}/{symbol}/{symbol}-metrics-{day}.zip"


def _csv_text(path: Path | bytes) -> str:
    raw = path if isinstance(path, bytes) else Path(path).read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one csv in zip, found {names}")
        return z.read(names[0]).decode()


def read_funding_zip(path: Path | bytes) -> np.ndarray:
    """[rows, 3] float64: calc_time (ms), funding_interval_hours, rate. Header optional.

    Early files may have no interval column (then NaN, inferred from the spacing in build)."""
    rows = []
    for ln in _csv_text(path).splitlines():
        if not ln or not ln[0].isdigit():
            continue
        f = ln.split(",")
        if len(f) == 3:
            rows.append((float(f[0]), float(f[1]), float(f[2])))
        elif len(f) == 2:
            rows.append((float(f[0]), np.nan, float(f[1])))
        else:
            raise ValueError(f"unexpected funding row {ln!r}")
    arr = np.array(rows, dtype=np.float64).reshape(-1, 3)
    t = arr[:, 0].astype(np.int64)
    arr[:, 0] = np.where(t > 10**15, t // 1000, t)
    return arr


def read_metrics_zip(path: Path | bytes) -> np.ndarray:
    """[rows, 3] float64: create_time (ms UTC), sum_open_interest (base), value (USDT)."""
    ts, oi, val = [], [], []
    for ln in _csv_text(path).splitlines():
        if not ln or not ln[0].isdigit():
            continue
        f = ln.split(",")
        ts.append(f[0].replace(" ", "T"))
        oi.append(float(f[2]) if f[2] else np.nan)
        val.append(float(f[3]) if f[3] else np.nan)
    t = np.array(ts, dtype="datetime64[ms]").astype(np.int64).astype(np.float64)
    return np.stack([t, np.array(oi, np.float64), np.array(val, np.float64)], 1).reshape(-1, 3)


def snap_funding_times(ms: np.ndarray) -> np.ndarray:
    """Funding times to the hour (Binance settles on the hour; files carry a few ms of jitter).
    Raises if any time is more than FUNDING_SNAP_S from the hour."""
    h = C.INTERVAL_MS["1h"]
    snapped = ((ms + h // 2) // h) * h
    off = np.abs(ms - snapped)
    if off.size and off.max() > FUNDING_SNAP_S * 1000:
        raise ValueError(f"funding time {int(ms[np.argmax(off)])} is {off.max()} ms off the hour")
    return snapped
