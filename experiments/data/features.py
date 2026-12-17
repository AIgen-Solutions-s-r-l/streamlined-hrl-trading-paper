"""Causal hourly features, one registry, and the lineage table (FEATURES.md) generated from it.

Timing convention. Hourly bar h covers [T0 + h, T0 + h + 1h). Its values are published by the
exchange at the bar close, T0 + h + 1h. With publication lag L (seconds), the feature row h is
*available* at  t_avail(h) = T0 + (h + 1) * 1h + L, and it reads only bars h' <= h. A decision taken
at t_avail(h) is executed from the first 5-minute bar that opens at or after t_avail(h).

Episodes. A pair's bars are split into listing episodes at gaps of more than 7 days (168 missing
hourly bars; delisting and relisting, e.g. a ticker reused for a different token). Episode
membership is causal: a bar belongs to the current episode while at most 168 bars are missing,
so an outage and the first week after a delisting look alike. No window crosses an episode start, so no value
is carried across a delisting. Missing bars inside an episode stay NaN and are counted by
`missing_24h`; they are never filled.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

PUBLICATION_LAG_S = 0  # exchange klines: published at bar close; see FEATURES.md
EPISODE_GAP_HOURS = 7 * 24
TREND_BAND = 0.10  # item B proposal: neutral band of +-10% on the trailing 90-day return


@dataclass(frozen=True)
class Feature:
    name: str
    inputs: str
    window: str
    min_obs: str
    definition: str
    unit: str


REGISTRY: tuple[Feature, ...] = (
    Feature("ret_1h", "close", "2 bars", "2", "log(c[h] / c[h-1])", "log return"),
    Feature("ret_24h", "close", "25 bars", "both ends", "log(c[h] / c[h-24])", "log return"),
    Feature("ret_168h", "close", "169 bars", "both ends", "log(c[h] / c[h-168])", "log return"),
    Feature("ret_90d", "close", "2161 bars", "both ends", "log(c[h] / c[h-2160])", "log return"),
    Feature("vol_24h", "ret_1h", "24 bars", "20", "sample std of ret_1h", "per hour"),
    Feature("vol_168h", "ret_1h", "168 bars", "144", "sample std of ret_1h", "per hour"),
    Feature("sigma_1d_30d", "ret_1h", "720 bars", "600", "std of ret_1h x sqrt(24)", "per day"),
    Feature("park_24h", "high, low", "24 bars", "20",
            "sqrt(mean(log(H/L)^2) / (4 log 2)) (Parkinson)", "per hour"),
    Feature("dvol_24h", "quote_volume", "24 bars", "20", "log(1 + mean(qv) x 24)", "log USDT"),
    Feature("adv_30d", "quote_volume", "720 bars", "600", "mean(qv) x 24", "USDT per day"),
    Feature("taker_imb_24h", "taker_buy_quote, quote_volume", "24 bars", "20",
            "sum(taker buy qv) / sum(qv) - 0.5", "fraction"),
    Feature("missing_24h", "presence", "24 bars", "0", "number of missing bars", "bars"),
    Feature("regime_trend", "ret_90d", "2161 bars", "as ret_90d",
            "+1 if exp(ret_90d)-1 > 0.10, -1 if < -0.10, else 0; NaN if ret_90d is NaN",
            "class"),
    Feature("regime_vol", "sigma_1d_30d", "episode to date", "1",
            "1 if sigma_1d_30d > median of sigma_1d_30d over the episode up to h, else 0",
            "class"),
    Feature("regime", "regime_trend, regime_vol", "-", "-",
            "2 x (regime_trend + 1) + regime_vol, in 0..5 (ELTRA's six trend x volatility "
            "classes; mapping to the simulator states is item M2)", "class"),
    Feature("pit_rank", "daily quote volume of all candidates (universe.json)", "30 days before "
            "the month start", "see universe.py",
            "rank 1..20 in the point-in-time top 20 of the last month start <= t_avail(h), "
            "valid only in the listing episode that held it at the month start; 0 otherwise "
            "(as-of join on the month start)", "rank"),
)
NAMES = tuple(f.name for f in REGISTRY)


def episodes_from_presence(present: np.ndarray, gap: int = EPISODE_GAP_HOURS) -> np.ndarray:
    """Causal episode id per bar (-1 outside episodes), from presence up to each bar only.

    An episode ends after more than `gap` consecutive missing bars (the daily rule of
    universe.py, more than 7 missing days, in hours). An observed bar starts a new episode if
    more than `gap` bars are missing before it. A missing bar belongs to the episode of the last
    observed bar while at most `gap` bars are missing, else to none. Whether a gap is an outage or
    a delisting is therefore not known while it lasts: features and eligibility treat both alike
    for up to `gap` bars."""
    T = present.shape[0]
    t = np.arange(T)
    last = np.maximum.accumulate(np.where(present, t, -1))
    prev = np.r_[-1, last[:-1]]  # last observed bar strictly before t
    new = present & ((prev < 0) | (t - prev - 1 > gap))
    ep_obs = np.cumsum(new) - 1  # episode of the last observed bar, valid where last >= 0
    ep = np.where(last >= 0, ep_obs[np.maximum(last, 0)], -1)
    return np.where((last >= 0) & (t - last <= gap), ep, -1).astype(np.int32)


def _roll(x: np.ndarray, w: int, mp: int, how: str) -> np.ndarray:
    r = pd.Series(x).rolling(w, min_periods=mp)
    return getattr(r, how)().to_numpy() if how != "std" else r.std(ddof=1).to_numpy()


def _lagdiff(lc: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(lc, np.nan)
    out[k:] = lc[k:] - lc[:-k]
    return out


def episode_features(close, high, low, qv, tbq) -> dict[str, np.ndarray]:
    """Features for one listing episode (1-D float arrays, NaN = missing bar)."""
    lc = np.log(close)
    r1 = _lagdiff(lc, 1)
    f = {
        "ret_1h": r1,
        "ret_24h": _lagdiff(lc, 24),
        "ret_168h": _lagdiff(lc, 168),
        "ret_90d": _lagdiff(lc, 2160),
        "vol_24h": _roll(r1, 24, 20, "std"),
        "vol_168h": _roll(r1, 168, 144, "std"),
        "sigma_1d_30d": _roll(r1, 720, 600, "std") * math.sqrt(24),
        "park_24h": np.sqrt(_roll(np.log(high / low) ** 2, 24, 20, "mean") / (4 * math.log(2))),
        "dvol_24h": np.log1p(_roll(qv, 24, 20, "mean") * 24),
        "adv_30d": _roll(qv, 720, 600, "mean") * 24,
    }
    sq = _roll(qv, 24, 20, "sum")
    with np.errstate(invalid="ignore", divide="ignore"):
        f["taker_imb_24h"] = np.where(sq > 0, _roll(tbq, 24, 20, "sum") / sq - 0.5, np.nan)
    f["missing_24h"] = _roll(np.isnan(close).astype(float), 24, 1, "sum")
    g = np.expm1(f["ret_90d"])
    trend = np.where(g > TREND_BAND, 1.0, np.where(g < -TREND_BAND, -1.0, 0.0))
    f["regime_trend"] = np.where(np.isnan(g), np.nan, trend)
    s = f["sigma_1d_30d"]
    med = pd.Series(s).expanding(min_periods=1).median().to_numpy()
    f["regime_vol"] = np.where(np.isnan(s), np.nan, (s > med).astype(float))
    f["regime"] = 2 * (f["regime_trend"] + 1) + f["regime_vol"]
    return f


def asset_features(close, high, low, qv, tbq, pit_rank) -> np.ndarray:
    """[T, F] float32 features for one asset on the dense hourly grid; NaN outside episodes."""
    T = close.shape[0]
    out = np.full((T, len(NAMES)), np.nan, dtype=np.float32)
    ep = episodes_from_presence(~np.isnan(close))
    for k in range(ep.max() + 1):
        sl = np.nonzero(ep == k)[0]
        a, b = sl[0], sl[-1] + 1
        f = episode_features(close[a:b], high[a:b], low[a:b], qv[a:b], tbq[a:b])
        for j, n in enumerate(NAMES[:-1]):
            out[a:b, j] = f[n]
        out[a:b, -1] = pit_rank[a:b]
    return out


def asof_index(query_ts: np.ndarray, avail_ts: np.ndarray) -> np.ndarray:
    """Index of the last row with avail_ts <= query_ts (avail_ts sorted ascending), -1 if none."""
    if np.any(np.diff(avail_ts) < 0):
        raise ValueError("avail_ts must be sorted")
    return np.searchsorted(avail_ts, query_ts, side="right") - 1


def lineage_markdown() -> str:
    lines = [
        "# Feature lineage (generated by `build.py --features-md`; do not edit by hand)",
        "",
        __doc__.strip().replace("\n\n", "\n\n"),
        "",
        f"Publication lag L = {PUBLICATION_LAG_S} s for all kline-derived features: the archive "
        "on data.binance.vision holds the same bars the exchange publishes at each bar close. "
        "Latency between that close and the first fill is modelled in the environment "
        "(`exec_delay_5m`, default 0, sensitivity 1-2 bars as in item B), not by shifting "
        "features.",
        "",
        "Source of every input: `bars_1h.parquet` (Binance spot klines, `manifest.json`), except "
        "`pit_rank` (`universe.json`, built from the 1d klines of all candidates). Every row "
        "*h* reads bars *h' <= h* of the same listing episode only. Verified by "
        "`tests/test_features.py` (future rows shuffled; truncation).",
        "",
        "| Feature | Inputs | Window | Min. observations | Definition | Unit | Lag |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in REGISTRY:
        lag = "0 bars (+ month-start as-of)" if f.name == "pit_rank" else "0 bars"
        lines.append(f"| `{f.name}` | {f.inputs} | {f.window} | {f.min_obs} | {f.definition} | "
                     f"{f.unit} | {lag} |")
    lines += [
        "",
        "Raw bar columns in the panel (`bars_1h.parquet`, `bars_5m.parquet`): open, high, low, "
        "close, volume (base units), quote_volume (USDT), trades, taker_buy_base, "
        "taker_buy_quote, with `ts` (bar open, UTC), `ts_avail` (bar close + L), `episode` and "
        "`missing`. Derived in the environment only: 5-minute VWAP = quote_volume / volume "
        "(undefined, and not tradable, when volume is 0).",
        "",
    ]
    return "\n".join(lines)
