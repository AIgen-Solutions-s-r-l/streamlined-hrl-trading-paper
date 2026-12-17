"""Causal hourly features of the perpetual matched to each spot pair (batch E4 preparation).

Timing (as features.py). Hourly bar h covers [T0 + h, T0 + h + 1h); feature row h is available at
t_avail(h) = T0 + (h + 1) h. Trade, mark and premium-index klines are published at the bar close
(lag 0, KLINE_LAG_S). A funding rate settled at funding time tau is used from tau + FUNDING_LAG_S
(60 s): the rate settled at the close of hour k (tau = T0 + (k + 1) h) enters row k + 1, not row k.
An open-interest snapshot taken at create_time is used from create_time + METRICS_LAG_S (15 min,
assumed; the archive does not state when snapshots become public) and only while it is at most
2 hours old.

Joined segments. A spot pair and a perpetual are joined only on the hours where the spot pair's
causal listing episode and the perpetual's causal listing episode are the two that were matched
(perp.py: same token, checked by prices; build_perp.py). No window crosses a segment start, so no
value is carried across a delisting, a relisting or a change of contract (LUNA -> LUNA2).
Perpetual prices are divided by the contract multiplier (1000SHIBUSDT / 1000), so every price is
per unit of the spot token. Missing bars stay NaN; nothing is filled.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import features as F
import perp as P

HOUR_S = 3600
OI_MAX_AGE_S = 2 * HOUR_S


@dataclass(frozen=True)
class Feature:
    name: str
    inputs: str
    window: str
    min_obs: str
    definition: str
    unit: str
    lag: str


REGISTRY: tuple[Feature, ...] = (
    Feature("basis_1h", "perp close, spot close", "1 bar", "both bars", "log(P[h] / S[h]), "
            "same open time (no as-of fill)", "log ratio", "0 bars"),
    Feature("basis_mark_1h", "mark close, spot close", "1 bar", "both bars",
            "log(M[h] / S[h])", "log ratio", "0 bars"),
    Feature("basis_mean_24h", "basis_1h", "24 bars", "20", "mean of basis_1h", "log ratio",
            "0 bars"),
    Feature("basis_mean_168h", "basis_1h", "168 bars", "144", "mean of basis_1h", "log ratio",
            "0 bars"),
    Feature("premium_1h", "premium index close", "1 bar", "1",
            "premium index kline close (Binance: (impact price - index) / index)", "fraction",
            "0 bars"),
    Feature("premium_mean_24h", "premium_1h", "24 bars", "20", "mean of premium_1h", "fraction",
            "0 bars"),
    Feature("funding_last", "fundingRate", "last event", "1",
            "last settled rate with tau + 60 s <= t_avail(h)", "fraction per interval",
            "60 s (one bar on the hourly grid)"),
    Feature("funding_interval_h", "fundingRate", "last event", "1",
            "funding interval of that event (published, or inferred from the spacing)", "hours",
            "60 s"),
    Feature("funding_ann_last", "funding_last, funding_interval_h", "last event", "1",
            "funding_last x 8760 / funding_interval_h", "per year", "60 s"),
    Feature("funding_sum_24h", "fundingRate", "24 h", "complete window in the segment",
            "sum of settled rates with t_avail(h) - 24 h < tau <= t_avail(h) - 60 s",
            "fraction of notional", "60 s"),
    Feature("funding_sum_7d", "fundingRate", "168 h", "complete window in the segment",
            "as funding_sum_24h over 7 days", "fraction of notional", "60 s"),
    Feature("funding_sum_30d", "fundingRate", "720 h", "complete window in the segment",
            "as funding_sum_24h over 30 days", "fraction of notional", "60 s"),
    Feature("perp_dvol_24h", "perp quote volume", "24 bars", "20", "log(1 + mean(qv) x 24)",
            "log USDT", "0 bars"),
    Feature("perp_adv_30d", "perp quote volume", "720 bars", "600", "mean(qv) x 24",
            "USDT per day", "0 bars"),
    Feature("oi_value_log", "metrics sum_open_interest_value", "as-of", "snapshot <= 2 h old",
            "log of open interest in USDT, last snapshot with create_time + 15 min <= t_avail(h)",
            "log USDT", "15 min (assumed)"),
    Feature("oi_chg_24h", "oi_value_log", "25 bars", "both ends",
            "oi_value_log[h] - oi_value_log[h-24]", "log ratio", "15 min (assumed)"),
)
NAMES = tuple(f.name for f in REGISTRY)


def lag_bars(lag_s: int) -> int:
    """An event at the close of hour k with lag L enters row h iff h >= k + ceil(L / 1 h)."""
    return int(math.ceil(lag_s / HOUR_S)) if lag_s > 0 else 0


def segment_runs(jid: np.ndarray) -> list[tuple[int, int, int]]:
    """Maximal runs [a, b) of a constant joined-segment id >= 0: (a, b, id)."""
    out = []
    T = jid.shape[0]
    if T == 0:
        return out
    change = np.r_[True, jid[1:] != jid[:-1]]
    starts = np.nonzero(change)[0]
    ends = np.r_[starts[1:], T]
    for a, b in zip(starts.tolist(), ends.tolist()):
        if jid[a] >= 0:
            out.append((a, b, int(jid[a])))
    return out


def funding_on_grid(times_ms: np.ndarray, rates: np.ndarray, intervals: np.ndarray,
                    n_hours: int, t0_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """Rates and intervals on the hourly grid: index k holds the event settled at the close of
    hour k (tau = T0 + (k + 1) h). Times must already be on the hour (perp.snap_funding_times);
    duplicates keep the first; events outside the grid are dropped."""
    fr = np.full(n_hours, np.nan)
    iv = np.full(n_hours, np.nan)
    k = (times_ms.astype(np.int64) - t0_ms) // (HOUR_S * 1000) - 1
    ok = (k >= 0) & (k < n_hours)
    k, r, i = k[ok], rates[ok], intervals[ok]
    _, first = np.unique(k, return_index=True)
    fr[k[first]] = r[first]
    iv[k[first]] = i[first]
    return fr, iv


def _roll_mean(x, w, mp):
    return F._roll(x, w, mp, "mean")


def segment_features(spot_close, perp_close, mark_close, premium, perp_qv, fr, iv, oi_log,
                     lag_h: int) -> dict[str, np.ndarray]:
    """Features on one joined segment (1-D arrays, all the same length, NaN = missing).
    `oi_log` is already the as-of value per row (oi_asof)."""
    n = spot_close.shape[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        basis = np.log(perp_close / spot_close)
        bmark = np.log(mark_close / spot_close)
    f = {
        "basis_1h": basis,
        "basis_mark_1h": bmark,
        "basis_mean_24h": _roll_mean(basis, 24, 20),
        "basis_mean_168h": _roll_mean(basis, 168, 144),
        "premium_1h": premium.astype(np.float64),
        "premium_mean_24h": _roll_mean(premium, 24, 20),
        "perp_dvol_24h": np.log1p(_roll_mean(perp_qv, 24, 20) * 24),
        "perp_adv_30d": _roll_mean(perp_qv, 720, 600) * 24,
    }
    # Funding: the event at index k is visible from row k + lag_h on.
    has = np.isfinite(fr)
    t = np.arange(n)
    last_k = np.maximum.accumulate(np.where(has, t, -1))
    vis = np.full(n, -1)
    if lag_h < n:
        vis[lag_h:] = last_k[: n - lag_h]
    ok = vis >= 0
    safe = np.maximum(vis, 0)
    f["funding_last"] = np.where(ok, fr[safe], np.nan)
    f["funding_interval_h"] = np.where(ok, iv[safe], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        f["funding_ann_last"] = f["funding_last"] * 8760.0 / f["funding_interval_h"]
    cs = np.r_[0.0, np.cumsum(np.where(has, fr, 0.0))]  # cs[j] = sum of fr[:j]
    for name, w in (("funding_sum_24h", 24), ("funding_sum_7d", 168), ("funding_sum_30d", 720)):
        # events k in (h - w, h - lag_h]; complete only if h - w + 1 >= 0 (segment start)
        hi = t - lag_h + 1
        lo = t - w + 1
        good = lo >= 0
        s = cs[np.clip(hi, 0, n)] - cs[np.clip(lo, 0, n)]
        f[name] = np.where(good, s, np.nan)
    f["oi_value_log"] = oi_log.astype(np.float64)
    f["oi_chg_24h"] = F._lagdiff(oi_log.astype(np.float64), 24)
    return f


def oi_asof(create_ms: np.ndarray, value: np.ndarray, n_hours: int, t0_ms: int,
            lag_s: int = P.METRICS_LAG_S, max_age_s: int = OI_MAX_AGE_S) -> np.ndarray:
    """[T] log open-interest value as-of each row: last snapshot with create_time + lag <=
    t_avail(h) and t_avail(h) - create_time <= max_age; NaN otherwise. Snapshots sorted here."""
    out = np.full(n_hours, np.nan)
    ok = np.isfinite(value) & (value > 0)
    c, v = create_ms[ok].astype(np.int64), value[ok]
    if c.size == 0:
        return out
    o = np.argsort(c, kind="stable")
    c, v = c[o], v[o]
    avail = c + lag_s * 1000
    q = t0_ms + (np.arange(n_hours, dtype=np.int64) + 1) * HOUR_S * 1000
    idx = F.asof_index(q, avail)
    good = idx >= 0
    age = np.where(good, q - c[np.maximum(idx, 0)], np.iinfo(np.int64).max)
    good &= age <= max_age_s * 1000
    out[good] = np.log(v[idx[good]])
    return out


def column_features(jid, spot_close, perp_close, mark_close, premium, perp_qv, fr, iv, oi_log,
                    lag_s: int = P.FUNDING_LAG_S) -> np.ndarray:
    """[T, F] float32 for one spot column on the dense grid; NaN outside joined segments."""
    T = jid.shape[0]
    out = np.full((T, len(NAMES)), np.nan, dtype=np.float32)
    lh = lag_bars(lag_s)
    for a, b, _ in segment_runs(jid):
        f = segment_features(spot_close[a:b], perp_close[a:b], mark_close[a:b], premium[a:b],
                             perp_qv[a:b], fr[a:b], iv[a:b], oi_log[a:b], lh)
        for j, n in enumerate(NAMES):
            out[a:b, j] = f[n]
    return out


def lineage_markdown() -> str:
    lines = [
        "",
        "# Perpetual futures features (`features_perp_1h`, `p_features`; generated by "
        "`build_perp.py --features-md`)",
        "",
        __doc__.strip(),
        "",
        "Source of every input: Binance USDⓈ-M monthly archives (`manifest_perp.json`): trade "
        "klines, mark-price klines, premium-index klines, `fundingRate`; open interest from the "
        "daily `metrics` files. Spot close from `bars_1h.parquet`. Verified by "
        "`tests/test_perp.py` (future rows shuffled, funding visibility, as-of joins, "
        "segment boundaries).",
        "",
        "| Feature | Inputs | Window | Min. observations | Definition | Unit | Lag |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in REGISTRY:
        lines.append(f"| `{f.name}` | {f.inputs} | {f.window} | {f.min_obs} | {f.definition} | "
                     f"{f.unit} | {f.lag} |")
    lines += [
        "",
        "Raw perpetual columns in the panel (`bars_perp_1h.parquet`, `bars_perp_5m.parquet`, per "
        "contract, prices as published, not divided by the multiplier): open, high, low, close, "
        "volume, quote_volume, trades, taker_buy_base, taker_buy_quote, and on the hourly table "
        "mark_open/high/low/close and premium_open/high/low/close. `funding.parquet`: one row per "
        "settled funding event (`funding_time` on the hour, `calc_time` as published, "
        "`interval_h`, `interval_source`, `rate`). `oi_5m.parquet`: open-interest snapshots. "
        "Funding *accrual* (who pays, when) is defined in `experiments/envs_carry/README.md`.",
        "",
    ]
    return "\n".join(lines)
