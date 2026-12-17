"""Survivorship-aware universe selection from daily klines of *every* candidate USDT pair.

Candidates: all USDT spot pairs that ever had a monthly kline file on data.binance.vision from
2018-01 on, delisted pairs included, minus fiat-pegged bases and leveraged tokens (common.py).
Liquidity = daily quote volume in USDT.

Two sets are selected; the panel is their union.

1. **Point-in-time top 20 (item B rule).** At each month start m (2018-02 on), the pairs listed at
   m are ranked by the median daily quote volume of the 30 days before m (a missing day counts as
   0). Listed at m: a bar on the day before m, in a listing episode that started at least 30 days
   before m (a gap of more than 7 days starts a new episode, so a reused ticker starts afresh).
   Uses only data before m. Every pair that is ever in a monthly top 20 is in the panel, so
   the point-in-time top N (N <= 20) is exact.
2. **Top 60 over the period (task rule).** For each calendar month, a pair's share of the total
   quote volume of all candidates listed that month; the 60 pairs with the highest mean share
   over all months 2018-01..last (a month in which a pair did not trade counts as 0). The mean of
   monthly shares keeps 2018 as heavy as 2025, whatever the growth of total volume. This set is
   chosen with hindsight; it fixes *which columns* exist, never *when* a pair may be traded.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import common as C

K_PIT = 20
N_TOP = 60
SCORE_DAYS = 30
MIN_AGE_DAYS = 30
ALIVE_DAYS = 1  # listed at m: a daily bar on the day before m
EPISODE_GAP_DAYS = 7  # a gap longer than this splits a pair into separate listing episodes
DAY_MS = C.INTERVAL_MS["1d"]


def tokenized_equities(lst: dict[str, list[str]], first_bar: dict[str, str]) -> list[str]:
    """Pairs named <US ticker>B (AAPLB, NVDAB, SPYB, ...) first listed from 2026-06: tokenized
    equities and ETFs, classified by this naming rule (no official list was found)."""
    return sorted(s for s in lst if s[:-len(C.QUOTE)].endswith("B")
                  and first_bar.get(s, "") >= C.TOKENIZED_EQUITY_FROM)


def load_daily(ddir: Path, last: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(symbols, day_ms[D], quote_volume[D, S] with NaN where no bar)."""
    lst = json.loads((ddir / "raw" / "listing_1d.json").read_text())["months"]
    cand = set(json.loads((ddir / "raw" / "symbols.json").read_text())["candidates"])
    symbols = sorted(s for s, ms in lst.items() if ms and s in cand)
    d_end = C.month_start_ms(C.next_month(last))
    days = np.arange(C.T0_MS, d_end, DAY_MS, dtype=np.int64)
    qv = np.full((days.size, len(symbols)), np.nan)
    for j, s in enumerate(symbols):
        for m in lst[s]:
            arr = C.read_kline_zip(ddir / "raw" / C.kline_path(s, "1d", m))
            if not arr.size:
                continue
            idx = (arr[:, 0].astype(np.int64) - C.T0_MS) // DAY_MS
            ok = (idx >= 0) & (idx < days.size)
            qv[idx[ok], j] = arr[ok, 7]
    return symbols, days, qv


def episodes(present: np.ndarray, gap: int = EPISODE_GAP_DAYS) -> list[tuple[int, int]]:
    """Maximal runs of present days, merging gaps of at most `gap` days. Inclusive indices."""
    idx = np.nonzero(present)[0]
    if idx.size == 0:
        return []
    cut = np.nonzero(np.diff(idx) > gap + 1)[0]
    starts = np.r_[idx[0], idx[cut + 1]]
    ends = np.r_[idx[cut], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def episode_start_asof(present: np.ndarray, gap: int = EPISODE_GAP_DAYS) -> np.ndarray:
    """[D, S] first day of the listing episode of the last bar at or before each day (-1 if
    none). Causal: a bar starts a new episode if the previous bar is more than `gap` days older,
    so a reused ticker (LUNA 2.0) does not inherit the age of its predecessor."""
    D = present.shape[0]
    t = np.arange(D)[:, None]
    last = np.maximum.accumulate(np.where(present, t, -1), axis=0)
    prev = np.vstack([np.full((1, present.shape[1]), -1), last[:-1]])
    new = present & ((prev < 0) | (t - prev > gap + 1))
    start = np.maximum.accumulate(np.where(new, t, -1), axis=0)
    return np.where(last >= 0, np.take_along_axis(start, np.maximum(last, 0), axis=0), -1)


def pit_ranking(days: np.ndarray, qv: np.ndarray, months: list[str]) -> dict[str, list[int]]:
    """Month -> column indices of the listed pairs, ordered by trailing 30-day median volume.

    Listed at month start m: a daily bar on day m-1, and the current listing episode started at
    least MIN_AGE_DAYS before m (so the 30-day window lies inside that episode). Only rows strictly
    before m are read.
    """
    present = ~np.isnan(qv)
    start = episode_start_asof(present)
    out = {}
    for m in months:
        d = int((C.month_start_ms(m) - C.T0_MS) // DAY_MS)
        if d < SCORE_DAYS:
            continue
        window = qv[d - SCORE_DAYS:d]
        alive = present[d - ALIVE_DAYS:d].any(0)
        old = (start[d - 1] >= 0) & (start[d - 1] <= d - MIN_AGE_DAYS)
        listed = np.nonzero(alive & old)[0]
        score = np.median(np.nan_to_num(window[:, listed], nan=0.0), axis=0)
        order = listed[np.lexsort((listed, -score))]  # ties: by column index (alphabetical)
        out[m] = order.tolist()
    return out


def balanced_share(days: np.ndarray, qv: np.ndarray, months: list[str]) -> np.ndarray:
    v = np.nan_to_num(qv, nan=0.0)
    shares = []
    for m in months:
        lo = (C.month_start_ms(m) - C.T0_MS) // DAY_MS
        hi = (C.month_start_ms(C.next_month(m)) - C.T0_MS) // DAY_MS
        tot = v[lo:hi].sum(0)
        shares.append(tot / tot.sum())
    return np.mean(shares, axis=0)


def iso_day(ms: int) -> str:
    return np.datetime64(int(ms), "ms").astype("datetime64[D]").astype(str)


def select(ddir: Path, last: str) -> dict:
    symbols, days, qv = load_daily(ddir, last)
    present0 = ~np.isnan(qv)
    first_bar = {s: iso_day(days[present0[:, j].argmax()]) for j, s in enumerate(symbols)
                 if present0[:, j].any()}
    lst = {s: [] for s in symbols}
    equities = tokenized_equities(lst, first_bar)
    keep = [j for j, s in enumerate(symbols) if s not in equities]
    symbols = [symbols[j] for j in keep]
    qv = qv[:, keep]
    months = C.month_range(C.START_MONTH, last)
    present = ~np.isnan(qv)
    ranking = pit_ranking(days, qv, months)
    share = balanced_share(days, qv, months)
    top60 = [symbols[j] for j in np.lexsort((np.arange(len(symbols)), -share))[:N_TOP]]
    pit20 = {m: [symbols[j] for j in order[:K_PIT]] for m, order in ranking.items()}
    pit_union = sorted({s for v in pit20.values() for s in v})
    panel_syms = sorted(set(top60) | set(pit_union))
    end_day = days.size - 1
    share_rank = {symbols[j]: r + 1 for r, j in enumerate(np.argsort(-share, kind="stable"))}

    def info(s: str) -> dict:
        j = symbols.index(s)
        eps = episodes(present[:, j])
        last_day = eps[-1][1]
        return {
            "symbol": s,
            "first_bar": iso_day(days[eps[0][0]]),
            "listed_before_period": bool(eps[0][0] == 0),
            "last_bar": iso_day(days[last_day]),
            "status": "active" if last_day >= end_day - 1 else "delisted",
            "episodes": [[iso_day(days[a]), iso_day(days[b])] for a, b in eps],
            "balanced_share": float(share[j]),
            "balanced_share_rank": share_rank[s],
            "in_top60": s in top60,
            "months_in_pit_top20": sum(s in v for v in pit20.values()),
        }

    cand_dates = {}
    for j, s in enumerate(symbols):
        eps = episodes(present[:, j])
        if eps:
            cand_dates[s] = [iso_day(days[eps[0][0]]), iso_day(days[eps[-1][1]]),
                             "active" if eps[-1][1] >= end_day - 1 else "delisted"]
    out = {
        "rule": __doc__.strip(),
        "params": {"k_pit": K_PIT, "n_top": N_TOP, "score_days": SCORE_DAYS,
                   "min_age_days": MIN_AGE_DAYS, "alive_days": ALIVE_DAYS,
                   "episode_gap_days": EPISODE_GAP_DAYS, "liquidity": "daily quote volume (USDT)"},
        "last_month": last,
        "excluded_tokenized_equities": equities,
        "n_candidates_with_data": len(symbols),
        "n_candidates_delisted": sum(v[2] == "delisted" for v in cand_dates.values()),
        "top60": top60,
        "pit_top20_union": pit_union,
        "panel": [info(s) for s in panel_syms],
        "pit_top20_by_month": pit20,
        "candidates_first_last_status": cand_dates,
    }
    path = C.HERE / "universe.json"
    # Compact per-month and per-candidate lines; the rest indented.
    text = json.dumps(out, indent=1)
    path.write_text(text + "\n")
    n_del = sum(p["status"] == "delisted" for p in out["panel"])
    print(f"universe: {len(symbols)} candidates with data ({out['n_candidates_delisted']} delisted); "
          f"top60 {len(top60)}, PIT top-20 union {len(pit_union)}, panel {len(panel_syms)} "
          f"({n_del} delisted)")
    return out
