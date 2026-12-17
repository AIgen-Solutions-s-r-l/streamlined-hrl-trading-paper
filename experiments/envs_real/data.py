"""Load the dense panel built by experiments/data/build.py and put it on the device once.

Host-side preparation (numpy) is done here, once; the environment (env.py) only gathers rows
by index from the resulting device arrays. Every array is causal: listing episodes come from the
panel's causal episode ids (features.episodes_from_presence), as-of values never cross them.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np

HOUR_MS = 3_600_000
T0 = dt.datetime(2018, 1, 1, tzinfo=dt.timezone.utc)
T0_MS = int(T0.timestamp() * 1000)
SPLITS = Path(__file__).resolve().parent.parent / "data" / "splits.json"
FORBIDDEN_SEGMENTS = ("warmup", "unused", "final_test")
# Item B proposal (docs/b-evaluation-plan.md, "Costs and slippage"): assumed half spreads.
HALF_SPREAD_BPS_MAJOR = 2.0
HALF_SPREAD_BPS_OTHER = 10.0
MAJORS = ("BTCUSDT", "ETHUSDT")


class ReplayData(NamedTuple):
    """Device arrays. T hours, T5 = 12 T five-minute bars, N assets, F features."""
    feat: object        # [T, N, F] float32, NaN where not available
    present_h: object   # [T, N] bool, hourly bar observed
    eligible: object    # [T, N] bool, may hold a position decided at the end of hour h
    known: object       # [T, N] bool, asset known at h (ever eligible / listed up to h)
    adv: object         # [T, N] float32, as-of adv_30d (USDT/day), 0 if unknown
    sigma: object       # [T, N] float32, as-of sigma_1d_30d (daily), NaN if unknown
    vwap5: object       # [T5, N] float32, quote_volume / volume, NaN if no trade
    qv5: object         # [T5, N] float32, quote volume (USDT), 0 if missing
    mark5: object       # [T5, N] float32, last close in the episode up to the bar, 0 outside
    exit5: object       # [T5, N] bool, first bar after a listing episode ended (7 days without
    #                     bars, or a new episode): holdings are written off at the last mark
    half_spread: object  # [N] float32, fraction of notional


def data_dir() -> Path:
    return Path(os.environ.get("HRL_DATA_DIR", Path.home() / ".cache" / "hrl-paper" / "data"))


def ffill_within(x: np.ndarray, ep: np.ndarray) -> np.ndarray:
    """As-of value: last finite x at or before t in the same episode (NaN if none). Axis 0."""
    T = x.shape[0]
    t = np.arange(T).reshape((T,) + (1,) * (x.ndim - 1))
    idx = np.where(np.isfinite(x), t, -1)
    idx = np.maximum.accumulate(idx, axis=0)
    safe = np.maximum(idx, 0)
    out = np.take_along_axis(x, safe, axis=0)
    same = (idx >= 0) & (np.take_along_axis(ep, safe, axis=0) == ep) & (ep >= 0)
    return np.where(same, out, np.nan)


def exit_flags(ep5: np.ndarray) -> np.ndarray:
    """True at the first bar whose causal episode id differs from the previous bar's, when the
    previous bar was inside an episode: the episode has ended (known at that bar, not before)."""
    out = np.zeros(ep5.shape, dtype=bool)
    out[1:] = (ep5[:-1] >= 0) & (ep5[1:] != ep5[:-1])
    return out


def select_columns(meta: dict, assets: str | Sequence[str], n_assets: int | None) -> list[str]:
    if isinstance(assets, str):
        if assets == "top60":
            pool = list(meta["top60"])
        elif assets == "pit20_union":
            pool = list(meta["pit_top20_union"])
        elif assets == "all":
            pool = list(meta["symbols"])
        else:
            raise ValueError(assets)
    else:
        pool = list(assets)
    if len(set(pool)) != len(pool):
        raise ValueError("duplicate symbols: each pair's liquidity can be used once")
    unknown = set(pool) - set(meta["symbols"])
    if unknown:
        raise ValueError(f"not in panel: {sorted(unknown)}")
    return pool[:n_assets] if n_assets else pool


def load_host(ddir: Path | None = None, assets: str | Sequence[str] = "pit20_union",
              n_assets: int | None = None, eligibility: str = "pit20",
              pit_k: int = 20, allow_partial: bool = False,
              with_5m: bool = True) -> tuple[dict, dict]:
    """Numpy arrays for the chosen columns, and meta (symbols, feature names, ...).

    Research default: every pair that is ever in a monthly point-in-time top 20, each tradable
    only in the months it is a member (item B). `assets="top60"` is chosen with hindsight over the
    whole period (test folds included): use it for diagnostics and throughput only.
    With eligibility "pit20", columns that omit monthly members raise unless allow_partial.
    with_5m=False skips the 5-minute arrays (hourly consumers such as m1_episodes).
    """
    dense = (ddir or data_dir()) / "panel" / "dense"
    meta = json.loads((dense / "meta.json").read_text())
    syms = select_columns(meta, assets, n_assets)
    if eligibility == "pit20" and not allow_partial:
        missing = sorted(set(meta["pit_top20_union"]) - set(syms))
        if missing:
            raise ValueError(f"{len(missing)} monthly top-20 members are not columns "
                             f"(e.g. {missing[:3]}); pass allow_partial=True to accept")
    cols = np.array([meta["symbols"].index(s) for s in syms])
    ld = lambda name: np.load(dense / f"{name}.npy", mmap_mode="r")[:, cols]
    feat = np.ascontiguousarray(ld("h_features"))
    names = meta["features"]
    ep = np.asarray(ld("h_episode")).astype(np.int32)
    close_h = np.asarray(ld("h_close"))
    adv = ffill_within(feat[:, :, names.index("adv_30d")], ep)
    sigma = ffill_within(feat[:, :, names.index("sigma_1d_30d")], ep)
    eligible = (ep >= 0) & np.isfinite(adv) & np.isfinite(sigma) & np.isfinite(
        ffill_within(close_h, ep))
    if eligibility == "pit20":
        rank = feat[:, :, names.index("pit_rank")]
        eligible &= (rank >= 1) & (rank <= pit_k)
    elif eligibility != "listed":
        raise ValueError(eligibility)
    # Known at h: ever a monthly member (pit20) or ever listed (listed) up to h. Observations hide
    # other columns, whose presence in the column set is hindsight.
    seen = (feat[:, :, names.index("pit_rank")] >= 1) if eligibility == "pit20" else (ep >= 0)
    host = {
        "feat": feat.astype(np.float32),
        "present_h": np.isfinite(close_h),
        "eligible": eligible,
        "known": np.maximum.accumulate(seen, axis=0),
        "adv": np.nan_to_num(adv, nan=0.0).astype(np.float32),
        "sigma": sigma.astype(np.float32),
        "half_spread": np.array([(HALF_SPREAD_BPS_MAJOR if s in MAJORS else HALF_SPREAD_BPS_OTHER)
                                 * 1e-4 for s in syms], dtype=np.float32),
    }
    meta = dict(meta, columns=syms, eligibility=eligibility, pit_k=pit_k)
    if not with_5m:
        return host, meta
    close5 = np.asarray(ld("m5_close"))
    vol5 = np.asarray(ld("m5_volume"))
    qv5 = np.asarray(ld("m5_quote_volume"))
    ep5 = np.repeat(ep, 12, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap5 = np.where(vol5 > 0, qv5 / vol5, np.nan).astype(np.float32)
    mark5 = ffill_within(close5, ep5)
    host.update({
        "vwap5": vwap5,
        "qv5": np.nan_to_num(qv5, nan=0.0).astype(np.float32),
        "mark5": np.nan_to_num(mark5, nan=0.0).astype(np.float32),
        "exit5": exit_flags(ep5),
    })
    return host, meta


def to_device(host: dict) -> ReplayData:
    """One host-to-device transfer; the environment then only indexes these arrays."""
    import jax

    return ReplayData(**{k: jax.device_put(host[k]) for k in ReplayData._fields})


def _ms(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


def segment_bounds(segment: str, fold: int | None = None, splits: dict | None = None
                   ) -> tuple[int, int]:
    """[start, end) in ms for 'development' or (fold k, 'train'|'validation'|'test')."""
    splits = splits or json.loads(SPLITS.read_text())
    if segment in FORBIDDEN_SEGMENTS:
        raise PermissionError(f"segment '{segment}' is not sampled ({splits['segment_use'][segment]})")
    if fold is None:
        if segment != "development":
            raise ValueError("give a fold for train/validation/test")
        a, b = splits["segments"]["development"]
    else:
        a, b = splits["folds"][fold][segment]
    return _ms(a), _ms(b)


def episode_starts(n_hours: int, episode_hours: int, lookback: int, segment: str,
                   fold: int | None = None, splits: dict | None = None) -> np.ndarray:
    """Decision hours h0 whose whole episode lies in the segment.

    The first decision is at the close of hour h0, T0 + (h0+1) h >= start; the last executed hour
    is h0 + episode_hours, closing at T0 + (h0 + episode_hours + 1) h <= end. Feature look-back
    (lookback hours ending at h0) may precede the start.
    """
    a, b = segment_bounds(segment, fold, splits)
    h = np.arange(n_hours, dtype=np.int64)
    first = T0_MS + (h + 1) * HOUR_MS
    last = T0_MS + (h + episode_hours + 1) * HOUR_MS
    ok = (first >= a) & (last <= b) & (h - lookback + 1 >= 0) & (h + episode_hours < n_hours)
    return np.nonzero(ok)[0].astype(np.int32)
