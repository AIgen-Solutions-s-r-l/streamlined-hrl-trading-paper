"""Load the dense panel built by experiments/data/build.py and put it on the device once.

Host-side preparation (numpy) is done here, once; the environment (env.py) only gathers rows
by index from the resulting device arrays. Every array is causal: listing episodes come from the
panel's causal episode ids (features.episodes_from_presence), as-of values never cross them.

Development cut (docs/hrl-search.md, section 8.3, item 9). Every read of the panel goes through
`open_panel` and `read_rows`: rows at or after the first hour of the never-sampled segments
(`unused` from 2026-07-01, then `final_test`; `dev_end_hour`) are not read from disk, and the
metadata returned is recomputed from the rows read (symbols listed before the cut, monthly
top-20 members before the cut; the hindsight list `top60`, which ranks over the whole panel, is
dropped). A caller may stop earlier (`end_hour`), never later. `dev_copy.py` writes a
development-only copy of the panel in which those rows and columns are physically absent; the
cut loader on the full panel and the plain loader on the copy return byte-identical arrays.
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
# Segments that development code never reads from disk: the panel is cut at the first of them.
AFTER_DEVELOPMENT = ("unused", "final_test")
DEV_MARK = "dev_cut"  # meta.json key of a development-only copy (dev_copy.py)
# With HRL_DEV_ONLY=1 (set on GPU pods) a panel that is not a development-only copy is refused.
DEV_ONLY_ENV = "HRL_DEV_ONLY"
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


# ------------------------------------------------------------------------------------------------
# The development cut: every disk read of the panel
# ------------------------------------------------------------------------------------------------
def dev_end_hour(splits: dict | None = None) -> int:
    """First hour (row) that development code never reads: the start of `unused` (2026-07-01),
    or of `final_test` if earlier (splits.json)."""
    seg = (splits or json.loads(SPLITS.read_text()))["segments"]
    first = min(_ms(seg[name][0]) for name in AFTER_DEVELOPMENT)
    return (first - T0_MS) // HOUR_MS


def read_rows(dense: Path, name: str, n_hours: int, cols=None, feature: int | None = None
              ) -> np.ndarray:
    """Rows [0, n_hours) of an hourly array (12 n_hours rows of a 5-minute array `m5_*`), for the
    columns `cols` (all if None) and, for `h_features`, one feature index if given. The file is
    memory-mapped and only the slice is copied, so no row at or after the cut reaches an array of
    this process. Refuses a cut beyond `dev_end_hour()`. The only `np.load` of the panel in
    envs_real and xl (tested)."""
    if n_hours > dev_end_hour():
        raise PermissionError(f"read of {name} up to hour {n_hours}: development code stops at "
                              f"hour {dev_end_hour()} (2026-07-01)")
    rows = 12 * n_hours if name.startswith("m5_") else n_hours
    m = np.load(dense / f"{name}.npy", mmap_mode="r")
    if m.shape[0] < rows:
        raise ValueError(f"{name}: {m.shape[0]} rows on disk, {rows} requested")
    part = m[:rows] if cols is None else m[:rows, cols]
    if feature is not None:
        part = part[:, :, feature]
    return np.array(part)


def _month(hour: int) -> str:
    return (T0 + dt.timedelta(hours=int(hour))).strftime("%Y-%m")


class Panel(NamedTuple):
    dense: Path          # the panel's dense directory
    meta: dict           # development metadata of the rows read (open_panel)
    index: dict          # column on disk of every pair in the file
    built_union: list    # the monthly top-20 union as built (`assets="pit20_union"`)


def open_panel(ddir: Path | None = None, end_hour: int | None = None) -> Panel:
    """The panel's dense directory and its development metadata.

    Rows stop at `min(end_hour, dev_end_hour(), rows on disk)`; a later `end_hour` raises. The
    metadata are recomputed from those rows only: `symbols` = pairs with a bar inside a listing
    episode before the end, `pit_top20_union` = pairs with a monthly top-20 rank before the end,
    `n_hours`, `n_5m`, `last_month` of the rows read; `top60` (a ranking over the whole panel) is
    not returned. `built_union` is the file's own union (on the full panel: ranked through its
    last month, so it names pairs that are members only after the cut); only
    `assets="pit20_union"` uses it, so that the published E1 run reproduces (docs/decisions/DATA.md,
    2026-12-21). On a development-only copy the two unions are the same list.
    """
    dense = (ddir or data_dir()) / "panel" / "dense"
    disk = json.loads((dense / "meta.json").read_text())
    is_copy = DEV_MARK in disk
    if os.environ.get(DEV_ONLY_ENV) == "1" and not is_copy:
        raise PermissionError(f"{DEV_ONLY_ENV}=1: {dense} is not a development-only copy "
                              "(envs_real/dev_copy.py)")
    cut = dev_end_hour()
    if end_hour is not None and int(end_hour) > cut:
        raise PermissionError(f"end_hour {end_hour} is after the development cut ({cut})")
    end = min(cut if end_hour is None else int(end_hour), int(disk["n_hours"]))
    if end <= 0:
        raise ValueError(f"end_hour {end_hour}: nothing to read")
    syms = list(disk["symbols"])
    ep = read_rows(dense, "h_episode", end)
    pit = read_rows(dense, "h_features", end, feature=list(disk["features"]).index("pit_rank"))
    listed = (ep >= 0).any(0)
    member = (pit >= 1).any(0)
    meta = {k: v for k, v in disk.items() if k not in ("top60", DEV_MARK)}
    meta.update(symbols=[s for j, s in enumerate(syms) if listed[j]],
                pit_top20_union=[s for j, s in enumerate(syms) if member[j]],
                n_hours=end, n_5m=12 * end, last_month=_month(end - 1),
                dev_end_hour=end, dev_source="dev_copy" if is_copy else "full_panel_cut")
    return Panel(dense, meta, {s: j for j, s in enumerate(syms)}, list(disk["pit_top20_union"]))


def select_columns(meta: dict, assets: str | Sequence[str], n_assets: int | None,
                   built_union: list | None = None) -> list[str]:
    """Columns of a load. "pit20_dev": monthly top-20 members before the end of the rows read
    (the research default); "pit20_union": the union as built (`built_union`, else the meta's);
    "all": pairs listed before the end; or an explicit list of such pairs."""
    if isinstance(assets, str):
        if assets == "top60":
            if "top60" not in meta:
                raise ValueError("top60 is ranked over the whole panel, 2026-H2 included: not "
                                 "available after the development cut")
            pool = list(meta["top60"])
        elif assets == "pit20_dev":
            pool = list(meta["pit_top20_union"])
        elif assets == "pit20_union":
            pool = list(built_union if built_union is not None else meta["pit_top20_union"])
        elif assets == "all":
            pool = list(meta["symbols"])
        else:
            raise ValueError(assets)
    else:
        pool = list(assets)
    if len(set(pool)) != len(pool):
        raise ValueError("duplicate symbols: each pair's liquidity can be used once")
    allowed = set(meta["symbols"]) | (set(built_union) if assets == "pit20_union"
                                      and built_union is not None else set())
    unknown = set(pool) - allowed
    if unknown:
        raise ValueError(f"not in panel: {sorted(unknown)}")
    return pool[:n_assets] if n_assets else pool


def load_host(ddir: Path | None = None, assets: str | Sequence[str] = "pit20_dev",
              n_assets: int | None = None, eligibility: str = "pit20",
              pit_k: int = 20, allow_partial: bool = False,
              with_5m: bool = True, end_hour: int | None = None) -> tuple[dict, dict]:
    """Numpy arrays for the chosen columns, and meta (symbols, feature names, ...).

    Research default (`assets="pit20_dev"`): every pair that is in a monthly point-in-time top 20
    before the end of the rows read, each tradable only in the months it is a member (item B).
    `assets="pit20_union"` is the union as built (on the full panel it also names the pairs that
    become members only from 2026-07 on: columns never known before the cut, kept only so that
    the published E1 run, which asks for it, reproduces). `"top60"` is not available.
    With eligibility "pit20", columns that omit monthly members raise unless allow_partial.
    with_5m=False skips the 5-minute arrays (hourly consumers such as m1_episodes).
    Rows stop at the development cut, or earlier at `end_hour` (`open_panel`): every array has
    `meta["n_hours"]` hourly rows and 12 times as many five-minute rows.
    """
    dense, meta, index, built = open_panel(ddir, end_hour)
    T = meta["n_hours"]
    syms = select_columns(meta, assets, n_assets, built)
    if eligibility == "pit20" and not allow_partial:
        missing = sorted(set(meta["pit_top20_union"]) - set(syms))
        if missing:
            raise ValueError(f"{len(missing)} monthly top-20 members are not columns "
                             f"(e.g. {missing[:3]}); pass allow_partial=True to accept")
    cols = np.array([index[s] for s in syms])
    ld = lambda name: read_rows(dense, name, T, cols)  # noqa: E731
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
