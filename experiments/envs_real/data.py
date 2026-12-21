"""Load the dense panel built by experiments/data/build.py and put it on the device once.

Host-side preparation (numpy) is done here, once; the environment (env.py) only gathers rows
by index from the resulting device arrays. Every array is causal: listing episodes come from the
panel's causal episode ids (features.episodes_from_presence), as-of values never cross them.

Development cut (docs/hrl-search.md, section 8.3, item 9). Every read of the panel goes through
`open_panel` and `read_rows` (which needs the opened panel): rows at or after the first hour of the never-sampled segments
(`unused` from 2026-07-01, then `final_test`; `dev_end_hour`) are not read from disk, the panel's
schema is checked from its headers, and the metadata returned are recomputed from the rows read
(the monthly top-20 members before the end; only fields that do not depend on later rows). A
caller may stop earlier (`end_hour`), never later. `dev_copy.py` writes a development-only copy
of the panel in which those rows and pairs are physically absent; the cut loader on the full
panel and the plain loader on the copy return byte-identical arrays.
"""
from __future__ import annotations

import datetime as dt
import json
import operator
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


# Arrays the replay's loaders read (dev_copy.ARRAYS); their row counts are checked from the file
# headers whenever a panel is opened.
PANEL_ARRAYS = ("h_features", "h_episode", "h_close", "h_high", "h_low", "h_quote_volume",
                "m5_close", "m5_volume", "m5_quote_volume")
# Metadata passed on to development code: fields that do not depend on rows after the cut.
DEV_META_KEYS = ("t0", "features", "dense_1h", "dense_5m", "publication_lag_s", "splits_sha256")


def _hours(n_hours, what: str = "n_hours") -> int:
    """A positive whole number of hours at most dev_end_hour(), as a Python int (no negative
    slice, no narrow-integer overflow)."""
    n = int(operator.index(n_hours))
    if n <= 0:
        raise ValueError(f"{what} {n}: must be positive")
    if n > dev_end_hour():
        raise PermissionError(f"{what} {n}: development code stops at hour {dev_end_hour()} "
                              "(2026-07-01)")
    return n


def _header(path: Path, with_offset: bool = False):
    """Shape and dtype (and the payload's offset) of a .npy file from its header only (no payload
    byte is read)."""
    with open(path, "rb") as f:
        major, _ = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if major == 1 else \
            np.lib.format.read_array_header_2_0
        shape, _, dtype = read(f)  # either memory order; the payload's size is the same
        offset = f.tell()
    return (tuple(shape), dtype, offset) if with_offset else (tuple(shape), dtype)


def _read(dense: Path, name: str, n_hours: int, cols=None, feature: int | None = None
          ) -> np.ndarray:
    """Rows [0, n_hours) of an hourly array (12 n_hours rows of a 5-minute array `m5_*`), for the
    disk columns `cols` (all if None) and, for `h_features`, one feature index if given. The file
    is memory-mapped and only the slice is copied, so no row at or after the cut reaches an array
    of this process. `n_hours` must be in [1, dev_end_hour()]; columns and feature must be valid
    non-negative indices. Private: callers outside this module use `read_rows` with a validated
    `Panel`. The only `np.load` of the panel in envs_real and xl (tested)."""
    n = _hours(n_hours)
    rows = 12 * n if name.startswith("m5_") else n
    m = np.load(dense / f"{name}.npy", mmap_mode="r")
    if m.shape[0] < rows:
        raise ValueError(f"{name}: {m.shape[0]} rows on disk, {rows} requested")
    if cols is not None:
        cols = np.asarray(cols)
        if cols.ndim != 1 or cols.dtype.kind not in "iu" or (cols < 0).any() \
                or (cols >= m.shape[1]).any():
            raise ValueError(f"{name}: invalid column indices")
        cols = cols.astype(np.int64)
    part = m[:rows] if cols is None else m[:rows, cols]
    if feature is not None:
        f = int(operator.index(feature))
        if not 0 <= f < m.shape[2]:
            raise ValueError(f"{name}: invalid feature index {feature}")
        part = part[:, :, f]
    return np.array(part)


def _month(hour: int) -> str:
    return (T0 + dt.timedelta(hours=int(hour))).strftime("%Y-%m")


class Panel:
    """A panel opened by `open_panel`: its dense directory, its development metadata and, private,
    the disk column of each development pair. Arrays are read only through `read_rows`."""

    __slots__ = ("dense", "meta", "_cols")

    def __init__(self, dense: Path, meta: dict, cols: dict):
        self.dense, self.meta, self._cols = dense, meta, dict(cols)

    def _columns(self, symbols) -> np.ndarray:
        bad = [s for s in symbols if s not in self._cols]
        if bad:
            raise ValueError(f"not development pairs of this panel: {bad[:5]}")
        return np.array([self._cols[s] for s in symbols], np.int64)


def read_rows(panel: Panel, name: str, symbols=None, feature: int | None = None,
              n_hours: int | None = None) -> np.ndarray:
    """Rows [0, n_hours) (default: all the panel's development rows) of an array of an opened
    panel, for the development pairs `symbols` (default: all of them, in the metadata's order).
    `n_hours` may not exceed the panel's rows; the panel's schema and the cut were checked when it
    was opened."""
    if not isinstance(panel, Panel):
        raise TypeError("read_rows needs a Panel from open_panel")
    n = panel.meta["n_hours"] if n_hours is None else _hours(n_hours)
    if n > panel.meta["n_hours"]:
        raise PermissionError(f"{n} rows requested, the panel was opened for "
                              f"{panel.meta['n_hours']}")
    syms = panel.meta["symbols"] if symbols is None else list(symbols)
    return _read(panel.dense, name, n, panel._columns(syms), feature)


def _disk_meta(dense: Path) -> tuple[dict, bool]:
    """The file's meta.json, checked against the schema the cut assumes: origin T0, hourly rows
    with no publication lag, 12 five-minute rows per hour, every array's rows and columns as the
    metadata say (headers only), and, for a development-only copy, a well-formed mark that ends
    at or before the cut."""
    disk = json.loads((dense / "meta.json").read_text())
    if disk.get("t0") != T0.isoformat() or disk.get("publication_lag_s") != 0:
        raise ValueError(f"{dense}: origin {disk.get('t0')} / lag {disk.get('publication_lag_s')}"
                         f" differ from {T0.isoformat()} / 0 assumed by the cut")
    n = int(operator.index(disk["n_hours"]))
    if disk.get("n_5m") != 12 * n:
        raise ValueError(f"{dense}: n_5m is not 12 x n_hours")
    mark = disk.get(DEV_MARK)
    is_copy = mark is not None
    if is_copy and not (isinstance(mark, dict) and type(mark.get("end_hour")) is int
                        and mark["end_hour"] == n <= dev_end_hour()):
        raise PermissionError(f"{dense}: malformed development-only copy mark {mark!r}")
    if os.environ.get(DEV_ONLY_ENV) == "1" and not is_copy:
        raise PermissionError(f"{DEV_ONLY_ENV}=1: {dense} is not a development-only copy "
                              "(envs_real/dev_copy.py)")
    for name in PANEL_ARRAYS:
        path = dense / f"{name}.npy"
        if not path.exists():
            continue
        shape, _ = _header(path)
        want = 12 * n if name.startswith("m5_") else n
        if shape[0] != want or shape[1] != len(disk["symbols"]):
            raise ValueError(f"{path}: shape {shape}, metadata say {want} rows x "
                             f"{len(disk['symbols'])} columns")
    return disk, is_copy


def open_panel(ddir: Path | None = None, end_hour: int | None = None) -> Panel:
    """The panel's dense directory, its development metadata and the columns of their pairs.

    Rows stop at `min(end_hour, dev_end_hour(), rows on disk)`; a later `end_hour` raises. The
    metadata are recomputed from those rows only: `symbols` = `pit_top20_union` = the pairs with a
    monthly top-20 rank before the end (the panel's column set was chosen with hindsight: every
    pair ever a member through 2026-11), `n_hours`, `n_5m`, `last_month` of the rows read, plus the
    fields of DEV_META_KEYS. Nothing else of the file's metadata (its union, `top60`, fingerprints
    of the full-period universe and manifest) is returned.
    """
    dense = (ddir or data_dir()) / "panel" / "dense"
    disk, is_copy = _disk_meta(dense)
    cut = dev_end_hour()
    end = min(cut if end_hour is None else _hours(end_hour, "end_hour"), int(disk["n_hours"]))
    syms = list(disk["symbols"])
    pit = _read(dense, "h_features", end, feature=list(disk["features"]).index("pit_rank"))
    member = (pit >= 1).any(0)
    dev = [s for j, s in enumerate(syms) if member[j]]
    meta = {k: disk[k] for k in DEV_META_KEYS if k in disk}
    meta.update(symbols=dev, pit_top20_union=list(dev), n_hours=end, n_5m=12 * end,
                last_month=_month(end - 1), dev_end_hour=end,
                dev_source="dev_copy" if is_copy else "full_panel_cut")
    return Panel(dense, meta, {s: j for j, s in enumerate(syms) if member[j]})  # private


def _as_built(dense: Path) -> tuple[list, dict, dict]:
    """E1's compatibility request (`assets="pit20_union"`): the file's union as built, its
    full-period fingerprints (E1's data id) and the columns of every pair in the file. Only
    load_host's "pit20_union" branch calls it; no HRL code path does."""
    disk, _ = _disk_meta(dense)
    prov = {k: disk.get(k) for k in ("universe_sha256", "manifest_sha256")}
    return list(disk["pit_top20_union"]), prov, {s: j for j, s in enumerate(disk["symbols"])}


def select_columns(meta: dict, assets: str | Sequence[str], n_assets: int | None) -> list[str]:
    """Columns of a development load: "pit20_dev" (the research default) or "all", the monthly
    top-20 members before the end of the rows read; or an explicit list of such pairs.
    ("pit20_union", E1's request, is handled by load_host.)"""
    if isinstance(assets, str):
        if assets == "top60":
            raise ValueError("top60 is ranked over the whole panel, 2026-H2 included: not "
                             "available after the development cut")
        elif assets in ("pit20_dev", "all"):
            pool = list(meta["pit_top20_union"])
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


def load_host(ddir: Path | None = None, assets: str | Sequence[str] = "pit20_dev",
              n_assets: int | None = None, eligibility: str = "pit20",
              pit_k: int = 20, allow_partial: bool = False,
              with_5m: bool = True, end_hour: int | None = None) -> tuple[dict, dict]:
    """Numpy arrays for the chosen columns, and meta (symbols, feature names, ...).

    Research default (`assets="pit20_dev"`): every pair that is in a monthly point-in-time top 20
    before the end of the rows read, each tradable only in the months it is a member (item B).
    `assets="pit20_union"` is the union as built, with the file's fingerprints in `meta` (on the
    full panel it also names the pairs that become members only from 2026-07 on: columns never
    known before the cut, kept only so that the published E1 run, which asks for it, reproduces;
    no HRL code path uses it). `"top60"` is not available.
    With eligibility "pit20", columns that omit monthly members raise unless allow_partial.
    with_5m=False skips the 5-minute arrays (hourly consumers such as m1_episodes).
    Rows stop at the development cut, or earlier at `end_hour` (`open_panel`): every array has
    `meta["n_hours"]` hourly rows and 12 times as many five-minute rows.
    """
    P = open_panel(ddir, end_hour)
    meta = P.meta
    T = meta["n_hours"]
    if isinstance(assets, str) and assets == "pit20_union":  # E1's request: columns as built
        built, prov, index = _as_built(P.dense)
        if len(set(built)) != len(built):
            raise ValueError("duplicate symbols in the union as built")
        syms = built[:n_assets] if n_assets else built
        meta = dict(meta, **prov)
        cols = np.array([index[s] for s in syms])
        ld = lambda name: _read(P.dense, name, T, cols)  # noqa: E731
    else:
        syms = select_columns(meta, assets, n_assets)
        ld = lambda name: read_rows(P, name, syms)  # noqa: E731
    if eligibility == "pit20" and not allow_partial:
        missing = sorted(set(meta["pit_top20_union"]) - set(syms))
        if missing:
            raise ValueError(f"{len(missing)} monthly top-20 members are not columns "
                             f"(e.g. {missing[:3]}); pass allow_partial=True to accept")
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
        f = int(operator.index(fold))
        folds = splits["folds"]
        if not 0 <= f < len(folds) or folds[f].get("fold", f) != f:
            raise ValueError(f"fold {fold!r} is not a fold of splits.json")
        if segment not in ("train", "validation", "test"):
            raise ValueError(f"segment {segment!r} of a fold")
        a, b = folds[f][segment]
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
