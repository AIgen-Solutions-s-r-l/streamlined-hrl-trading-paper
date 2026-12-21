"""Real-data inputs fitted per walk-forward fold (docs/hrl-search.md, section 8.3, item 3).

- `fit_normalizer(src, fold)`: M1's feature standardisation (mean, std + 1e-6 of the 50 raw
  features) over the tradable slot-hours whose whole bar lies inside fold k's `train` block (or
  the confirmation fit's range, `block="confirm_fit"`). The source must end at the block's end.
  Every raw feature at hour h uses bars <= h (`xl.real.window_rows`).
- `train_eltra_fold(fold, ecfg, key, ...)`: M1's ELTRA (`m1.eltra.train`, both phases) trained on
  windows of fold k's `train` block built by `envs_real.m1_episodes`, which reads the panel only
  up to the block's end. Every bar of a window lies inside the block; only the feature look-back of
  its first rows (BANK_PAD bars, same listing life) may precede
  it, and the targets' reference close is inside too. Labels are the causal six classes of `m1_episodes` (`ecfg.n_regimes = REAL_REGIMES = 6`, so
  2 + 6 + 1 = 9 outputs, `skb_dim`); windows with an undefined label (less than 90 days of
  history) are left out, because `m1.eltra.train` would read the label -1 as the last class.
  Bank features are computed per row on FEATURE_WINDOW bars, as on the replay. The calibration
  bank (phase 2) is drawn from the same block with another key: the confidence head is
  calibrated in-sample, as stated in docs/decisions/XL.md.
- `skb_table(src, feltra, ...)`: the cache of the replay's ELTRA outputs per (hour, slot),
  [T, N, skb_dim], 0 where a slot is empty or the hour is not covered. Files are named by a
  SHA-256 computed here over the source's raw features and slots of the rows the outputs read
  (before the last hour covered), every leaf of the ELTRA state with its place in the state, the
  ELTRA configuration, block and fold, the hours computed and a code version. A record written
  with each file holds that identity and a SHA-256 of key and payload together; a read checks
  both. The table carries the digest of its rows, checked against the source at every use.

Provenance. The fitted objects carry the block and fold they were fitted on (`FoldNormalizer`,
`FoldEltra`, `SkbTable`). `check_inputs` (called by `xl.real.make_market`) refuses inputs of
another fold, a table of another source or one that does not cover the episodes' hours.

Nothing here uses the folds' `validation` or `test` blocks for fitting, nor 2026-H2 or 2027.
Tests of no look-ahead: tests/test_real_training.py (real panel) and test_real_synthetic.py.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import paths  # noqa: F401
from envs_real import m1_episodes as ME  # noqa: E402
from m1 import eltra as E  # noqa: E402
from m1.config import EltraConfig, EnvConfig as M1Env  # noqa: E402
from m1.eltra import EltraState, skb_outputs  # noqa: E402
from m1.features import FEATURE_LOOKBACK, compute_features  # noqa: E402
from m1.market import n_bars  # noqa: E402

from .config import T_MAX, WARMUP  # noqa: E402
from .real_sampler import block_rows, check_source_bound  # noqa: E402

REAL_REGIMES = 6  # envs_real.m1_episodes: causal trend x volatility classes 0..5
SKB_CACHE_VERSION = "real-skb-v2"  # bump when the computation of the table changes
FIT_BLOCKS = ("train", "confirm_fit")
# bars before a bank window that complete its first rows' 64-bar feature windows
BANK_PAD = 64 - 1 - FEATURE_LOOKBACK


def real_eltra_cfg(h: int = 64, T: int = 24, **kw) -> EltraConfig:
    return EltraConfig(window=T, hidden=h, n_regimes=REAL_REGIMES, **kw)


def skb_dim(ecfg: EltraConfig) -> int:
    return E.n_outputs(ecfg)


def _fit_block(block: str, fold: int | None) -> tuple[str, int | None]:
    if block not in FIT_BLOCKS:
        raise PermissionError(f"inputs are fitted on a fold's train block or the confirmation "
                              f"fit's range only, not {block!r}")
    if (block == "train") != (fold is not None):
        raise ValueError("a fold's train block needs the fold; confirm_fit has none")
    return block, None if fold is None else int(fold)


# ------------------------------------------------------------------------------------------------
# Provenance
# ------------------------------------------------------------------------------------------------
class FoldNormalizer(NamedTuple):
    mu: jax.Array
    sd: jax.Array
    block: str  # "train" (of `fold`) or "confirm_fit"
    fold: int | None


class FoldEltra(NamedTuple):
    state: EltraState
    ecfg: EltraConfig
    block: str
    fold: int | None
    info: dict


class SkbTable(NamedTuple):
    values: jax.Array  # [T, N, skb_dim]
    key: str
    hours: tuple[int, int]  # [lo, hi): hours computed (lo >= window - 1)
    n_hours: int  # T of the source
    slots_sha256: str  # SHA-256 of the source's slots
    rows_sha256: str  # SHA-256 of the source's raw features and slots of rows [0, hours[1])
    block: str  # of the ELTRA
    fold: int | None


def _slots_sha(src) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(src.slots)).tobytes()).hexdigest()


_ROWS_SHA: dict = {}  # (id(raw), id(slots), hi) -> (raw, slots, digest); the refs keep ids unique


def rows_digest(src, hi: int) -> str:
    """SHA-256 of what ELTRA outputs of hours < hi read from the source: its raw features and
    slots of rows [0, hi). Rows after hi do not enter it. Memoised per source object."""
    k = (id(src.raw), id(src.slots), int(hi))
    hit = _ROWS_SHA.get(k)
    if hit is not None and hit[0] is src.raw and hit[1] is src.slots:
        return hit[2]
    h = hashlib.sha256(b"real-source-rows-v1")
    _h(h, np.asarray(src.raw)[:hi])
    _h(h, np.asarray(src.slots)[:hi])
    if len(_ROWS_SHA) > 16:
        _ROWS_SHA.clear()
    _ROWS_SHA[k] = (src.raw, src.slots, h.hexdigest())
    return _ROWS_SHA[k][2]


def _matches(obj, block: str, fold: int | None, what: str) -> None:
    """Fitted on fold k's train block for fold k's blocks; on confirm_fit for confirm_fit."""
    if block == "confirm_fit":
        ok = obj.block == "confirm_fit"
    else:
        if fold is None:
            raise PermissionError(f"{what} fitted on real data needs the fold of the episodes")
        ok = obj.block == "train" and obj.fold == int(fold)
    if not ok:
        raise PermissionError(f"{what} fitted on {obj.block}/fold {obj.fold} used for "
                              f"{block}/fold {fold}")


def check_eltra(feltra: FoldEltra, block: str, fold: int | None) -> None:
    _matches(feltra, block, fold, "the ELTRA")


def check_inputs(src, starts, horizon: int, block: str, fold: int | None, norm=None,
                 table=None) -> None:
    """Refuse real-data inputs of another fold or block, and a cached table that belongs to
    another source or does not cover hours h0 .. h0 + horizon - 1 of every start. Plain
    (simulator-trained) normalisers pass; a table must be an SkbTable."""
    if isinstance(norm, FoldNormalizer):
        _matches(norm, block, fold, "the normaliser")
    if table is not None:
        if not isinstance(table, SkbTable):
            raise TypeError("the ELTRA outputs must be an SkbTable (real_inputs.skb_table)")
        _matches(table, block, fold, "the ELTRA table")
        T, N = (int(x) for x in src.slots.shape)
        if table.n_hours != T or tuple(table.values.shape[:2]) != (T, N) \
                or table.slots_sha256 != _slots_sha(src) \
                or table.rows_sha256 != rows_digest(src, table.hours[1]):
            raise ValueError("the ELTRA table belongs to another source")
        st = np.asarray(starts, np.int64).ravel()
        if st.size and (st.min() < table.hours[0] or st.max() + horizon > table.hours[1]):
            raise ValueError(f"the ELTRA table covers hours {table.hours}, the episodes need "
                             f"[{int(st.min())}, {int(st.max()) + horizon})")


# ------------------------------------------------------------------------------------------------
# Normaliser
# ------------------------------------------------------------------------------------------------
def normalizer_rows(src, fold: int | None, block: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """(hours, columns) of the tradable slot-hours whose whole bar lies inside the block."""
    lo, hi = block_rows(block, fold)
    hi = min(hi, int(src.slots.shape[0]))
    sl = np.asarray(src.slots[lo:hi])
    tr = np.asarray(src.tradable[lo:hi]) & (sl >= 0)
    hh, kk = np.nonzero(tr)
    return lo + hh, sl[hh, kk]


def fit_normalizer(src, fold: int | None, block: str = "train") -> FoldNormalizer:
    """M1's formula (mean, std + 1e-6) over the block's tradable slot-hours, in float64. The
    source must end at the block's end (`real_sampler.check_source_bound`)."""
    block, fold = _fit_block(block, fold)
    check_source_bound(src, block, fold)
    h, c = normalizer_rows(src, fold, block)
    if not np.asarray(src.has_raw)[h, c].all():
        raise AssertionError("a normaliser row has no computed features")
    x = np.asarray(src.raw)[h, c].astype(np.float64)
    if x.shape[0] == 0 or not np.isfinite(x).all():
        raise ValueError(f"{block}/{fold}: {x.shape[0]} rows, non-finite: "
                         f"{(~np.isfinite(x)).sum()}")
    return FoldNormalizer(jnp.asarray(x.mean(0), jnp.float32),
                          jnp.asarray(x.std(0) + 1e-6, jnp.float32), block, fold)


def fit_normalizer_fold(src, fold: int) -> FoldNormalizer:
    return fit_normalizer(src, fold, "train")


# ------------------------------------------------------------------------------------------------
# ELTRA per fold
# ------------------------------------------------------------------------------------------------
def bank_env(horizon: int) -> M1Env:
    """M1 environment of the ELTRA bank's windows: XL's warm-up, `horizon` decision bars."""
    return M1Env(horizon=horizon, warmup=WARMUP)


def labelled_table(src: ME.RealSource, n_bars_: int, ecfg: EltraConfig, first_row: int
                   ) -> np.ndarray:
    """Rows of `src.table` whose window (n_bars_ bars from p0) lies inside the block from its
    first bar (p0 >= first_row: every row m1.eltra fits a statistic, a label or a target on, and
    the targets' reference close; targets end inside the block by the source's admission), with a
    defined label and one listing life at every bar ELTRA trains on (lo .. hi of
    m1.eltra.make_bank) and over the BANK_PAD bars before p0."""
    lo = FEATURE_LOOKBACK + ecfg.window - 1
    hi = n_bars_ - ecfg.target_horizon - 1
    table = np.asarray(src.table)
    reg = np.asarray(src.regime)
    life = np.asarray(src.life)
    undefined = np.vstack([np.zeros((1, reg.shape[1]), np.int64), np.cumsum(reg < 0, 0)])
    a, p0 = table[:, 0].astype(np.int64), table[:, 1].astype(np.int64)
    n_undef = undefined[p0 + hi + 1, a] - undefined[p0 + lo, a]
    same_life = life[p0 + hi, a] == life[p0, a]
    # the whole window, its reference close (bar p0) included, lies in the block, and the
    # BANK_PAD bars before it are of the same listing life (they complete the per-row feature
    # windows of the first rows)
    inside = p0 - BANK_PAD >= 0
    inside &= p0 >= first_row
    pre_life = np.where(inside, life[np.maximum(p0 - BANK_PAD, 0), a], -2) == life[p0, a]
    return table[(n_undef == 0) & same_life & inside & pre_life]


def eltra_sources(fold: int | None, ecfg: EltraConfig, horizon: int = 720, ddir=None,
                  block: str = "train"):
    """The m1_episodes source of the block, read only up to the block's end, with windows of
    horizon + target_horizon decision bars (the targets' bars are inside the block)."""
    block, fold = _fit_block(block, fold)
    if block != "train":
        raise NotImplementedError("ELTRA for the confirmation fit is built with the confirmation "
                                  "runners (docs/hrl-search.md, section 8.3, item 8)")
    if not 1 <= ecfg.window <= T_MAX:
        raise ValueError(f"ELTRA window {ecfg.window} outside [1, {T_MAX}]")
    _, end = block_rows(block, fold)
    src, summ = ME.make_source(bank_env(horizon + ecfg.target_horizon), "train", fold,
                               ddir=ddir, end_hour=end)
    return src, summ, bank_env(horizon)


def _bank(key, n_paths: int, src: ME.RealSource, env: M1Env, ecfg: EltraConfig) -> E.Bank:
    """m1_episodes.make_eltra_bank with features per row on FEATURE_WINDOW bars (as the
    replay's, `xl.real.window_rows`) instead of over the whole window."""
    from .real import window_rows  # noqa: PLC0415
    n = n_bars(env) + ecfg.target_horizon
    if int(src.window_bars) < n:
        raise ValueError(f"source windows have {int(src.window_bars)} bars, the bank needs {n}")
    ids = jnp.zeros((n_paths,), jnp.int32)
    a, p0, _ = ME.sample_windows(key, n_paths, ids, src._replace(
        offsets=jnp.array([0, src.table.shape[0]], jnp.int32)))
    P = BANK_PAD
    # each path with its BANK_PAD earlier bars (same life, labelled_table), so that every row's
    # feature window is 64 real bars, as on the replay; the earlier bars are then dropped
    close, high, low, vol, _, reg = jax.vmap(lambda ai, pi: ME._window(src, ai, pi - P, n + P))(
        a, p0)
    pairs = np.stack(np.meshgrid(np.arange(P, n + P), np.arange(n_paths), indexing="ij"), -1)
    pairs = jnp.asarray(pairs.reshape(-1, 2).astype(np.int32))  # (row, path)
    f = window_rows(compute_features, (close, high, low, vol), pairs)
    feats = jnp.swapaxes(f.reshape(n, n_paths, -1), 0, 1)
    return E.make_bank(feats, close[:, P:], reg[:, P:], ecfg)


def eltra_banks(fold: int, ecfg: EltraConfig, key, n_train: int = 256, n_calib: int = 64,
                horizon: int = 720, ddir=None):
    """(train bank, calibration bank, info) of fold k's ELTRA; see the module docstring."""
    if ecfg.n_regimes != REAL_REGIMES:
        raise ValueError(f"real-data ELTRA has {REAL_REGIMES} classes, ecfg has {ecfg.n_regimes}")
    src, summ, env = eltra_sources(fold, ecfg, horizon, ddir)
    n = int(src.window_bars)
    first_row, end_row = block_rows("train", fold)
    tab = labelled_table(src, n, ecfg, first_row)
    if tab.shape[0] == 0:
        raise ValueError(f"fold {fold}: no labelled window")
    p0 = tab[:, 1].astype(np.int64)
    if (p0 + n > end_row).any() or (p0 < first_row).any():
        raise AssertionError("a window is not inside the block")
    src = src._replace(table=jnp.asarray(tab), offsets=jnp.asarray([0, tab.shape[0]], jnp.int32))
    k_tr, k_ca = jax.random.split(key)
    bank = _bank(k_tr, n_train, src, env, ecfg)
    calib = _bank(k_ca, n_calib, src, env, ecfg)
    for b in (bank, calib):
        reg = np.asarray(b.regime[:, b.lo: b.hi + 1])
        if (reg < 0).any() or (reg >= REAL_REGIMES).any():
            raise AssertionError("a training label is undefined or out of range")
    reg = np.asarray(bank.regime[:, bank.lo: bank.hi + 1])
    info = dict(fold=fold, windows=int(summ["windows"]), labelled_windows=int(tab.shape[0]),
                n_train=n_train, n_calib=n_calib, window_bars=n, ecfg=repr(ecfg),
                train_rows=[int(first_row), int(end_row)],
                class_counts=np.bincount(reg.ravel(), minlength=REAL_REGIMES).tolist())
    return bank, calib, info


def train_eltra_fold(fold: int, ecfg: EltraConfig, key, n_train: int = 256, n_calib: int = 64,
                     horizon: int = 720, ddir=None, log=print) -> FoldEltra:
    """ELTRA of fold k (both phases of m1.eltra.train) on its train block; see the module."""
    k_banks, k_fit = jax.random.split(key)
    bank, calib, info = eltra_banks(fold, ecfg, k_banks, n_train, n_calib, horizon, ddir)
    state, _ = E.train(k_fit, bank, calib, ecfg)
    log(f"eltra fold {fold}: {info['labelled_windows']} labelled windows of "
        f"{info['windows']}; classes {info['class_counts']}")
    return FoldEltra(state, ecfg, "train", int(fold), info)


# ------------------------------------------------------------------------------------------------
# Cache of the replay's ELTRA outputs
# ------------------------------------------------------------------------------------------------
def _h(h, a) -> None:
    a = np.ascontiguousarray(np.asarray(a))
    h.update(str((a.shape, str(a.dtype))).encode())
    h.update(a.tobytes())


def skb_key(src_digest: str, feltra: FoldEltra, hours: tuple[int, int]) -> str:
    h = hashlib.sha256(SKB_CACHE_VERSION.encode())
    h.update(src_digest.encode())
    h.update(repr(feltra.ecfg).encode())
    h.update(repr((feltra.block, feltra.fold)).encode())
    h.update(repr(tuple(int(x) for x in hours)).encode())
    h.update(type(feltra.state).__name__.encode())
    for path, leaf in jax.tree_util.tree_flatten_with_path(feltra.state)[0]:
        h.update(jax.tree_util.keystr(path).encode())  # the leaf's place in the state, not only
        _h(h, leaf)                                     # its bytes (two leaves may be swapped)
    return h.hexdigest()


def _hours(src, hours, window: int) -> tuple[int, int]:
    T = int(src.slots.shape[0])
    lo, hi = (0, T) if hours is None else (int(hours[0]), int(hours[1]))
    if not 0 <= lo < hi <= T:
        raise ValueError(f"hours {hours} not within [0, {T}]")
    if not 1 <= window <= T_MAX:
        raise ValueError(f"ELTRA window {window} outside [1, {T_MAX}]")
    return max(lo, window - 1), hi


def compute_skb(src, feltra: FoldEltra, hours: tuple[int, int], batch: int = 4096) -> np.ndarray:
    """[T, N, skb_dim] float32: ELTRA outputs of the window ending at hour h of slot k's column,
    for h in [hours[0], hours[1]) with a ranked slot; zero elsewhere. Same arithmetic as
    `xl.real.make_market`'s in-place pass (skb_outputs on src.raw); every window starts at or
    after row 0 (hours[0] >= window - 1) and reads only rows with computed features."""
    ecfg = feltra.ecfg
    T, N = src.slots.shape
    lo, hi = _hours(src, hours, ecfg.window)
    sl = np.asarray(src.slots[lo:hi])
    hh, kk = np.nonzero(sl >= 0)
    out = np.zeros((T, N, skb_dim(ecfg)), np.float32)
    if hh.size == 0:
        return out
    W = ecfg.window
    has = np.asarray(src.has_raw)
    rows = (lo + hh)[:, None] - np.arange(W)[None, :]
    if not has[rows, sl[hh, kk][:, None]].all():
        raise AssertionError("an ELTRA window reads a row without computed features")
    pairs = jnp.asarray(np.stack([lo + hh, sl[hh, kk]], 1).astype(np.int32))

    @jax.jit
    def run(raw, st, pairs):
        def one(hc):
            w = jax.lax.dynamic_slice(raw, (hc[0] - W + 1, hc[1], 0), (W, 1, raw.shape[-1]))
            return skb_outputs(st, w[:, 0], ecfg.n_regimes)
        return jax.lax.map(one, pairs, batch_size=min(batch, pairs.shape[0]))

    out[lo + hh, kk] = np.asarray(run(src.raw, feltra.state, pairs))
    return out


def _keyed_sha(path: Path, key: str) -> str:
    """SHA-256 of the key and the file's bytes: binds a payload to the identity it was stored
    under (a payload copied under another key does not match its record)."""
    h = hashlib.sha256(key.encode())
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def skb_table(src, feltra: FoldEltra, cache_dir: Path | None = None,
              hours: tuple[int, int] | None = None, log=print) -> SkbTable:
    """The cached table for the source and this ELTRA (hours default to the whole source):
    computed and stored on a miss; on a hit, the file's SHA-256 and shape are checked against the
    record written with it."""
    if not isinstance(feltra, FoldEltra):
        raise TypeError("skb_table needs a FoldEltra (train_eltra_fold)")
    T, N = (int(x) for x in src.slots.shape)
    lo, hi = _hours(src, hours, feltra.ecfg.window)
    digest = rows_digest(src, hi)
    key = skb_key(digest, feltra, (lo, hi))
    shape = (T, N, skb_dim(feltra.ecfg))
    want = dict(version=SKB_CACHE_VERSION, key=key, rows_sha256=digest, ecfg=repr(feltra.ecfg),
                block=feltra.block, fold=feltra.fold, hours=[lo, hi], shape=list(shape))
    tab = None
    if cache_dir is not None:
        f = Path(cache_dir) / f"skb-{key}.npy"
        rec = Path(cache_dir) / f"skb-{key}.json"
        if f.exists() and rec.exists():
            meta = json.loads(rec.read_text())
            if {k: meta.get(k) for k in want} != want:
                raise ValueError(f"{rec}: its identity differs from the request")
            if _keyed_sha(f, key) != meta.get("sha256_keyed"):
                raise ValueError(f"{f}: content differs from its record")
            tab = np.load(f)
            if tab.shape != shape:
                raise ValueError(f"{f}: shape {tab.shape}")
            log(f"skb cache hit {key[:12]}")
    if tab is None:
        tab = compute_skb(src, feltra, (lo, hi))
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            tmp = Path(cache_dir) / f"skb-{key}.tmp.npy"
            np.save(tmp, tab)
            tmp.rename(f)
            rec.write_text(json.dumps(dict(want, sha256_keyed=_keyed_sha(f, key)),
                                      indent=1) + "\n")
            log(f"skb cache stored {key[:12]}")
    return SkbTable(jnp.asarray(tab), key, (lo, hi), T, _slots_sha(src), digest, feltra.block,
                    feltra.fold)
