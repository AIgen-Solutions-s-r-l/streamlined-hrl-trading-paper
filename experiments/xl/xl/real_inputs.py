"""Real-data inputs fitted per walk-forward fold (docs/hrl-search.md, section 8.3, item 3).

- `fit_normalizer_fold(src, fold)`: M1's feature standardisation (mean, std + 1e-6 of the 50 raw
  features), fitted on fold k's `train` block only: the (hour, asset) pairs of tradable slots whose
  hourly bar closes inside the block. Every raw feature at hour h uses bars <= h.
- `train_eltra_fold(fold, ecfg, key, ...)`: M1's ELTRA (`m1.eltra.train`, both phases) trained on
  windows of fold k's `train` block, with the causal six-class labels of
  `envs_real.m1_episodes` (trend x volatility class of the asset at the bar, item B;
  `ecfg.n_regimes = REAL_REGIMES = 6`). The panel is read from disk only up to the block's end
  (`m1_episodes.make_source(..., end_hour=)`), and every window, its targets (the next
  `target_horizon` bars) included, ends inside the block. Windows with an undefined label (less
  than 90 days of history) at any bar ELTRA trains on are left out, because `m1.eltra.train`
  would read the label -1 as the last class. The calibration bank (phase 2) is drawn from the
  same block with another key. The output dimension is 2 + n_regimes + 1 = 9
  (`skb_dim`); the agents' observation follows it (`xl.arms`' `skb_dim` argument).
- `skb_table(src, eltra, ecfg, ...)`: the cache of the replay's ELTRA outputs, [T, N, skb_dim]
  per (hour, slot), zero where a slot is empty. It replaces `xl.real.make_market`'s in-place
  ELTRA pass. Files are keyed by a SHA-256 of every input: the raw features and slots of the
  source, every leaf of the ELTRA state, the ELTRA configuration, the hours computed and a code
  version. Any change of data, model or range gives another key; a file is never reused for
  other inputs.

Nothing here uses the folds' `validation` or `test` blocks, 2026-H2 or 2027. The test of no
look-ahead (tests/test_real_inputs.py): perturbing or truncating the panel after a fold's training
end leaves the normaliser and ELTRA of that fold bit-identical, and the cached outputs of the
hours before that end unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import paths  # noqa: F401
from envs_real import data as D  # noqa: E402
from envs_real import m1_episodes as ME  # noqa: E402
from m1 import eltra as E  # noqa: E402
from m1.config import EltraConfig, EnvConfig as M1Env  # noqa: E402
from m1.eltra import EltraState, skb_outputs  # noqa: E402
from m1.market import Normalizer  # noqa: E402

from .config import WARMUP  # noqa: E402
from .real_sampler import block_bounds, block_hours  # noqa: E402

REAL_REGIMES = 6  # envs_real.m1_episodes: causal trend x volatility classes 0..5
SKB_CACHE_VERSION = "real-skb-v1"  # bump when the computation of the table changes


def real_eltra_cfg(h: int = 64, T: int = 24, **kw) -> EltraConfig:
    return EltraConfig(window=T, hidden=h, n_regimes=REAL_REGIMES, **kw)


def skb_dim(ecfg: EltraConfig) -> int:
    return E.n_outputs(ecfg)


# ------------------------------------------------------------------------------------------------
# Normaliser
# ------------------------------------------------------------------------------------------------
def normalizer_rows(src, fold: int, block: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """(hours, columns) of the tradable slot-hours whose bar closes inside the block."""
    lo, hi = block_hours(block, fold)
    hi = min(hi, int(src.slots.shape[0]) - 1)
    sl = np.asarray(src.slots[lo: hi + 1])
    tr = np.asarray(src.tradable[lo: hi + 1]) & (sl >= 0)
    hh, kk = np.nonzero(tr)
    return lo + hh, sl[hh, kk]


def fit_normalizer_fold(src, fold: int, block: str = "train") -> Normalizer:
    """M1's formula (mean, std + 1e-6) over the block's tradable slot-hours, in float64."""
    if block != "train":
        raise PermissionError("the normaliser is fitted on the fold's train block only")
    h, c = normalizer_rows(src, fold, block)
    x = np.asarray(src.raw)[h, c].astype(np.float64)
    if x.shape[0] == 0 or not np.isfinite(x).all():
        raise ValueError(f"fold {fold}: {x.shape[0]} rows, non-finite: {(~np.isfinite(x)).sum()}")
    return Normalizer(jnp.asarray(x.mean(0), jnp.float32), jnp.asarray(x.std(0) + 1e-6, jnp.float32))


# ------------------------------------------------------------------------------------------------
# ELTRA per fold
# ------------------------------------------------------------------------------------------------
def bank_env(horizon: int, ecfg: EltraConfig) -> M1Env:
    """M1 environment of the ELTRA bank's windows: XL's warm-up, `horizon` decision bars."""
    return M1Env(horizon=horizon, warmup=WARMUP)


def labelled_table(src: ME.RealSource, n_bars: int, ecfg: EltraConfig) -> np.ndarray:
    """Rows of `src.table` whose window has a defined label (class >= 0) and one listing life at
    every bar ELTRA trains on (m1.eltra.make_bank: bars lo .. hi of the window)."""
    from m1.features import FEATURE_LOOKBACK  # noqa: PLC0415
    lo = FEATURE_LOOKBACK + ecfg.window - 1
    hi = n_bars - ecfg.target_horizon - 1
    table = np.asarray(src.table)
    reg = np.asarray(src.regime)
    life = np.asarray(src.life)
    undefined = np.vstack([np.zeros((1, reg.shape[1]), np.int64), np.cumsum(reg < 0, 0)])
    a, p0 = table[:, 0].astype(np.int64), table[:, 1].astype(np.int64)
    n_undef = undefined[p0 + hi + 1, a] - undefined[p0 + lo, a]
    same_life = life[p0 + hi, a] == life[p0, a]
    return table[(n_undef == 0) & same_life]


def eltra_sources(fold: int, ecfg: EltraConfig, horizon: int = 720, ddir=None):
    """The m1_episodes source of fold k's train block, read only up to the block's end."""
    _, b = block_bounds("train", fold)
    end_hour = (b - D.T0_MS) // D.HOUR_MS  # rows < end_hour: bars that close at or before b
    # windows of the source carry the targets' bars too (m1_episodes.make_eltra_bank)
    src, summ = ME.make_source(bank_env(horizon + ecfg.target_horizon, ecfg), "train", fold,
                               ddir=ddir, end_hour=end_hour)
    return src, summ, bank_env(horizon, ecfg)


def eltra_banks(fold: int, ecfg: EltraConfig, key, n_train: int = 256, n_calib: int = 64,
                horizon: int = 720, ddir=None):
    """(train bank, calibration bank, info) of fold k's ELTRA; see the module docstring."""
    if ecfg.n_regimes != REAL_REGIMES:
        raise ValueError(f"real-data ELTRA has {REAL_REGIMES} classes, ecfg has {ecfg.n_regimes}")
    src, summ, env = eltra_sources(fold, ecfg, horizon, ddir)
    n = int(src.window_bars)
    tab = labelled_table(src, n, ecfg)
    if tab.shape[0] == 0:
        raise ValueError(f"fold {fold}: no labelled window")
    src = src._replace(table=jnp.asarray(tab), offsets=jnp.asarray([0, tab.shape[0]], jnp.int32))
    k_tr, k_ca = jax.random.split(key)
    bank = ME.make_eltra_bank(k_tr, n_train, src, env, ecfg)
    calib = ME.make_eltra_bank(k_ca, n_calib, src, env, ecfg)
    for b in (bank, calib):
        reg = np.asarray(b.regime[:, b.lo: b.hi + 1])
        if (reg < 0).any() or (reg >= REAL_REGIMES).any():
            raise AssertionError("a training label is undefined or out of range")
    reg = np.asarray(bank.regime[:, bank.lo: bank.hi + 1])
    info = dict(fold=fold, windows=int(summ["windows"]), labelled_windows=int(tab.shape[0]),
                n_train=n_train, n_calib=n_calib, window_bars=n, ecfg=repr(ecfg),
                train_block=list(block_bounds("train", fold)),
                class_counts=np.bincount(reg.ravel(), minlength=REAL_REGIMES).tolist())
    return bank, calib, info


def train_eltra_fold(fold: int, ecfg: EltraConfig, key, n_train: int = 256, n_calib: int = 64,
                     horizon: int = 720, ddir=None, log=print) -> tuple[EltraState, dict]:
    """ELTRA of fold k (both phases of m1.eltra.train) on its train block; see the module."""
    k_banks, k_fit = jax.random.split(key)
    bank, calib, info = eltra_banks(fold, ecfg, k_banks, n_train, n_calib, horizon, ddir)
    state, _ = E.train(k_fit, bank, calib, ecfg)
    log(f"eltra fold {fold}: {info['labelled_windows']} labelled windows of "
        f"{info['windows']}; classes {info['class_counts']}")
    return state, info


# ------------------------------------------------------------------------------------------------
# Cache of the replay's ELTRA outputs
# ------------------------------------------------------------------------------------------------
def _h(h, a) -> None:
    a = np.ascontiguousarray(np.asarray(a))
    h.update(str((a.shape, str(a.dtype))).encode())
    h.update(a.tobytes())


def source_digest(src) -> str:
    """SHA-256 of what the ELTRA outputs read from the source: raw features and slots."""
    h = hashlib.sha256(b"real-source-v1")
    _h(h, src.raw)
    _h(h, src.slots)
    return h.hexdigest()


def skb_key(src_digest: str, eltra: EltraState, ecfg: EltraConfig, hours: tuple[int, int]) -> str:
    h = hashlib.sha256(SKB_CACHE_VERSION.encode())
    h.update(src_digest.encode())
    h.update(repr(ecfg).encode())
    h.update(repr(tuple(int(x) for x in hours)).encode())
    h.update(type(eltra).__name__.encode())
    for path, leaf in jax.tree_util.tree_flatten_with_path(eltra)[0]:
        h.update(jax.tree_util.keystr(path).encode())  # the leaf's place in the state, not only
        _h(h, leaf)                                     # its bytes (two leaves may be swapped)
    return h.hexdigest()


def compute_skb(src, eltra: EltraState, ecfg: EltraConfig, hours: tuple[int, int],
                batch: int = 4096) -> np.ndarray:
    """[T, N, skb_dim] float32: ELTRA outputs of the window ending at hour h of slot k's column,
    for h in [hours[0], hours[1]) with a ranked slot; zero elsewhere. Same arithmetic as
    `xl.real.make_market`'s in-place pass (skb_outputs on src.raw)."""
    T, N = src.slots.shape
    lo, hi = max(int(hours[0]), ecfg.window - 1), min(int(hours[1]), T)
    sl = np.asarray(src.slots[lo:hi])
    hh, kk = np.nonzero(sl >= 0)
    out = np.zeros((T, N, skb_dim(ecfg)), np.float32)
    if hh.size == 0:
        return out
    pairs = jnp.asarray(np.stack([lo + hh, sl[hh, kk]], 1).astype(np.int32))
    W = ecfg.window

    @jax.jit
    def run(raw, st, pairs):
        def one(hc):
            w = jax.lax.dynamic_slice(raw, (hc[0] - W + 1, hc[1], 0), (W, 1, raw.shape[-1]))
            return skb_outputs(st, w[:, 0], ecfg.n_regimes)
        return jax.lax.map(one, pairs, batch_size=min(batch, pairs.shape[0]))

    out[lo + hh, kk] = np.asarray(run(src.raw, eltra, pairs))
    return out


def skb_table(src, eltra: EltraState, ecfg: EltraConfig, cache_dir: Path | None = None,
              hours: tuple[int, int] | None = None, digest: str | None = None, log=print):
    """The cached table (device array) for the source and this ELTRA; computed and stored on a
    miss. `hours` defaults to the whole source. Returns (table, key)."""
    T = int(src.slots.shape[0])
    hours = (0, T) if hours is None else hours
    digest = digest or source_digest(src)
    key = skb_key(digest, eltra, ecfg, hours)
    if cache_dir is not None:
        f = Path(cache_dir) / f"skb-{key}.npy"
        if f.exists():
            tab = np.load(f)
            if tab.shape != (T, int(src.slots.shape[1]), skb_dim(ecfg)):
                raise ValueError(f"{f}: shape {tab.shape}")
            log(f"skb cache hit {key[:12]}")
            return jnp.asarray(tab), key
    tab = compute_skb(src, eltra, ecfg, hours)
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        tmp = Path(cache_dir) / f"skb-{key}.tmp.npy"
        np.save(tmp, tab)
        tmp.rename(Path(cache_dir) / f"skb-{key}.npy")
        (Path(cache_dir) / f"skb-{key}.json").write_text(json.dumps(dict(
            version=SKB_CACHE_VERSION, ecfg=repr(ecfg), hours=list(hours), shape=list(tab.shape),
            source_digest=digest), indent=1) + "\n")
        log(f"skb cache stored {key[:12]}")
    return jnp.asarray(tab), key
