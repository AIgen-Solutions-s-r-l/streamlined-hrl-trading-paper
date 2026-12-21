"""Training episodes on the real-data replay (docs/hrl-search.md, section 8.3, item 1).

Blocks a training episode may come from:

- `("train", k)`, `("validation", k)`: fold k's blocks of `experiments/data/splits.json`. The
  30-day embargo lies between them, and between `validation` and `test`, so an episode inside a
  block never touches the next one. Fold k's `test` block is evaluation only and is refused here
  (`xl.real.validate_starts` admits only `test` blocks, for evaluation).
- `("confirm_fit", None)`: the confirmation fit's range [2019-01-01, 2026-06-01), the development
  segment without its last `embargo_days` (section 5.3).

A start h0 (the first decision at the close of hour h0; decision hours h0 .. h0 + H - 1; the last
executed hour h0 + H) is admissible when, as for evaluation episodes (`xl.real.validate_starts`):

1. the whole episode lies in the block: T0 + (h0 + 1) h >= start and T0 + (h0 + H + 1) h <= end,
   and it overlaps no forbidden segment (`envs_real.env.check_start`);
2. its history is in the source: h0 - WARMUP >= 0 (features and ELTRA windows), and its last
   executed hour is inside the source (h0 + H + 1 <= T);
3. **no slot changes asset during the episode**: `src.slots[h0 .. h0 + H - 1]` all equal
   `src.slots[h0]`. Slots change at month starts (the monthly point-in-time top 20) and when a
   listing episode ends (the rank lapses). The rule makes PPO's re-evaluation of the recurrent
   EOA exact: the rollout keeps the EOA's hidden state per asset identity
   (`arms.gather_state`), PPO re-evaluates per slot from a zero state (`m1.arms.apply_seq`); the
   two coincide only when each slot holds one asset for the whole episode (docs/decisions/XL.md,
   2026-12-21). With `midnight=True`, h0 is also the hour whose close is 00:00 UTC.

4. the source ends at the block's end (`check_source_bound`): it is built with
   `xl.real.build_source(end_hour=block_rows(block, fold)[1])`, so no array, column or mask of
   it depends on a bar after the block.

The listing-episode protection is the source's: a slot is tradable only if its asset's listing
life covers the WARMUP bars before the decision (`xl.real.build_source`), so no feature or ELTRA
window reaches into a previous token. Everything here is decided by data before or at the
episode's own hours; no outcome of any policy enters it.

Draws: `draw_starts(key, starts, n)` picks n starts uniformly with replacement from the
admissible ones, one call per PPO iteration with a key folded from (data seed, iteration), so
every arm and seed can share the same episodes (common random numbers).
"""
from __future__ import annotations

import datetime as dt
import json

import jax
import numpy as np

from . import paths  # noqa: F401
from envs_real import data as D  # noqa: E402
from envs_real.env import Config as RealConfig, check_start  # noqa: E402

from .config import WARMUP  # noqa: E402

TRAIN_BLOCKS = ("train", "validation", "confirm_fit")


def confirm_fit_range(splits: dict | None = None) -> tuple[str, str]:
    """[development start, development end - embargo_days): [2019-01-01, 2026-06-01)."""
    sp = splits or json.loads(D.SPLITS.read_text())
    a, b = sp["segments"]["development"]
    end = dt.date.fromisoformat(b) - dt.timedelta(days=int(sp["embargo_days"]))
    return a, end.isoformat()


def block_bounds(block: str, fold: int | None = None, splits: dict | None = None
                 ) -> tuple[int, int]:
    """[start, end) in ms of a training block. `test` and the never-sampled segments raise."""
    if block == "test":
        raise PermissionError("a fold's test block is evaluation only: no training episode")
    if block not in TRAIN_BLOCKS:
        raise ValueError(f"block {block!r} not in {TRAIN_BLOCKS}")
    if block == "confirm_fit":
        if fold is not None:
            raise ValueError("the confirmation fit's range has no fold")
        a, b = confirm_fit_range(splits)
        return D._ms(a), D._ms(b)
    if fold is None:
        raise ValueError(f"block {block!r} needs a fold")
    return D.segment_bounds(block, fold, splits)


def block_hours(block: str, fold: int | None = None) -> tuple[int, int]:
    """Decision hours h whose bar closes inside the block, T0 + (h + 1) h in [start, end]
    (inclusive bounds; the first one closes at the start, so its bar lies before it)."""
    a, b = block_bounds(block, fold)
    return (a - D.T0_MS) // D.HOUR_MS - 1, (b - D.T0_MS) // D.HOUR_MS - 1


def block_rows(block: str, fold: int | None = None) -> tuple[int, int]:
    """[first, end) rows whose whole bar lies inside the block (opens at or after its start,
    closes at or before its end): the rows a fitted statistic may use. `end` is also the number
    of rows of a source bounded at the block's end (`xl.real.build_source(end_hour=end)`)."""
    a, b = block_bounds(block, fold)
    return (a - D.T0_MS) // D.HOUR_MS, (b - D.T0_MS) // D.HOUR_MS


def check_source_bound(src, block: str, fold: int | None = None) -> None:
    """Everything trained, fitted or evaluated per fold on a block uses a source that ends
    exactly at the block's end: no array, column or mask of it depends on a later bar (the column
    set follows the monthly members up to the source's end), and no fitted population is cut
    short."""
    _, end = block_rows(block, fold) if block != "test" else (
        None, (D.segment_bounds("test", fold)[1] - D.T0_MS) // D.HOUR_MS)
    T = int(src.slots.shape[0])
    if int(src.data.feat.shape[0]) != T:
        raise ValueError("source arrays of different lengths")
    if T != end:
        raise PermissionError(f"the source has {T} rows, block {block!r} (fold {fold}) ends at "
                              f"row {end}: build it with build_source(end_hour={end})")


def constant_slot_mask(slots: np.ndarray, horizon: int) -> np.ndarray:
    """ok[h0] = slots[h0 .. h0 + horizon - 1] all equal slots[h0] (False where the window does
    not fit in the source). Host-side, O(T N)."""
    T = slots.shape[0]
    change = np.zeros(T, bool)
    change[1:] = (slots[1:] != slots[:-1]).any(1)  # slots of hour h differ from hour h - 1
    c = np.concatenate([[0], np.cumsum(change)])  # c[i] = changes at hours 1 .. i - 1 (< i)
    ok = np.zeros(T, bool)
    n = T - horizon + 1
    if n > 0:
        h0 = np.arange(n)
        # no change at hours h0 + 1 .. h0 + horizon - 1
        ok[:n] = (c[h0 + horizon] - c[h0 + 1]) == 0
    return ok


def train_starts(src, horizon: int, block: str, fold: int | None = None,
                 midnight: bool = False) -> np.ndarray:
    """All admissible starts (rules 1-4 of the module docstring) of `block`, ascending."""
    a, b = block_bounds(block, fold)
    slots = np.asarray(src.slots)
    T = slots.shape[0]
    h = np.arange(T, dtype=np.int64)
    first = D.T0_MS + (h + 1) * D.HOUR_MS
    last = D.T0_MS + (h + horizon + 1) * D.HOUR_MS
    ok = (first >= a) & (last <= b) & (h - WARMUP >= 0) & (h + horizon + 1 <= T)
    ok &= constant_slot_mask(slots, horizon)
    if midnight:
        ok &= ((h + 1) % 24) == 0
    st = np.nonzero(ok)[0].astype(np.int32)
    validate_train_starts(st, src, horizon, block, fold)
    return st


def validate_train_starts(starts, src, horizon: int, block: str, fold: int | None = None) -> None:
    """Host-side: every start satisfies rules 1-4 for `block`; raises PermissionError otherwise.
    Called by `xl.real.make_market` for every training batch."""
    a, b = block_bounds(block, fold)
    check_source_bound(src, block, fold)
    cfg = RealConfig(episode_hours=horizon, lookback=WARMUP + 1)
    st = np.asarray(starts)
    if st.dtype.kind not in "iu":
        raise ValueError("starts must be integers")
    st = st.astype(np.int64).ravel()
    if st.size == 0:
        return
    T = int(src.slots.shape[0])
    first = D.T0_MS + (st + 1) * D.HOUR_MS
    last = D.T0_MS + (st + horizon + 1) * D.HOUR_MS
    bad = (first < a) | (last > b) | (st - WARMUP < 0) | (st + horizon + 1 > T)
    if bad.any():
        raise PermissionError(f"start {int(st[bad][0])}: episode not inside block {block!r} "
                              f"(fold {fold}) of the source")
    seg = json.loads(D.SPLITS.read_text())["segments"]
    for name in D.FORBIDDEN_SEGMENTS:  # envs_real.env.check_start's rule, vectorised
        lo, hi = map(D._ms, seg[name])
        hit = (first < hi) & (last > lo)
        if hit.any():
            raise PermissionError(f"start {int(st[hit][0])}: episode overlaps segment '{name}'")
    check_start(cfg, src.data, int(st[0]))  # and envs_real's own check on one start
    same = constant_slot_mask(np.asarray(src.slots), horizon)[st]
    if not same.all():
        raise PermissionError(f"start {int(st[~same][0])}: a slot changes asset during the "
                              "episode (month start or end of a listing episode): not a "
                              "training episode")


def draw_starts(key, starts: np.ndarray, n: int) -> np.ndarray:
    """n starts drawn uniformly with replacement (host array, int32)."""
    if len(starts) == 0:
        raise ValueError("no admissible start")
    i = np.asarray(jax.random.randint(key, (n,), 0, len(starts)))
    return np.asarray(starts)[i].astype(np.int32)


def summary(src, horizon: int, block: str, fold: int | None = None) -> dict:
    """Counts of admissible starts with and without the constant-slot rule (for the log)."""
    st = train_starts(src, horizon, block, fold)
    a, b = block_hours(block, fold)
    T = int(src.slots.shape[0])
    h = np.arange(T)
    inside = (h + 1 >= a + 1) & (h + horizon <= b) & (h - WARMUP >= 0) & (h + horizon + 1 <= T)
    return dict(block=block, fold=fold, horizon=horizon, admissible=int(st.size),
                inside_block=int(inside.sum()),
                first=int(st[0]) if st.size else None, last=int(st[-1]) if st.size else None)
