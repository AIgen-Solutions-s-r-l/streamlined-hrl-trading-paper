"""Real-data episodes in the interface of experiments/m1 (`m1.market.make_episodes`).

M1 (experiments/m1/README.md) consumes one asset per environment on an hourly clock:
`make_episodes(key, n_envs, scenario_ids, sim, scen, env, ecfg, norm, eltra, need_feats,
need_rules, eltra_chunk) -> m1.market.Episodes`, env-major [N, H], step k = bar warmup + k of a
path of warmup + horizon + 1 bars; observables use bars <= t, close_next / volume_next only the
execution model (fill at close_t, mark at close_{t+1}, `m1.execution.hour_step`).

This module builds the same `Episodes` from the Binance panel instead of the simulator:

- `RealSource` (device arrays, hourly, all panel columns) and a table of admissible windows per
  split segment, built once on the host (`make_source`);
- `make_episodes(key, n_envs, scenario_ids, sim=None, scen=None, env, ecfg, norm, eltra,
  need_feats, need_rules, eltra_chunk, *, source)`: same arguments and output as M1's; `sim` and
  `scen` are ignored; window i is drawn uniformly from stratum `scenario_ids[i]`;
- `make_eltra_bank(key, n_paths, source, env, ecfg)` and M1's own `fit_normalizer`.

A window (asset a, first bar p0) is admissible if, with t0 = p0 + warmup the first decision bar:
the asset is eligible at t0 (monthly point-in-time top 20 by default), bar p0 is in the same
listing episode as t0 (warm-up from the same token), the first decision is at or after the
segment start and the last bar closes at or before the segment end. Nothing after t0 is used to
admit a window, so delistings inside a window are kept (no survivorship filter):

- in a gap (outage, or after the last bar of a pair that stops trading) the path holds the last
  close, with high = low = close and observable volume 0; execution in such an hour uses the
  last observed volume in the impact model (optimistic: the exchange allows no trade then);
- when the listing episode ends (7 days without bars) the held price drops by `delist_haircut`
  (default 0) and stays there to the end of the window, even if the ticker is relisted.

Strata (`scenario_ids`): "regime" (default) = the causal trend x volatility class of the asset at
t0 (features.py, item B), 0..5, plus 6 when it is undefined (less than 90 days of history);
"none" = one stratum. An empty stratum falls back to the whole table (`fallback` in the table
summary). `Episodes.regime` holds the causal class of every bar (-1 if undefined), for
diagnostics; there is no latent regime in real data. `Episodes.scenario` holds the strata used.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import data as D

M1_DIR = Path(__file__).resolve().parent.parent / "m1"
if str(M1_DIR) not in sys.path:
    sys.path.insert(0, str(M1_DIR))

from m1.config import EltraConfig, EnvConfig  # noqa: E402
from m1.eltra import Bank, EltraState, make_bank  # noqa: E402
from m1.features import FEATURE_LOOKBACK, compute_features, realized_vol  # noqa: E402
from m1.market import Episodes, Normalizer, _rule_inputs, eltra_outputs, n_bars  # noqa: E402

EPISODE_GAP_HOURS = 168
N_STRATA = {"regime": 7, "none": 1}


class RealSource(NamedTuple):
    close: jax.Array      # [T, A] replay close (held in gaps, haircut after an episode ends)
    high: jax.Array       # [T, A]
    low: jax.Array        # [T, A]
    volume: jax.Array     # [T, A] observable quote volume (0 in gaps)
    volume_x: jax.Array   # [T, A] volume for the impact model (last observed volume in gaps)
    life: jax.Array       # [T, A] listing episode incl. its trailing gap, -1 before listing
    end_close: jax.Array  # [T, A] value the path holds after its life ends (per life)
    end_volume: jax.Array  # [T, A] impact-model volume after its life ends (per life)
    regime: jax.Array     # [T, A] causal class 0..5, -1 if undefined
    table: jax.Array      # [K, 2] admissible (asset, p0), sorted by stratum
    offsets: jax.Array    # [S + 1] stratum s is table[offsets[s]:offsets[s+1]]
    window_bars: jax.Array  # bars per admissible window (n_bars of the EnvConfig used)
    warmup: int = -1      # warm-up of the EnvConfig the windows were admitted with
    first_row: int = -1   # first row of the segment (a fitted label or statistic starts there)


def _static(x):
    """A Python int, or None when traced (checks are then made by the host-side caller)."""
    return None if isinstance(x, jax.core.Tracer) else int(x)


def _check_config(source: RealSource, env: EnvConfig, n: int, exact: bool) -> None:
    """The source's windows were admitted for this configuration: same warm-up, and n bars
    (exactly, or at most for an ELTRA bank's longer windows)."""
    wb, wu = _static(source.window_bars), _static(source.warmup)
    if wb is not None and ((exact and wb != n) or wb < n):
        raise ValueError(f"source windows have {wb} bars, this use needs {n}: build the source "
                         "with the configuration that consumes it")
    if wu is not None and wu >= 0 and wu != env.warmup:
        raise ValueError(f"source admitted with warm-up {wu}, used with {env.warmup}")


def _replay_arrays(close, high, low, qv, ep, haircut):
    """Per-asset replay series from causal episode ids (numpy, [T, A])."""
    T, A = close.shape
    present = np.isfinite(close)
    t = np.arange(T)[:, None]
    # Life k: from the first bar of episode k to the bar before the first bar of episode k+1.
    start = present & (ep >= 0) & np.vstack([np.ones((1, A), bool), ep[1:] != ep[:-1]])
    life = np.cumsum(start, axis=0) - 1
    life = np.where(np.maximum.accumulate(start, axis=0), life, -1)
    last = np.maximum.accumulate(np.where(present, t, -1), axis=0)
    safe = np.maximum(last, 0)
    held = np.take_along_axis(close, safe, axis=0)
    pos = present & (qv > 0)
    lastpos = np.maximum.accumulate(np.where(pos, t, -1), axis=0)
    held_v = np.take_along_axis(qv, np.maximum(lastpos, 0), axis=0)  # last positive volume
    ended = (life >= 0) & (ep < 0)  # life continues, episode over: > 7 days without bars
    gap = (life >= 0) & ~present
    c = np.where(present, close, np.where(gap, held * np.where(ended, 1 - haircut, 1.0), np.nan))
    h = np.where(present, high, c)
    lo = np.where(present, low, c)
    v = np.where(present, qv, np.where(gap, 0.0, np.nan))
    # Impact-model volume: the bar's volume, or the last positive volume (gaps, no-trade bars).
    vx = np.where(pos, qv, np.where(life >= 0, held_v, np.nan))
    # Value held after the life ends, constant over the life (used when a window outlives it).
    end_close = np.full((T, A), np.nan)
    end_volume = np.full((T, A), np.nan)
    for a in range(A):
        ls = life[:, a]
        for k in range(int(ls.max()) + 1):
            idx = np.nonzero(ls == k)[0]
            lastbar = idx[present[idx, a]].max()
            end_close[idx, a] = close[lastbar, a] * (1 - haircut)
            end_volume[idx, a] = held_v[idx[-1], a]
    return c, h, lo, v, vx, life, end_close, end_volume


def window_table(life, eligible, regime, n_hours, env: EnvConfig, segment: str,
                 fold: int | None, strata: str, splits: dict | None = None):
    """Admissible (asset, p0) sorted by stratum, and the stratum offsets. Uses data <= t0 only."""
    a_ms, b_ms = D.segment_bounds(segment, fold, splits)
    n = n_bars(env)
    T, A = life.shape
    p0 = np.arange(T - n + 1)
    t0 = p0 + env.warmup
    first_ok = D.T0_MS + (t0 + 1) * D.HOUR_MS >= a_ms
    last_ok = D.T0_MS + (p0 + n) * D.HOUR_MS <= b_ms
    rows, strat = [], []
    for a in range(A):
        ok = first_ok & last_ok & eligible[t0, a] & (life[p0, a] >= 0) & (life[p0, a] == life[t0, a])
        sel = np.nonzero(ok)[0]
        rows.append(np.stack([np.full(sel.size, a), sel], 1))
        if strata == "regime":
            r = regime[t0[sel], a]
            strat.append(np.where(r >= 0, r, 6).astype(np.int64))
        else:
            strat.append(np.zeros(sel.size, np.int64))
    rows = np.concatenate(rows) if rows else np.zeros((0, 2), np.int64)
    strat = np.concatenate(strat) if strat else np.zeros(0, np.int64)
    order = np.argsort(strat, kind="stable")
    rows, strat = rows[order], strat[order]
    offsets = np.searchsorted(strat, np.arange(N_STRATA[strata] + 1))
    return rows.astype(np.int32), offsets.astype(np.int32)


def make_source(env: EnvConfig, segment: str, fold: int | None = None,
                eligibility: str = "pit20", strata: str = "regime", delist_haircut: float = 0.0,
                ddir: Path | None = None, end_hour: int | None = None
                ) -> tuple[RealSource, dict]:
    """Load the panel (all point-in-time top-20 members) and the admissible windows of one split
    segment. Returns the device source and a summary (window counts per stratum, assets).
    Rows stop at the segment's end (the bars that close inside it), or earlier at `end_hour`:
    nothing after the segment is read, so no array of the source (end-of-life values included)
    holds a later bar."""
    seg_end = (D.segment_bounds(segment, fold)[1] - D.T0_MS) // D.HOUR_MS
    end_hour = seg_end if end_hour is None else min(int(end_hour), seg_end)
    host, meta = D.load_host(ddir, assets="pit20_dev", eligibility=eligibility, with_5m=False,
                             end_hour=end_hour)
    P = D.open_panel(ddir, end_hour)
    ld = lambda name: np.asarray(D.read_rows(P, name, meta["columns"]), np.float64)  # noqa: E731
    close, high, low, qv = ld("h_close"), ld("h_high"), ld("h_low"), ld("h_quote_volume")
    ep = D.read_rows(P, "h_episode", meta["columns"]).astype(np.int64)
    reg = host["feat"][:, :, meta["features"].index("regime")]
    regime = np.where(np.isfinite(reg), reg, -1).astype(np.int32)
    c, h, lo, v, vx, life, end_close, end_volume = _replay_arrays(close, high, low, qv, ep,
                                                                  delist_haircut)
    table, offsets = window_table(life, host["eligible"], regime, meta["n_hours"], env, segment,
                                  fold, strata)
    f32 = lambda x: jax.device_put(np.nan_to_num(x, nan=0.0).astype(np.float32))
    src = RealSource(close=f32(c), high=f32(h), low=f32(lo), volume=f32(v), volume_x=f32(vx),
                     life=jax.device_put(life.astype(np.int32)), end_close=f32(end_close),
                     end_volume=f32(end_volume), regime=jax.device_put(regime),
                     table=jax.device_put(table), offsets=jax.device_put(offsets),
                     warmup=int(env.warmup),
                     first_row=int((D.segment_bounds(segment, fold)[0] - D.T0_MS) // D.HOUR_MS),
                     window_bars=jnp.int32(n_bars(env)))
    counts = np.diff(offsets)
    summary = {"segment": segment, "fold": fold, "eligibility": eligibility, "strata": strata,
               "windows": int(table.shape[0]), "per_stratum": counts.tolist(),
               "fallback_strata": [int(s) for s in np.nonzero(counts == 0)[0]],
               "assets_with_windows": int(np.unique(table[:, 0]).size),
               "columns": meta["columns"], "n_bars": n_bars(env)}
    return src, summary


def _window(src: RealSource, a, p0, n: int):
    """One window of n bars of asset a from bar p0, held after the starting life ends."""
    g = lambda x: jax.lax.dynamic_slice(x, (p0, a), (n, 1))[:, 0]
    life0 = src.life[p0, a]
    same = g(src.life) == life0
    end = src.end_close[p0, a]
    close = jnp.where(same, g(src.close), end)
    high = jnp.where(same, g(src.high), end)
    low = jnp.where(same, g(src.low), end)
    vol = jnp.where(same, g(src.volume), 0.0)
    vx = jnp.where(same, g(src.volume_x), src.end_volume[p0, a])
    reg = jnp.where(same, g(src.regime), -1)
    return close, high, low, vol, vx, reg


def sample_windows(key, n_envs: int, scenario_ids, src: RealSource):
    """(asset, p0, stratum used) for each environment; empty strata fall back to all windows."""
    s = scenario_ids.astype(jnp.int32)
    lo, hi = src.offsets[s], src.offsets[s + 1]
    empty = hi <= lo
    lo = jnp.where(empty, 0, lo)
    hi = jnp.where(empty, src.table.shape[0], hi)
    u = jax.random.uniform(key, (n_envs,))
    idx = jnp.minimum(lo + (u * (hi - lo)).astype(jnp.int32), hi - 1)
    row = src.table[idx]
    return row[:, 0], row[:, 1], jnp.where(empty, -1, s)


def make_episodes(key, n_envs: int, scenario_ids, sim=None, scen=None,
                  env: EnvConfig = EnvConfig(), ecfg: EltraConfig = EltraConfig(),
                  norm: Normalizer | None = None, eltra: EltraState | None = None,
                  need_feats: bool = False, need_rules: bool = False, eltra_chunk: int = 4096,
                  *, source: RealSource) -> Episodes:
    """Drop-in for m1.market.make_episodes on real data (sim and scen are ignored). The source
    must have been built with this `env` (same warm-up and window length), and an ELTRA window
    may not reach before a window's first bar (window <= warm-up + 1)."""
    n = n_bars(env)
    _check_config(source, env, n, exact=True)
    if eltra is not None and not 1 <= ecfg.window <= env.warmup + 1:
        raise ValueError(f"ELTRA window {ecfg.window} needs warm-up >= {ecfg.window - 1}")
    a, p0, used = sample_windows(key, n_envs, scenario_ids, source)
    close, high, low, vol, vx, reg = jax.vmap(lambda ai, pi: _window(source, ai, pi, n))(a, p0)
    raw = jax.vmap(compute_features)(close, high, low, vol)
    t = env.warmup + jnp.arange(env.horizon)
    sig = jax.vmap(realized_vol)(close)
    if eltra is not None:
        skb = eltra_outputs(eltra, raw, t, ecfg, eltra_chunk)
    else:
        skb = jnp.zeros((n_envs, env.horizon, 1), jnp.float32)
    if need_feats:
        feats = jnp.clip((raw[:, t] - norm.mu) / norm.sd, -10, 10)
    else:
        feats = jnp.zeros((n_envs, env.horizon, 1), jnp.float32)
    lr = jnp.log(close[:, 1:] / close[:, :-1])
    lr = jnp.concatenate([jnp.zeros((n_envs, 1)), lr], axis=1)
    rules = jax.vmap(_rule_inputs)(close)[:, t] if need_rules else jnp.zeros((n_envs, 1, 1))
    return Episodes(close=close[:, t], close_next=close[:, t + 1], volume=vol[:, t],
                    volume_next=vx[:, t + 1], sigma=sig[:, t], ret=lr[:, t], feats=feats,
                    skb=skb, regime=reg[:, t], scenario=used, rules=rules)


def make_eltra_bank(key, n_paths: int, source: RealSource, env: EnvConfig,
                    ecfg: EltraConfig) -> Bank:
    """ELTRA bank from admissible windows of `source`. Build that source on the training block
    with horizon = env.horizon + ecfg.target_horizon, so that the targets stay inside the block
    (checked). Regime labels are the causal classes 0..5 (-1 undefined; ecfg.n_regimes = 6)."""
    n = n_bars(env) + ecfg.target_horizon
    _check_config(source, env, n, exact=False)
    first = _static(source.first_row)
    if first is not None and first >= 0 and not isinstance(source.table, jax.core.Tracer):
        # every row ELTRA fits a statistic or a label on lies in the segment (from
        # FEATURE_LOOKBACK of the window on); earlier bars are feature look-back only
        tab = np.asarray(source.table)
        tab = tab[tab[:, 1].astype(np.int64) + FEATURE_LOOKBACK >= first]
        if tab.shape[0] == 0:
            raise ValueError("no window fits only rows inside the segment")
        source = source._replace(table=jnp.asarray(tab))
    k1, _ = jax.random.split(key)
    ids = jnp.zeros((n_paths,), jnp.int32)
    a, p0, _ = sample_windows(k1, n_paths, ids, source._replace(
        offsets=jnp.array([0, source.table.shape[0]], jnp.int32)))
    close, high, low, vol, _, reg = jax.vmap(lambda ai, pi: _window(source, ai, pi, n))(a, p0)
    feats = jax.vmap(compute_features)(close, high, low, vol)
    return make_bank(feats, close, reg, ecfg)
