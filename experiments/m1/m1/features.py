"""Causal bar features (d = 50) computed from close, high, low and volume.

The paper specifies ELTRA's input as "OHLCV, technical indicators, volatility measures" with
d = 50 but does not list the features; this list is an M1 choice (docs/decisions/M1.md).
Every feature at bar t uses bars <= t only (tests/test_features.py checks this by truncation).
The longest lookback is 48 bars + 1 for the return, so rows t < FEATURE_LOOKBACK are not valid.
The open is not used: in the transformed scenarios v1 sets open_t = close_{t-1}.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

N_FEATURES = 50
FEATURE_LOOKBACK = 50
WINDOWS = (3, 6, 12, 24, 48)


def _roll(x: jax.Array, k: int, op: str) -> jax.Array:
    """Trailing window statistic over x[t-k+1..t] (partial windows at the start)."""
    if op == "sum":
        return jax.lax.reduce_window(x, 0.0, jax.lax.add, (k,), (1,), [(k - 1, 0)])
    if op == "max":
        return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (k,), (1,), [(k - 1, 0)])
    if op == "min":
        return jax.lax.reduce_window(x, jnp.inf, jax.lax.min, (k,), (1,), [(k - 1, 0)])
    raise ValueError(op)


def _mean(x, k):
    return _roll(x, k, "sum") / k


def _std(x, k):
    m = _mean(x, k)
    v = _mean(x * x, k) - m * m
    return jnp.sqrt(jnp.maximum(v * k / (k - 1), 1e-12))  # ddof = 1 as pandas


def _lag(x, k):
    return jnp.concatenate([jnp.repeat(x[:1], k), x[:-k]])


def compute_features(close: jax.Array, high: jax.Array, low: jax.Array,
                     volume: jax.Array) -> jax.Array:
    """[n] arrays -> [n, 50] float32 features."""
    close = close.astype(jnp.float32)
    x = jnp.log(close / close[0])  # log price relative to the first bar (O(0.1))
    r = jnp.concatenate([jnp.zeros((1,), jnp.float32), jnp.diff(x)])
    lv = jnp.log(jnp.maximum(volume, 1.0) / 1e6)
    lh = jnp.log(high / close)
    ll = jnp.log(close / low)
    hl = jnp.log(high / low)
    f = [r, hl, lh, ll, lv, lv - _lag(lv, 1)]  # 6
    f += [_std(r, k) for k in WINDOWS]  # 5 realized vol
    f += [x - _lag(x, k) for k in WINDOWS]  # 5 momentum
    for k in (5, 10, 20, 30, 48):  # 5 z-scores of log price (v1 mean reversion uses k = 20)
        f.append((x - _mean(x, k)) / jnp.maximum(_std(x, k), 1e-6))
    for a, b in ((3, 12), (5, 20), (6, 24), (10, 48), (12, 48)):  # 5 MA spreads (log)
        f.append(_mean(x, a) - _mean(x, b))
    f += [_mean(jnp.abs(r), k) for k in WINDOWS]  # 5 mean absolute return
    f += [x - _roll(x, k, "max") for k in (6, 12, 24, 48)]  # 4 distance from rolling max
    f += [x - _roll(x, k, "min") for k in (6, 12, 24, 48)]  # 4 distance from rolling min
    f += [_mean(hl, k) for k in (6, 12, 24, 48)]  # 4 mean range
    for k in (6, 24, 48):  # 3 volume z-scores
        f.append((lv - _mean(lv, k)) / jnp.maximum(_std(lv, k), 1e-6))
    f.append(_mean(lv, 6) - _mean(lv, 48))  # 1
    f.append(_mean((r > 0).astype(jnp.float32), 12))  # 1
    f.append((jnp.abs(r) > 4.0 * _lag(_std(r, 48), 1)).astype(jnp.float32))  # 1 jump flag
    f.append(_std(r, 6) / jnp.maximum(_std(r, 48), 1e-8))  # 1 short/long vol ratio
    out = jnp.stack(f, axis=-1)
    assert out.shape[-1] == N_FEATURES, out.shape
    return out


def realized_vol(close: jax.Array, k: int = 24) -> jax.Array:
    """Trailing std of hourly log returns over k bars (cost model input; causal)."""
    x = jnp.log(close.astype(jnp.float32) / close[0])
    r = jnp.concatenate([jnp.zeros((1,), jnp.float32), jnp.diff(x)])
    return _std(r, k)
