"""Pure-JAX port of AlphaPulse `MarketDataSimulator` at commit 7e29554d (the simulator of v1).

Reference: checks/data/alphapulse_market_simulator_7e29554d.py (archived copy of
src/alpha_pulse/research/empirical_validation/simulation/market_simulator.py).

The port reproduces the *distribution* of the original, not its random stream (numpy's global
Mersenne Twister vs. JAX's counter-based PRNG). Step by step, for i = 1..n-1 with regime R_i:

    R_0 = SIDEWAYS;  R_i ~ P[R_{i-1}, :]                         (discrete-time chain, 1 h step)
    with probability P(Poisson(lambda(R_i) dt) > 0):  X += N(mu_J, sigma_J^2)   (one jump at most)
    X += [mu(R_i) - kappa(R_i) (X - X_0)] dt + sigma(R_i) sqrt(dt) eps
    volume_i = 1e6 (1 + sigma(R_i)) (1 + 10 |X_i - X_{i-1}|) LogNormal(0, 0.5);  volume_0 = 0
    open = S (1 + N(0, 0.001)), high = S (1 + |N(0, 0.002)|), low = S (1 - |N(0, 0.002)|),
    then high = max(high, open, close), low = min(low, open, close).

Drawing the jump indicator as a Bernoulli with p = 1 - exp(-lambda dt) is exactly the event
{Poisson(lambda dt) > 0} that the original tests. The news and bid/ask columns of the original do
not feed back into prices and are not used by any v1 strategy; they are not ported (the
half-spread of the bid/ask columns, 0.05%, is used by the cost model).

`apply_condition` ports v1's `modify_data_for_market_condition` with one change: the volatility
scale is a constant fixed from the model parameters (config.model_annual_vol), not the realized
full-sample standard deviation of the path, which looked ahead (docs/b-leakage-audit.md).

v1's transform sets open_t = close_{t-1} but keeps high and low around close_t, so the open lies
outside [low, high] in every bar whose return is not zero (protocol amendment A9). The bar
convention `bars` = "v1" (default) reproduces that; "consistent" extends high and low to the open.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .config import SimParams, check_bars


class Path(NamedTuple):
    open: jax.Array
    high: jax.Array
    low: jax.Array
    close: jax.Array
    volume: jax.Array
    regime: jax.Array  # int32
    jump: jax.Array  # bool: a jump occurred at this step (diagnostic; the original does not store it)


def _as_jnp(p: SimParams) -> SimParams:
    return SimParams(*[jnp.asarray(x, jnp.float32) if not isinstance(x, int) else x for x in p])


def simulate_regimes(key: jax.Array, p: SimParams, n_steps: int) -> jax.Array:
    """Regime path of length n_steps started in p.init_regime (`simulate_regime_path`)."""
    logP = jnp.log(jnp.asarray(p.P, jnp.float32))

    def step(cur, k):
        nxt = jax.random.categorical(k, logP[cur]).astype(jnp.int32)
        return nxt, nxt

    keys = jax.random.split(key, n_steps - 1)
    init = jnp.int32(p.init_regime)
    _, rest = jax.lax.scan(step, init, keys)
    return jnp.concatenate([init[None], rest])


def simulate_path(key: jax.Array, p: SimParams, n_steps: int) -> Path:
    """One path of `simulate_price_path(n_steps)` with a simulated regime path."""
    p = _as_jnp(p)
    k_reg, k_jump_u, k_jump_n, k_eps, k_vol, k_o, k_h, k_l = jax.random.split(key, 8)
    regimes = simulate_regimes(k_reg, p, n_steps)
    r = regimes[1:]
    n = n_steps - 1
    jump_prob = 1.0 - jnp.exp(-p.jump_lambda[r] * p.dt)
    jump = jax.random.uniform(k_jump_u, (n,)) < jump_prob
    jump_size = p.jump_mean[r] + p.jump_std[r] * jax.random.normal(k_jump_n, (n,))
    eps = jax.random.normal(k_eps, (n,))
    x0 = jnp.log(jnp.float32(p.s0))

    def step(x, inp):
        j, js, e, mu, kap, sig = inp
        x = x + jnp.where(j, js, 0.0)
        drift = mu - kap * (x - x0)
        x = x + drift * p.dt + sig * jnp.sqrt(p.dt) * e
        return x, x

    _, xs = jax.lax.scan(step, x0, (jump, jump_size, eps, p.drift[r], p.kappa[r], p.vol[r]))
    logp = jnp.concatenate([x0[None], xs])
    close = jnp.exp(logp)
    dlog = jnp.abs(jnp.diff(logp))
    vol_noise = jnp.exp(0.5 * jax.random.normal(k_vol, (n,)))
    volume = p.base_volume * (1.0 + p.vol[r]) * (1.0 + 10.0 * dlog) * vol_noise
    volume = jnp.concatenate([jnp.zeros((1,), jnp.float32), volume])
    open_ = close * (1.0 + 0.001 * jax.random.normal(k_o, (n_steps,)))
    high = close * (1.0 + jnp.abs(0.002 * jax.random.normal(k_h, (n_steps,))))
    low = close * (1.0 - jnp.abs(0.002 * jax.random.normal(k_l, (n_steps,))))
    high = jnp.maximum(high, jnp.maximum(open_, close))
    low = jnp.minimum(low, jnp.minimum(open_, close))
    jump_full = jnp.concatenate([jnp.zeros((1,), bool), jump])
    return Path(open_, high, low, close, volume, regimes, jump_full)


def apply_condition(path: Path, transform: jax.Array, scale: jax.Array, trend: jax.Array,
                    bars: str = "v1") -> Path:
    """v1 `modify_data_for_market_condition`, with a path-independent volatility scale.

    r'_i = r_i * scale + trend_per_hour,  close' = close_0 * prod(1 + r'),
    high' = close' (1 + |r'|/2), low' = close' (1 - |r'|/2), open'_i = close'_{i-1},
    volume' = volume * (1 + 0.3 scale).  `transform` = 0 returns the path unchanged.

    `bars` = "consistent" then sets high' = max(high', open', close') and low' = min(low', open',
    close'); every other field, and the whole path when `transform` = 0, is as with "v1".
    """
    check_bars(bars)
    c = path.close
    r = c[1:] / c[:-1] - 1.0
    r2 = r * scale + trend
    c2 = c[0] * jnp.concatenate([jnp.ones((1,), c.dtype), jnp.cumprod(1.0 + r2)])
    ar = jnp.concatenate([jnp.zeros((1,), c.dtype), jnp.abs(r2)])
    new = Path(
        open=jnp.concatenate([c2[:1], c2[:-1]]),
        high=c2 * (1.0 + 0.5 * ar),
        low=c2 * (1.0 - 0.5 * ar),
        close=c2,
        volume=path.volume * (1.0 + 0.3 * scale),
        regime=path.regime,
        jump=path.jump,
    )
    if bars == "consistent":
        new = new._replace(high=jnp.maximum(new.high, jnp.maximum(new.open, new.close)),
                           low=jnp.minimum(new.low, jnp.minimum(new.open, new.close)))
    t = transform > 0.5
    return Path(*[jnp.where(t, a, b) if a.dtype != jnp.int32 and a.dtype != bool else b
                  for a, b in zip(new, path)])


def simulate_batch(key: jax.Array, p: SimParams, n_paths: int, n_steps: int) -> Path:
    return jax.vmap(lambda k: simulate_path(k, p, n_steps))(jax.random.split(key, n_paths))
