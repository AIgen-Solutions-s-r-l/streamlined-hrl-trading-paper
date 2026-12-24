"""Episode construction: simulated paths -> scenario transform -> features -> ELTRA (SKB) outputs.

Prices are exogenous (impact is temporary), so a whole episode of market data is generated at
reset, vectorized over environments, and the environment step only indexes it. ELTRA is frozen
during RL training; its outputs for every decision bar of the episode are computed once per
episode, in batch. Splits are separate PRNG streams: train, validation and test keys are derived
with distinct fold-in constants (`split_key`), so no path is shared between splits.
"""
from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .config import EltraConfig, EnvConfig, SimParams
from .eltra import Bank, EltraState, make_bank, skb_outputs
from .features import compute_features, realized_vol
from .simulator import apply_condition, simulate_batch

SPLITS = {"eltra_train": 11, "eltra_calib": 12, "rl_train": 13, "validation": 21, "test": 31}


def split_key(root: jax.Array, split: str) -> jax.Array:
    return jax.random.fold_in(root, SPLITS[split])


class Episodes(NamedTuple):
    """Env-major arrays for one episode of `horizon` decision steps; step k is bar t = warmup + k.

    Observables at step k use bars <= t; close_next and volume_next are bar t+1 and are used only
    by the execution model and for marking, after the decision.
    """

    close: jax.Array  # [N, H] close_t
    close_next: jax.Array  # [N, H] close_{t+1}
    volume: jax.Array  # [N, H] volume_t (observable)
    volume_next: jax.Array  # [N, H] volume_{t+1} (execution only)
    sigma: jax.Array  # [N, H] trailing 24-bar std of log returns at t
    ret: jax.Array  # [N, H] log return of bar t
    feats: jax.Array  # [N, H, 50] standardized features at t (zeros if not requested)
    skb: jax.Array  # [N, H, n_skb] ELTRA outputs at t (zeros if not requested)
    regime: jax.Array  # [N, H] latent regime of bar t (diagnostics only; never observed)
    scenario: jax.Array  # [N]
    rules: jax.Array  # [N, H, 6] inputs of the v1 rules (ma5, ma20, ma10, ma50, z20, mom12)


class Normalizer(NamedTuple):
    mu: jax.Array
    sd: jax.Array


def n_bars(env: EnvConfig) -> int:
    return env.warmup + env.horizon + 1


def simulate_scenarios(key, sim: SimParams, scen: dict, scenario_ids: jax.Array, n: int):
    """Every generator of a campaign draws its bars here. scen["bars"] (a Python string, absent =
    "v1") is the bar convention; it is fixed when the program is traced and consumes no key."""
    paths = simulate_batch(key, sim, scenario_ids.shape[0], n)
    cond = partial(apply_condition, bars=scen.get("bars", "v1"))
    return jax.vmap(cond)(paths, scen["transform"][scenario_ids],
                          scen["scale"][scenario_ids], scen["trend"][scenario_ids])


def _rule_inputs(close: jax.Array) -> jax.Array:
    """Inputs of the v1 baselines at every bar, from closes <= t (pandas semantics: tail(k)).

    Two-pass statistics over explicit windows (relative to the first close) avoid the float32
    cancellation of mean(x^2) - mean(x)^2 in the z-score."""
    c = close.astype(jnp.float32)
    x = c / c[0]
    n = c.shape[0]

    def win(k):
        idx = jnp.clip(jnp.arange(n)[:, None] - jnp.arange(k)[None, :], 0, None)
        return x[idx]

    def ma(k):
        return win(k).mean(-1) * c[0]

    w20 = win(20)
    m20 = w20.mean(-1)
    sd20 = jnp.sqrt(((w20 - m20[:, None]) ** 2).sum(-1) / 19.0)
    z20 = (x - m20) / jnp.maximum(sd20, 1e-12)
    lag12 = x[jnp.clip(jnp.arange(n) - 12, 0, None)]
    mom12 = x / lag12 - 1.0
    return jnp.stack([ma(5), m20 * c[0], ma(10), ma(50), z20, mom12], -1)


def make_episodes(key, n_envs: int, scenario_ids: jax.Array, sim: SimParams, scen: dict,
                  env: EnvConfig, ecfg: EltraConfig, norm: Normalizer,
                  eltra: EltraState | None, need_feats: bool, need_rules: bool = False,
                  eltra_chunk: int = 4096) -> Episodes:
    n = n_bars(env)
    paths = simulate_scenarios(key, sim, scen, scenario_ids, n)
    raw = jax.vmap(compute_features)(paths.close, paths.high, paths.low, paths.volume)
    t = env.warmup + jnp.arange(env.horizon)
    sig = jax.vmap(realized_vol)(paths.close)
    if eltra is not None:
        skb = eltra_outputs(eltra, raw, t, ecfg, eltra_chunk)
    else:
        skb = jnp.zeros((n_envs, env.horizon, 1), jnp.float32)
    if need_feats:
        feats = jnp.clip((raw[:, t] - norm.mu) / norm.sd, -10, 10)
    else:
        feats = jnp.zeros((n_envs, env.horizon, 1), jnp.float32)
    lr = jnp.log(paths.close[:, 1:] / paths.close[:, :-1])
    lr = jnp.concatenate([jnp.zeros((n_envs, 1)), lr], axis=1)
    rules = jax.vmap(_rule_inputs)(paths.close)[:, t] if need_rules else jnp.zeros((n_envs, 1, 1))
    return Episodes(
        close=paths.close[:, t], close_next=paths.close[:, t + 1], volume=paths.volume[:, t],
        volume_next=paths.volume[:, t + 1], sigma=sig[:, t], ret=lr[:, t], feats=feats, skb=skb,
        regime=paths.regime[:, t], scenario=scenario_ids, rules=rules)


def eltra_outputs(state: EltraState, raw: jax.Array, t: jax.Array, ecfg: EltraConfig,
                  chunk: int) -> jax.Array:
    """ELTRA outputs for windows ending at bars t of every environment: raw [N, n, d] ->
    [N, len(t), n_skb]. Windows are processed in chunks of `chunk` (env, bar) pairs to bound
    memory; the result does not depend on the chunk size."""
    n_env = raw.shape[0]
    flat = jnp.stack(jnp.meshgrid(jnp.arange(n_env), t, indexing="ij"), -1).reshape(-1, 2)

    def one(et):
        w = jax.lax.dynamic_slice_in_dim(raw[et[0]], et[1] - ecfg.window + 1, ecfg.window, 0)
        return skb_outputs(state, w, ecfg.n_regimes)

    out = jax.lax.map(one, flat, batch_size=min(chunk, flat.shape[0]))
    return out.reshape(n_env, t.shape[0], -1)


def eltra_bank_scenarios(key, n_paths: int, scen: dict) -> jax.Array:
    """[n_paths] scenario index of every path of `make_eltra_bank(key, n_paths, ...)`."""
    k_s, _ = jax.random.split(key)
    return jax.random.randint(k_s, (n_paths,), 0, scen["scale"].shape[0])


def make_eltra_bank(key, n_paths: int, sim: SimParams, scen: dict, env: EnvConfig,
                    ecfg: EltraConfig) -> Bank:
    """Training/calibration bank for ELTRA: random scenarios, episode-length paths plus the
    target horizon."""
    _, k_p = jax.random.split(key)
    ids = eltra_bank_scenarios(key, n_paths, scen)
    n = n_bars(env) + ecfg.target_horizon
    paths = simulate_scenarios(k_p, sim, scen, ids, n)
    feats = jax.vmap(compute_features)(paths.close, paths.high, paths.low, paths.volume)
    return make_bank(feats, paths.close, paths.regime, ecfg)


def fit_normalizer(bank: Bank) -> Normalizer:
    """Feature standardization from the training bank only (no validation or test data)."""
    from .features import FEATURE_LOOKBACK  # noqa: PLC0415

    f = bank.feats[:, FEATURE_LOOKBACK: bank.hi + 1].reshape(-1, bank.feats.shape[-1])
    return Normalizer(f.mean(0), f.std(0) + 1e-6)
