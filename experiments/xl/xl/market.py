"""Market pass on XL paths: hourly bars, M1's features per asset, per-asset ELTRA outputs.

One episode = one market path of `warmup + horizon + 1` hourly bars from one key (M1's
`make_episodes`, with XL's simulator instead of M1's). The path is exogenous: it does not depend on
any action (envs_xl keeps the agent's own permanent impact out of the fundamental). So it is
generated once, before the episode, through M1's environment interface as XL implements it
(`envs_xl.m1_interface`): bars from the same keys and formulas as `XLEnv`, then M1's per-asset
functions (`compute_features`, `realized_vol`, `eltra_outputs`) with each asset as one M1
environment. ELTRA's weights are shared by all assets.

The environment pass (`backend.SimBackend`) replays the same keys: it starts from the state at bar
`warmup - 1` taken from this pass, steps one warm-up hour without trading, and then reproduces
`close` exactly (tested in tests/test_market.py).

Decision step k is bar t = warmup + k. Everything an agent sees at step k uses bars <= t.
"""
from __future__ import annotations

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import paths  # noqa: F401
from envs_xl import EnvConfig as XLEnvConfig, XLEnv, default_params, make_config  # noqa: E402
from envs_xl.config import EnvParams  # noqa: E402
from envs_xl.m1_interface import Path  # noqa: E402
from m1.config import EltraConfig  # noqa: E402
from m1.eltra import EltraState  # noqa: E402
from m1.features import compute_features, realized_vol  # noqa: E402
from m1.market import Normalizer, _rule_inputs, eltra_outputs  # noqa: E402

from .config import RunCfg  # noqa: E402

F32 = jnp.float32


# ------------------------------------------------------------------------------------------------
# Environment configuration and parameters of a run
# ------------------------------------------------------------------------------------------------
def env_config(rc: RunCfg) -> XLEnvConfig:
    """The XL env of a run: the episode covers warm-up and horizon, so its clock is the bar index."""
    return make_config(rc.preset, execution=rc.execution, episode_hours=rc.warmup + rc.horizon)


def env_params(rc: RunCfg) -> EnvParams:
    """Default XL parameters with the stress-onset windows moved past the warm-up: onsets fall in
    [warmup + lo, warmup + hi), lo = min(24, H/4), hi = max(H/2, lo + 1) of the decision horizon H
    (envs_xl's rule for an episode of H hours), so no stress falls in the warm-up."""
    p = default_params(make_config(rc.preset, execution=rc.execution, episode_hours=rc.horizon))
    w = float(rc.warmup)
    return p._replace(crash_start=p.crash_start + w, shift_start=p.shift_start + w,
                      drought_start=p.drought_start + w, corr_start=p.corr_start + w)


def with_switches(params: EnvParams, sw: jax.Array) -> EnvParams:
    """Scenario switches (crash, vol_shift, drought, corr) as traced floats: one compiled program
    for every condition, one condition per environment."""
    sw = sw.astype(F32)
    return params._replace(crash_on=sw[0], shift_on=sw[1], drought_on=sw[2], corr_on=sw[3])


# ------------------------------------------------------------------------------------------------
# Market path (envs_xl.m1_interface.simulate_path, plus the log fundamental)
# ------------------------------------------------------------------------------------------------
def market_path(key, cfg: XLEnvConfig, params: EnvParams, n_steps: int):
    """Same keys, scan and bars as `envs_xl.m1_interface.simulate_path` (tested equal), plus the
    log fundamental x [n, N] needed to start the environment pass exactly at a given bar."""
    cfg = dataclasses.replace(cfg, execution=True, episode_hours=max(cfg.episode_hours, n_steps))
    env = XLEnv(cfg)
    p = params
    k0, k1 = jax.random.split(key)
    s, _ = env.reset(k0, p)

    def body(s, k):
        s = env._plan_hour(s, k, p)
        o = p.p0 * jnp.exp(s.x_hour0)
        c = p.p0 * jnp.exp(s.x_end)
        hi = p.p0 * jnp.exp(s.x_hour0 + jnp.maximum(s.path.max(0), 0.0))
        lo = p.p0 * jnp.exp(s.x_hour0 + jnp.minimum(s.path.min(0), 0.0))
        hi = jnp.maximum(hi, jnp.maximum(o, c))
        lo = jnp.minimum(lo, jnp.minimum(o, c))
        vol = s.vol.sum(0) * c
        s = s._replace(x=s.x_end, t=s.t + 1)
        return s, (o, hi, lo, c, vol, s.regime, s.jump, s.x)

    _, (o, hi, lo, c, vol, reg, jump, x) = jax.lax.scan(body, s, jax.random.split(k1, n_steps - 1))
    first = lambda a, v: jnp.concatenate([v[None], a])  # noqa: E731
    p0 = p.p0.astype(F32)
    path = Path(open=first(o, p0), high=first(hi, p0), low=first(lo, p0), close=first(c, p0),
                volume=first(vol, jnp.zeros_like(p0)), regime=first(reg, s.regime),
                jump=first(jump, jnp.zeros(p0.shape, bool)))
    return path, first(x, jnp.zeros_like(p0))


# ------------------------------------------------------------------------------------------------
# Episodes
# ------------------------------------------------------------------------------------------------
class MarketEp(NamedTuple):
    """One episode of market data, asset axis last but one; step k is bar t = warmup + k.

    Observables use bars <= t. `x_prev`, `reg_prev`, `ret_prev` (bar warmup - 1) start the
    environment pass; `regime` is latent (diagnostics and ELTRA labels; never observed)."""

    key: jax.Array  # [2] episode key (market keys of both passes)
    switches: jax.Array  # [4] scenario switches of the episode
    x_prev: jax.Array  # [N] log fundamental at bar warmup - 1
    reg_prev: jax.Array  # [] regime of bar warmup - 1
    ret_prev: jax.Array  # [N] log return of bar warmup - 1
    close: jax.Array  # [H, N] close_t (fundamental)
    volume: jax.Array  # [H, N] notional volume of bar t (observable)
    sigma: jax.Array  # [H, N] trailing 24-bar std of hourly log returns at t (M1)
    ret: jax.Array  # [H, N] log return of bar t
    skb: jax.Array  # [H, N, 8] ELTRA outputs at t (zeros [H, N, 1] if not requested)
    feats: jax.Array  # [H, N, 50] standardized raw features at t (zeros [H, N, 1] if not)
    rules: jax.Array  # [H, N, 6] inputs of M1's v1 rules at t (zeros [H, N, 1] if not)
    filt: jax.Array  # [H, 5] reference-filter posterior at t (zeros [H, 1] if not)
    regime: jax.Array  # [H] latent regime of bar t
    elig: jax.Array  # [H, N] slot tradable after the decision at t (1 in the simulator)
    slot: jax.Array  # [H, N] identity of the asset in each slot (constant in the simulator)


class Need(NamedTuple):
    """What a consumer needs from the market pass (static)."""

    skb: bool = False
    feats: bool = False
    rules: bool = False
    filt: bool = False


def episode_keys(pool_key, start: int, n: int) -> jax.Array:
    """Keys of episodes start .. start + n - 1 of a pool: fold_in(pool_key, e)."""
    return jax.vmap(lambda e: jax.random.fold_in(pool_key, e))(start + jnp.arange(n))


def _paths(keys, switches, cfg: XLEnvConfig, params: EnvParams, n_bars: int):
    def one(k, sw):
        return market_path(k, cfg, with_switches(params, sw), n_bars)

    return jax.vmap(one)(keys, switches)


def raw_features(path: Path) -> jax.Array:
    """[n, N] bars -> [N, n, 50] M1 features, one asset per M1 environment."""
    sw = lambda a: jnp.swapaxes(a, -1, -2)  # noqa: E731
    return jax.vmap(compute_features)(sw(path.close), sw(path.high), sw(path.low), sw(path.volume))


def make_market(keys, switches, rc: RunCfg, params: EnvParams, need: Need,
                eltra: EltraState | None = None, ecfg: EltraConfig | None = None,
                norm: Normalizer | None = None, feat_keep: jax.Array | None = None,
                skb_override: jax.Array | None = None) -> MarketEp:
    """Market data of a batch of episodes [E] (episodes processed in chunks of
    `rc.market_chunk`, which bounds memory and does not change any number).

    `skb_override` [E, H, N, 8]: ELTRA outputs loaded from the cache (same numbers as computing
    them here, up to the cache's float16 storage). `feat_keep` [50] multiplies the raw features
    before ELTRA (0 removes a feature: XL-1's second input set)."""
    cfg = env_config(rc)
    n, H, W = rc.n_bars(), rc.horizon, rc.warmup
    t = W + jnp.arange(H)
    E = keys.shape[0]
    want_skb = need.skb and skb_override is None

    def chunk(args):
        k, sw = args
        path, x = _paths(k, sw, cfg, params, n)  # [e, n, N]
        e = k.shape[0]
        N = path.close.shape[-1]
        close_am = jnp.swapaxes(path.close, -1, -2)  # [e, N, n]
        raw = None
        if want_skb or need.feats:
            raw = jax.vmap(raw_features)(path)  # [e, N, n, 50]
            if feat_keep is not None:
                raw = raw * feat_keep
        if want_skb:
            out = eltra_outputs(eltra, raw.reshape(e * N, n, -1), t, ecfg,
                                min(rc.eltra_chunk, e * N * H))
            skb = jnp.swapaxes(out.reshape(e, N, H, -1), 1, 2)  # [e, H, N, 8]
        else:
            skb = jnp.zeros((e, H, N, 1), F32)
        if need.feats:
            f = jnp.clip((raw[:, :, t] - norm.mu) / norm.sd, -10, 10)
            feats = jnp.swapaxes(f, 1, 2)
        else:
            feats = jnp.zeros((e, H, N, 1), F32)
        sig = jax.vmap(jax.vmap(realized_vol))(close_am)  # [e, N, n]
        lr = jnp.log(path.close[:, 1:] / path.close[:, :-1])
        lr = jnp.concatenate([jnp.zeros((e, 1, N), F32), lr], axis=1)
        if need.rules:
            rules = jnp.swapaxes(jax.vmap(jax.vmap(_rule_inputs))(close_am)[:, :, t], 1, 2)
        else:
            rules = jnp.zeros((e, H, N, 1), F32)
        if need.filt:
            from .eltra_xl import forward_filter  # noqa: PLC0415
            post = jax.vmap(lambda c, v, s: forward_filter(c, v, with_switches(params, s), rc))(
                path.close, path.volume, sw)
            filt = post[:, t]
        else:
            filt = jnp.zeros((e, H, 1), F32)
        return MarketEp(
            key=k, switches=sw, x_prev=x[:, W - 1], reg_prev=path.regime[:, W - 1],
            ret_prev=x[:, W - 1] - x[:, W - 2], close=path.close[:, t], volume=path.volume[:, t],
            sigma=jnp.swapaxes(sig[:, :, t], 1, 2), ret=lr[:, t], skb=skb, feats=feats,
            rules=rules, filt=filt, regime=path.regime[:, t],
            elig=jnp.ones((e, H, N), F32),
            slot=jnp.broadcast_to(jnp.arange(N, dtype=jnp.int32), (e, H, N)))

    c = max(1, min(rc.market_chunk, E))
    if E % c:
        c = 1
    split = lambda a: a.reshape(E // c, c, *a.shape[1:])  # noqa: E731
    out = jax.lax.map(chunk, (split(keys), split(switches.astype(F32))))
    ep = jax.tree_util.tree_map(lambda a: a.reshape(E, *a.shape[2:]), out)
    if skb_override is not None:
        ep = ep._replace(skb=skb_override.astype(F32))
    return ep
