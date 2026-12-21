"""PPO through the real-data replay (docs/hrl-search.md, section 8.3, item 2).

`fit(...)` trains one arm of `xl.arms` for one seed on training episodes of the replay
(`xl.real.RealBackend`): at PPO iteration u it draws `rc.n_envs` starts from the admissible starts
of one training block (`xl.real_sampler`, key fold_in(data_key, u)), builds their market data
(`xl.real.make_market(..., block=, fold=)`, which re-validates every start), and runs
`update`: the rollout of `xl.arms.rollout` on the replay and M1's PPO update of every level,
exactly as `xl.arms.make_update` does in the simulator.

Slots and the recurrent EOA. In the rollout the EOA's hidden state belongs to the asset
(`arms.gather_state`); PPO re-evaluates each (episode, slot) sequence from a zero state. The two
agree only if no slot changes asset inside an episode, so training episodes are cut there: the
sampler admits only starts whose slots are constant over the episode (month starts and ends of
listing episodes excluded). Re-evaluation by asset identity was the alternative; it would replace
M1's per-sequence PPO update (and its minibatching over sequences) by a joint update of every
slot of an episode, a change to shared code that the cut avoids (docs/decisions/XL.md,
2026-12-21). Tested: the re-evaluation reproduces the rollout's values and log-probabilities on
the replay, hourly and at 5 minutes; with a slot change it would not.

What `update` returns: the new parameters, optimiser states and M1's PPO statistics per level
(policy loss, value loss, entropy, approximate KL). It computes no return of the policy.

Not here: the flat agent's per-slice retargeting on the replay (item 4; `RealBackend.hour`
raises), the walk-forward campaign (item 6), ledger rows (item 7), confirmation fits (item 8;
confirmation seeds are refused, `xl.confirm.check_seeds`).
"""
from __future__ import annotations

import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import paths  # noqa: F401
from m1 import ppo as ppo_mod  # noqa: E402

from . import arms as A  # noqa: E402
from . import confirm as CF  # noqa: E402
from . import real as R  # noqa: E402
from .market import Need  # noqa: E402
from . import real_inputs as RI  # noqa: E402
from .real_sampler import TRAIN_BLOCKS, draw_starts, validate_train_starts  # noqa: E402


class RealEnvParams(NamedTuple):
    """`params_env` of the replay: RealBackend ignores it; kept for the arms' interface."""
    v0: jax.Array


def env_params(backend: R.RealBackend) -> RealEnvParams:
    return RealEnvParams(jnp.float32(backend.cfg.initial_value))


def make_update(spec: A.ArmSpec, backend: R.RealBackend, block: str, fold: int | None):
    """update(params, opt_states, ep [E], policy_key, u, lr) -> (params, opt_states, stats), for
    episodes of one training block. Before the compiled update, the batch's starts (ep.key[:, 0],
    set by `make_market`) are validated for that block (`validate_train_starts`) and its slots
    checked against the source's at those hours, so a test-block batch is refused."""
    if block not in TRAIN_BLOCKS:
        raise PermissionError(f"no training on block {block!r}: one of {TRAIN_BLOCKS}")
    inner = jax.jit(_make_update(spec, backend))
    H = backend.rc.horizon
    slots = np.asarray(backend.src.slots)

    def update(params, opt_states, ep, policy_key, u, lr):
        st = np.asarray(ep.key[:, 0]).astype(np.int64)
        validate_train_starts(st, backend.src, H, block, fold)
        if not np.array_equal(np.asarray(ep.slot), slots[st[:, None] + np.arange(H)[None]]):
            raise PermissionError("the batch's slots are not the source's at its starts")
        return inner(params, opt_states, ep, policy_key, u, lr)

    update.inner = inner
    return update


def _make_update(spec: A.ArmSpec, backend: R.RealBackend):
    """The unchecked update: `xl.arms.make_update` without its episode-return log. Private:
    `fit` builds its batches with `make_market(block=...)`, which validates them."""
    rc = backend.rc
    levels = A.level_names(spec)
    pe = env_params(backend)

    def update(params, opt_states, ep, policy_key, u, lr):
        opt = ppo_mod.make_optimizer(lr, rc.ppo)
        kp = jax.random.fold_in(policy_key, u + 1)
        k_roll, k_upd = jax.random.split(kp)
        E = ep.key.shape[0]
        trajs, hi = jax.vmap(lambda e, k: A.rollout(params, e, k, spec, backend, pe))(
            ep, jax.random.split(k_roll, E))
        if "eoa" in trajs:
            trajs["eoa"] = A._flatten_eoa(trajs["eoa"])
        new_p, new_o, stats = {}, {}, {}
        for i, lv in enumerate(levels):
            gamma = rc.ppo.gamma ** A.level_interval(lv, rc)
            new_p[lv], new_o[lv], stats[lv] = ppo_mod.update(
                params[lv], opt_states[lv], trajs[lv], jax.random.fold_in(k_upd, i),
                A._apply_seq(lv, rc), opt, rc.ppo, gamma, rc.ppo.ent_coef)
        bad = jnp.max(hi.bad)  # 1 if any policy output was not finite in the rollout
        return new_p, new_o, dict(stats=stats, bad=bad)

    return update


def need_of(spec: A.ArmSpec) -> Need:
    return Need(skb=spec.uses_eltra, feats=spec.needs_feats)


def fit(spec: A.ArmSpec, backend: R.RealBackend, starts: np.ndarray, block: str,
        fold: int | None, seed: int, lr: float, n_updates: int, norm=None, skb_table=None,
        skb_dim: int = A.SKB_DIM, data_seed: int = 0, log=print) -> dict:
    """Train `spec` for one seed. Returns params, optimiser states, PPO statistics per update and
    timings (ticks = simulated decision hours; compile and market time reported apart)."""
    CF.check_seeds([seed], None)  # exploration seeds only
    if block not in TRAIN_BLOCKS:  # a fold's test block is evaluation only
        raise PermissionError(f"no training on block {block!r}: one of {TRAIN_BLOCKS}")
    if spec.skb == "filter":
        raise ValueError("the filter arm needs the simulator's model")
    rc = backend.rc
    need = need_of(spec)
    validate_train_starts(starts, backend.src, rc.horizon, block, fold)
    if need.skb and not isinstance(skb_table, RI.SkbTable):
        raise ValueError("an ELTRA arm needs the cached ELTRA outputs (real_inputs.skb_table)")
    if need.feats and not isinstance(norm, RI.FoldNormalizer):
        raise ValueError("a raw-feature arm needs a normaliser fitted on real data "
                         "(real_inputs.fit_normalizer)")
    RI.check_inputs(backend.src, starts, rc.horizon, block, fold, norm if need.feats else None,
                    skb_table if need.skb else None)
    policy_key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), 99), seed)
    data_key = jax.random.fold_in(jax.random.PRNGKey(20261221), data_seed)
    lr = jnp.float32(lr)
    params, opt = jax.jit(A.make_init(spec, rc, backend.n, skb_dim))(policy_key, lr)
    upd = make_update(spec, backend, block, fold).inner  # batches built and validated below
    stats, t_mkt, t_upd, t_comp, comp = [], 0.0, 0.0, 0.0, None
    for u in range(n_updates):
        t0 = time.perf_counter()
        h0 = draw_starts(jax.random.fold_in(data_key, u), starts, rc.n_envs)
        ep = R.make_market(h0, backend.src, rc.horizon, need, norm=norm, block=block, fold=fold,
                           skb_table=skb_table)
        jax.block_until_ready(ep)
        dm = time.perf_counter() - t0
        if comp is None:
            t0 = time.perf_counter()
            comp = upd.lower(params, opt, ep, policy_key, jnp.int32(u), lr).compile()
            t_comp = time.perf_counter() - t0
        else:
            t_mkt += dm
        t0 = time.perf_counter()
        params, opt, st = comp(params, opt, ep, policy_key, jnp.int32(u), lr)
        jax.block_until_ready(params)
        du = time.perf_counter() - t0
        if u > 0 or n_updates == 1:
            t_upd += du
        stats.append(jax.tree_util.tree_map(np.asarray, st))
    timed = max(n_updates - 1, 1)
    ticks = timed * rc.n_envs * rc.horizon
    finite = bool(all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(params)))
    out = dict(arm=spec.name, mode=rc.mode, seed=seed, block=block, fold=fold, n_envs=rc.n_envs,
               horizon=rc.horizon, updates=n_updates, params_finite=finite,
               bad_rollouts=int(sum(float(s["bad"]) > 0 for s in stats)),
               compile_s=t_comp, update_s=t_upd, market_s=t_mkt, timed_updates=timed,
               ticks_per_s=ticks / max(t_upd, 1e-9),
               ticks_per_s_with_market=ticks / max(t_upd + t_mkt, 1e-9),
               n_params={lv: A.n_params(params[lv]) for lv in params},
               params=jax.tree_util.tree_map(np.asarray, params), stats=stats)
    log(f"fit {spec.name} {rc.mode} seed {seed} {block}/{fold}: {n_updates} updates, "
        f"{out['ticks_per_s']:,.0f} ticks/s (update), {out['ticks_per_s_with_market']:,.0f} "
        f"with the market pass, compile {t_comp:.1f}s, finite {finite}")
    return out
