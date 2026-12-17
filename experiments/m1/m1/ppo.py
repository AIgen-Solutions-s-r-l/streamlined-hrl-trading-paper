"""PPO update for one level of a hierarchy (or the flat agent), env-major arrays [N, T, ...].

Trajectories come from complete, synchronized episodes, so recurrent policies are re-evaluated
from a zero hidden state over the whole sequence (no mid-sequence resets). Each level has its own
time axis (its decision epochs) and discount gamma**K per epoch (semi-MDP, paper Sec. 4.2).

Masks: `pmask` marks steps whose action affected the environment (policy loss); `vmask` marks
steps whose state belongs to the level's task (value loss). `done` ends a task (an episode, or one
parent order for the execution agent): no bootstrapping across it.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import optax

from .config import PPOConfig
from .nets import gaussian_entropy, gaussian_logp


class Traj(NamedTuple):
    obs: jax.Array  # [N, T, o]
    act: jax.Array  # [N, T, a]
    logp: jax.Array  # [N, T]
    value: jax.Array  # [N, T]
    reward: jax.Array  # [N, T] (scaled)
    done: jax.Array  # [N, T] float
    pmask: jax.Array  # [N, T] float
    vmask: jax.Array  # [N, T] float


def gae(traj: Traj, gamma: float, lam: float):
    def one(r, v, d):
        v_next = jnp.concatenate([v[1:], jnp.zeros((1,))])

        def step(g, x):
            r_t, v_t, vn_t, d_t = x
            delta = r_t + gamma * (1.0 - d_t) * vn_t - v_t
            g = delta + gamma * lam * (1.0 - d_t) * g
            return g, g

        _, adv = jax.lax.scan(step, 0.0, (r, v, v_next, d), reverse=True)
        return adv

    adv = jax.vmap(one)(traj.reward, traj.value, traj.done)
    return adv, adv + traj.value


def _masked_mean(x, m):
    return (x * m).sum() / jnp.maximum(m.sum(), 1.0)


def update(params, opt_state, traj: Traj, key, apply_seq: Callable, opt: optax.GradientTransformation,
           cfg: PPOConfig, gamma: float, ent_coef):
    """apply_seq(params, obs [n, T, o]) -> (mean [n,T,a], log_std [a], value [n,T])."""
    adv, ret = gae(traj, gamma, cfg.gae_lambda)
    n_env = traj.obs.shape[0]
    mb = n_env // cfg.minibatches

    def loss_fn(params, b, adv_b, ret_b):
        mean, log_std, v = apply_seq(params, b.obs)
        logp = gaussian_logp(mean, log_std, b.act)
        ratio = jnp.exp(logp - b.logp)
        a_mu = _masked_mean(adv_b, b.pmask)
        a_sd = jnp.sqrt(_masked_mean((adv_b - a_mu) ** 2, b.pmask)) + 1e-8
        a_n = (adv_b - a_mu) / a_sd
        pg = -jnp.minimum(ratio * a_n, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * a_n)
        pg = _masked_mean(pg, b.pmask)
        # no value clipping: a clip in absolute units would bound how fast the critic can move
        # and would depend on the reward scale of each level (independent review, 2026-12-17)
        vl = _masked_mean(0.5 * (v - ret_b) ** 2, b.vmask)
        ent = gaussian_entropy(log_std)
        total = pg + cfg.vf_coef * vl - ent_coef * ent
        approx_kl = _masked_mean((ratio - 1) - jnp.log(ratio), b.pmask)
        return total, jnp.stack([pg, vl, ent, approx_kl])

    def epoch(carry, k):
        params, opt_state = carry
        perm = jax.random.permutation(k, n_env).reshape(cfg.minibatches, mb)

        def minibatch(carry, idx):
            params, opt_state = carry
            b = jax.tree_util.tree_map(lambda x: x[idx], traj)
            (_, stats), g = jax.value_and_grad(loss_fn, has_aux=True)(params, b, adv[idx], ret[idx])
            upd, opt_state = opt.update(g, opt_state, params)
            return (optax.apply_updates(params, upd), opt_state), stats

        (params, opt_state), stats = jax.lax.scan(minibatch, (params, opt_state), perm)
        return (params, opt_state), stats.mean(0)

    (params, opt_state), stats = jax.lax.scan(epoch, (params, opt_state),
                                              jax.random.split(key, cfg.epochs))
    return params, opt_state, stats.mean(0)


def make_optimizer(lr, cfg: PPOConfig) -> optax.GradientTransformation:
    return optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr, eps=1e-5))
