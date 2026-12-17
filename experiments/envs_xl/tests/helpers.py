"""Rollout helpers shared by the tests."""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from envs_xl import Action, XLEnv


def constant_action(env: XLEnv, w: float = 0.0, aggr: float = 0.0, passive: float = 0.0) -> Action:
    n = env.n
    return Action(jnp.full(n, w, jnp.float32), jnp.full(n, aggr, jnp.float32), jnp.full(n, passive, jnp.float32))


def full(s0, a, s1, r, d, info):
    return s0, a, s1, r, d, info


@partial(jax.jit, static_argnames=("env", "n_steps", "batch", "random_actions", "collect"))
def rollout(env: XLEnv, params, key, n_steps: int, batch: int, action: Action | None = None,
            random_actions: bool = False, collect=full):
    """vmap over ``batch`` environments, scan ``n_steps`` env.step calls (no auto-reset).

    Returns (final states, collect(per-step outputs)) with leading axes (batch, n_steps, ...)."""
    if action is None:
        action = env.zero_action()

    def one(k):
        k0, k1 = jax.random.split(k)
        s, o = env.reset(k0, params)

        def body(carry, kk):
            s = carry
            ka, ks = jax.random.split(kk)
            a = env.sample_action(ka) if random_actions else action
            s2, o2, r, d, info = env.step(s, a, ks, params)
            return s2, collect(s, a, s2, r, d, info)

        s, out = jax.lax.scan(body, s, jax.random.split(k1, n_steps))
        return s, out

    return jax.vmap(one)(jax.random.split(key, batch))
