"""Learning sanity check: PPO beats a random policy on an easy configuration.

Easy configuration: one effective regime with a strong deterministic-looking drift
(0.1% per hour, annual volatility 2%, no jumps, no mean reversion) and no transaction costs, so
holding the maximum weight is optimal. The random policy is the untrained stochastic policy
(Gaussian actions through a sigmoid: mean weight 0.5). Both are evaluated on the same held-out
episodes. This checks that the training loop learns; it is not a result about any method.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from m1 import arms as A, eltra as E, market as M
from m1.config import CostConfig, EltraConfig, EnvConfig, PPOConfig, SimParams, v1_sim_params


def easy_setup():
    base = v1_sim_params()
    five = np.ones(5)
    sim = SimParams(P=base.P, drift=8.76 * five, vol=0.02 * five, kappa=0 * five,
                    jump_lambda=0 * five, jump_mean=0 * five, jump_std=0.001 * five, dt=base.dt,
                    s0=base.s0, init_regime=2, base_volume=base.base_volume)
    scen = {"transform": jnp.zeros(1), "scale": jnp.ones(1), "trend": jnp.zeros(1)}
    env = EnvConfig(horizon=48, lambda_risk=0.0, lambda_dd=0.0)
    return A.Setup(sim, scen, env, CostConfig(cost_multiplier=0.0),
                   PPOConfig(epochs=4, minibatches=2), EltraConfig())


@pytest.mark.parametrize("arm", ["flat", "hrl2"])
def test_ppo_beats_random_policy(arm):
    s = easy_setup()
    spec = A.ARMS[arm]
    st = E.EltraState(E.init_params(jax.random.PRNGKey(0), s.eltra), jnp.zeros(50), jnp.ones(50),
                      jnp.zeros(2), jnp.ones(2), jnp.float32(1.0))
    norm = M.Normalizer(jnp.zeros(50), jnp.ones(50))
    n_envs, n_updates = 32, 40
    train = jax.jit(A.make_train(spec, s, n_envs, n_updates))
    params, logs = train(jax.random.PRNGKey(1), jax.random.PRNGKey(2), 3e-3, 0.0, st, norm)
    ids = jnp.zeros((64,), jnp.int32)
    key = jax.random.PRNGKey(123)
    ep = A.episodes_for(spec, s, key, ids, norm, st, 64)

    def ret(p, det):
        _, hi = jax.vmap(lambda e, k: A.rollout(p, e, k, spec, s, det))(
            ep, jax.random.split(jax.random.PRNGKey(7), 64))
        return float((hi.value[:, -1] / s.env.initial_capital - 1).mean())

    p0 = A.init_params(jax.random.fold_in(jax.random.PRNGKey(2), 0), spec, s)
    random_ret = ret(p0, False)
    trained_ret = ret(params, True)
    optimal = float(np.exp(0.001 * 48) - 1)  # always fully invested
    assert trained_ret > random_ret + 0.5 * (optimal - random_ret), (random_ret, trained_ret,
                                                                    optimal)
    curve = np.asarray(logs["episode_return"])
    assert curve[-5:].mean() > curve[:5].mean()
