"""Learning sanity check on an easy multi-asset market (M1's tests/test_learning.py, N assets).

Easy market: every regime has a strong drift (0.1 % per hour), annual volatility 2 %, no jumps,
no mean reversion, and no trading costs (no spread, no impact, no participation cap, no fees), so
holding the maximum gross exposure is optimal. The random policy is the untrained stochastic policy
(leverage L sigmoid(a_0): mean exposure 0.5). Both are evaluated on the same held-out episodes.
This checks that the multi-asset training loop learns; it is not a result about any method.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xl import arms as A
from xl.backend import SimBackend
from xl.config import SCALES, run_cfg
from xl.market import Need, env_params

from helpers import batch, eltra_ref

E64 = eltra_ref(64, 24)


def easy(execution=False):
    rc = run_cfg(SCALES["smoke"], "s", execution, n_envs=32)
    rc = dataclasses.replace(rc, m1env=dataclasses.replace(rc.m1env, lambda_risk=0.0, lambda_dd=0.0),
                             ppo=dataclasses.replace(rc.ppo, epochs=4, minibatches=2))
    pe = env_params(rc)
    f = jnp.float32
    pe = pe._replace(mu=jnp.full(5, 8.76, f), sigma=jnp.full(5, 0.02, f), kappa=jnp.zeros(5, f),
                     lam=jnp.zeros(5, f), half_spread=jnp.zeros_like(pe.half_spread),
                     spread_sd=f(0.0), eta=f(0.0), kappa_perm=jnp.zeros_like(pe.kappa_perm),
                     participation=f(1e9))
    return rc, pe, SimBackend(rc)


@pytest.mark.parametrize("arm", ["flat", "hrl2"])
def test_ppo_beats_random_policy_on_easy_market(arm):
    rc, pe, be = easy()
    spec = A.ARMS[arm]
    need = Need(skb=spec.uses_eltra, feats=spec.needs_feats)
    params, opt = jax.jit(A.make_init(spec, rc, be.n))(jax.random.PRNGKey(2), 3e-3)
    upd = jax.jit(A.make_update(spec, be, pe))
    curve = []
    for u in range(40):
        ep = batch(rc, pe, need, eref=E64 if spec.uses_eltra else None, seed=100 + u)
        params, opt, log = upd(params, opt, ep, jax.random.PRNGKey(2), u, 3e-3)
        curve.append(float(log["episode_return"]))
    test = batch(rc, pe, need, n=64, eref=E64 if spec.uses_eltra else None, seed=7)

    def ret(p, det):
        _, hi = jax.jit(jax.vmap(lambda e, k: A.rollout(p, e, k, spec, be, pe, det)))(
            test, jax.random.split(jax.random.PRNGKey(7), 64))
        return float((hi.value[:, -1] / pe.v0 - 1).mean())

    p0, _ = jax.jit(A.make_init(spec, rc, be.n))(jax.random.PRNGKey(2), 3e-3)
    random_ret, trained_ret = ret(p0, False), ret(params, True)
    optimal = float(np.exp(0.001 * rc.horizon) - 1)
    assert trained_ret > random_ret + 0.5 * (optimal - random_ret), (random_ret, trained_ret, optimal)
    assert np.mean(curve[-5:]) > np.mean(curve[:5])
