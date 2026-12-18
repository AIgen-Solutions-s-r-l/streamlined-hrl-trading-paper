"""Shared fixtures: small runs, untrained ELTRA states, market batches."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from m1 import eltra as E
from m1.market import Normalizer
from xl import campaign as C
from xl.backend import SimBackend
from xl.config import SCALES, eltra_cfg, run_cfg
from xl.market import Need, env_params, episode_keys, make_market


def eltra_ref(h=64, T=24, seed=0) -> C.EltraRef:
    ecfg = eltra_cfg(h, T)
    st = E.EltraState(E.init_params(jax.random.PRNGKey(seed), ecfg), jnp.zeros(50), jnp.ones(50),
                      jnp.zeros(2), jnp.ones(2), jnp.float32(1.0))
    return C.EltraRef(f"test_h{h}T{T}", st, ecfg)


NORM = Normalizer(jnp.zeros(50), jnp.ones(50))


def cell(preset="s", execution=False, **kw):
    rc = run_cfg(SCALES["smoke"], preset, execution, **kw)
    return rc, env_params(rc), SimBackend(rc)


def batch(rc, pe, need: Need, n=None, eref=None, seed=1, switches=None):
    n = n or rc.n_envs
    keys = episode_keys(jax.random.PRNGKey(seed), 0, n)
    sw = jnp.zeros((n, 4)) if switches is None else switches
    rc_b = dataclasses.replace(rc, n_envs=n)
    return jax.jit(make_market, static_argnames=("rc", "need", "ecfg"))(
        keys, sw, rc=rc_b, params=pe, need=need, eltra=eref.state if eref else None,
        ecfg=eref.ecfg if eref else None, norm=NORM)


def first(tree, i=0):
    return jax.tree_util.tree_map(lambda a: a[i], tree)
