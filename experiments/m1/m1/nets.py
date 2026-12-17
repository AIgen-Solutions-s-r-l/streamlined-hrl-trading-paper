"""Actor-critic networks in plain JAX: MLP (feed-forward) and GRU (recurrent).

Policies are diagonal Gaussians over unbounded actions with a state-independent log-std; the
environment maps actions to their domain with a sigmoid (squashing is part of the environment,
so log-probabilities are those of the unbounded sample).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

LOG_2PI = jnp.log(2.0 * jnp.pi)


def _dense(key, din, dout, scale):
    w = jax.nn.initializers.orthogonal(scale)(key, (din, dout), jnp.float32)
    return dict(w=w, b=jnp.zeros((dout,), jnp.float32))


def _apply(d, x):
    return x @ d["w"] + d["b"]


def mlp_init(key, obs_dim: int, act_dim: int, hidden: int) -> dict:
    k = jax.random.split(key, 6)
    s = jnp.sqrt(2.0)
    return dict(
        a1=_dense(k[0], obs_dim, hidden, s), a2=_dense(k[1], hidden, hidden, s),
        a3=_dense(k[2], hidden, act_dim, 0.01),
        c1=_dense(k[3], obs_dim, hidden, s), c2=_dense(k[4], hidden, hidden, s),
        c3=_dense(k[5], hidden, 1, 1.0),
        log_std=jnp.zeros((act_dim,), jnp.float32),
    )


def mlp_apply(p: dict, obs: jax.Array):
    a = jnp.tanh(_apply(p["a1"], obs))
    a = jnp.tanh(_apply(p["a2"], a))
    mean = _apply(p["a3"], a)
    c = jnp.tanh(_apply(p["c1"], obs))
    c = jnp.tanh(_apply(p["c2"], c))
    v = _apply(p["c3"], c)[..., 0]
    return mean, p["log_std"], v


def gru_init(key, obs_dim: int, act_dim: int, hidden: int) -> dict:
    k = jax.random.split(key, 6)
    s = jnp.sqrt(2.0)
    return dict(
        emb=_dense(k[0], obs_dim, hidden, s),
        gx=_dense(k[1], hidden, 3 * hidden, 1.0),
        gh=_dense(k[2], hidden, 3 * hidden, 1.0),
        a=_dense(k[3], hidden, act_dim, 0.01),
        c1=_dense(k[4], hidden, hidden, s),
        c2=_dense(k[5], hidden, 1, 1.0),
        log_std=jnp.zeros((act_dim,), jnp.float32),
    )


def gru_step(p: dict, h: jax.Array, obs: jax.Array):
    x = jnp.tanh(_apply(p["emb"], obs))
    gx = _apply(p["gx"], x)
    gh = _apply(p["gh"], h)
    xr, xz, xn = jnp.split(gx, 3, axis=-1)
    hr, hz, hn = jnp.split(gh, 3, axis=-1)
    r = jax.nn.sigmoid(xr + hr)
    z = jax.nn.sigmoid(xz + hz)
    n = jnp.tanh(xn + r * hn)
    h = (1.0 - z) * n + z * h
    mean = _apply(p["a"], h)
    v = _apply(p["c2"], jnp.tanh(_apply(p["c1"], h)))[..., 0]
    return h, mean, p["log_std"], v


def gru_hidden(p: dict) -> int:
    return p["gh"]["w"].shape[0]


def gaussian_logp(mean, log_std, a):
    return (-0.5 * ((a - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * LOG_2PI).sum(-1)


def gaussian_entropy(log_std):
    return (log_std + 0.5 * (1.0 + LOG_2PI)).sum(-1)


def sample_action(key, mean, log_std, deterministic: bool):
    if deterministic:
        return mean
    return mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)


def count(params) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))
