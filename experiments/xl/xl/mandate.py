"""The HRL search's mandate task: directive generator and reference portfolio (docs/hrl-search.md,
section 4.3). Fixed before any outcome; the known-answer test (`tests/test_confirm.py`) pins the
draws. The simulator's execution account, settlement, shortfall and controls are in `xl/mtask.py`,
the arms H and F in `xl/marms.py` (section 4.6); the replay's are not written yet.

A directive k of an episode (issued at hour 24 k, k = 0..6) draws, from `fold_in(key, k)` split
in three:
    s ~ Dirichlet(1) over the eligible assets (normalised Gamma(1) draws, ineligible = 0),
    L ~ Uniform[0.5, 1.0),
    D ~ Uniform{2, 6, 12, 24} hours.
Target weights w* = L s, in the environment's asset order (simulator: asset index; replay: slot
index, i.e. point-in-time rank - 1). The parent quantities are computed on a cost-free reference
portfolio, so they are the same for every arm and control (`parent_units`).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

DIRECTIVE_EVERY_H = 24
DIRECTIVES_PER_EPISODE = 7  # 168-hour episodes
DEADLINES_H = (2, 6, 12, 24)
L_RANGE = (0.5, 1.0)
DIRECTIVES_TAG = 0x4D414E44  # "MAND": folded into a simulator episode key
REAL_ROOT = 20261221  # real data: PRNGKey(REAL_ROOT) folded with the episode's start hour


def directive_key_sim(episode_key: jax.Array) -> jax.Array:
    return jax.random.fold_in(episode_key, DIRECTIVES_TAG)


def directive_key_real(start_hour: int) -> jax.Array:
    """`start_hour` is the replay's hour index (envs_real) of the episode's first decision."""
    return jax.random.fold_in(jax.random.PRNGKey(REAL_ROOT), int(start_hour))


def draw_directive(key: jax.Array, k: int, eligible: jax.Array):
    """(w_star [N], L, D_hours) of directive k. No eligible asset: w_star = 0."""
    k1, k2, k3 = jax.random.split(jax.random.fold_in(key, k), 3)
    elig = jnp.asarray(eligible, bool)
    g = jnp.where(elig, jax.random.gamma(k1, 1.0, elig.shape), 0.0)
    s = g / jnp.maximum(g.sum(), 1e-30)
    L = jax.random.uniform(k2, (), minval=L_RANGE[0], maxval=L_RANGE[1])
    D = jnp.asarray(DEADLINES_H)[jax.random.randint(k3, (), 0, len(DEADLINES_H))]
    return L * s, L, D


def parent_units(w_star, value_ref, price_arrival, units_ref):
    """Parent order (signed units) of a directive: the reference portfolio's move from its holdings
    to w* at the arrival mid. The reference portfolio is cost-free: it holds exactly the targets
    after every directive, and its value is marked at the mid, so the tape of parents does not
    depend on any arm's costs or timing."""
    return w_star * value_ref / price_arrival - units_ref


def reference_value(cash_ref, units_ref, price):
    return cash_ref + jnp.sum(units_ref * price)


__all__ = ["DIRECTIVE_EVERY_H", "DIRECTIVES_PER_EPISODE", "DEADLINES_H", "L_RANGE",
           "directive_key_sim", "directive_key_real", "draw_directive", "parent_units",
           "reference_value"]
