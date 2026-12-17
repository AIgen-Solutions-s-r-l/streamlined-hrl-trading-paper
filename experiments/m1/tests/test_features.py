"""Causality: features, rule inputs and ELTRA outputs at bar t do not depend on bars after t."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from m1 import eltra as E, market as M
from m1.config import EltraConfig, v1_sim_params
from m1.features import N_FEATURES, compute_features, realized_vol
from m1.simulator import simulate_path


def _path(n=400, seed=0):
    return simulate_path(jax.random.PRNGKey(seed), v1_sim_params(), n)


def test_feature_count():
    p = _path()
    f = compute_features(p.close, p.high, p.low, p.volume)
    assert f.shape == (400, N_FEATURES) == (400, 50)
    assert bool(jnp.isfinite(f).all())


def test_truncation_invariance():
    p = _path()
    full = compute_features(p.close, p.high, p.low, p.volume)
    full_rv = realized_vol(p.close)
    full_rules = M._rule_inputs(p.close)
    for m in (60, 151, 399):
        cut = compute_features(p.close[:m], p.high[:m], p.low[:m], p.volume[:m])
        np.testing.assert_allclose(cut, full[:m], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(realized_vol(p.close[:m]), full_rv[:m], rtol=1e-5, atol=1e-7)
        # XLA may order float32 reductions differently for different array lengths (z-score
        # differences ~3e-5); exact independence from the future is tested below
        np.testing.assert_allclose(M._rule_inputs(p.close[:m]), full_rules[:m], rtol=1e-5,
                                   atol=1e-4)


def test_future_perturbation_does_not_change_the_past():
    p = _path()
    t = 200
    bump = jnp.where(jnp.arange(400) > t, 1.3, 1.0)
    full = compute_features(p.close, p.high, p.low, p.volume)
    pert = compute_features(p.close * bump, p.high * bump, p.low * bump, p.volume * bump)
    np.testing.assert_array_equal(np.asarray(full[: t + 1]), np.asarray(pert[: t + 1]))
    assert not np.allclose(np.asarray(full[t + 1:]), np.asarray(pert[t + 1:]))
    r0, r1 = M._rule_inputs(p.close), M._rule_inputs(p.close * bump)
    np.testing.assert_array_equal(np.asarray(r0[: t + 1]), np.asarray(r1[: t + 1]))


def test_eltra_outputs_are_causal():
    cfg = EltraConfig()
    st = E.EltraState(E.init_params(jax.random.PRNGKey(0), cfg), jnp.zeros(50), jnp.ones(50),
                      jnp.zeros(2), jnp.ones(2), jnp.float32(1.0))
    p = _path()
    f = compute_features(p.close, p.high, p.low, p.volume)[None]
    t = jnp.arange(100, 300)
    out = M.eltra_outputs(st, f, t, cfg, 64)
    g = f.at[:, 201:].multiply(-3.0)
    out2 = M.eltra_outputs(st, g, t, cfg, 64)
    np.testing.assert_array_equal(np.asarray(out[:, :101]), np.asarray(out2[:, :101]))
    assert not np.allclose(np.asarray(out[:, 101:]), np.asarray(out2[:, 101:]))
    # chunk size does not change the result
    np.testing.assert_allclose(out, M.eltra_outputs(st, f, t, cfg, 7), rtol=1e-6, atol=1e-6)
