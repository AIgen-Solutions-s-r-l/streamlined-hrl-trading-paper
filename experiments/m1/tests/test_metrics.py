"""CVaR (Rockafellar-Uryasev, loss convention, level 0.95; item C) and episode metrics."""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from m1 import execution as X
from m1.arms import HourInfo
from m1.metrics import cvar_ru, cvar_ru_minimize, episode_metrics


def test_appendix_a4_example():
    """Paper App. A.4 (checks/var_cvar_example.out): VaR_0.95 = CVaR_0.95 = 3.0%."""
    losses = np.array([0.1, 0.3, 0.2, 1.5, 0.4, 3.0, 0.6, 0.9, 0.7, 2.5])
    assert np.isclose(cvar_ru(losses, 0.95), 3.0)
    assert np.isclose(float(X.cvar_ru(jnp.asarray(losses, jnp.float32), 0.95)), 3.0, atol=1e-5)


def test_closed_form_equals_minimization_with_ties():
    rng = np.random.default_rng(0)
    for n in (7, 20, 168, 333):
        for _ in range(20):
            x = np.round(rng.standard_t(3, n), 1)  # rounding creates ties
            for beta in (0.9, 0.95, 0.975):
                ref = cvar_ru_minimize(x, beta)
                assert np.isclose(cvar_ru(x, beta), ref, atol=1e-9)
                assert np.isclose(float(X.cvar_ru(jnp.asarray(x, jnp.float32), beta)), ref,
                                  atol=1e-4)


def test_cvar_is_at_least_var_and_mean():
    x = np.random.default_rng(1).normal(size=500)
    var = np.sort(x)[int(np.ceil(0.95 * 500)) - 1]
    assert cvar_ru(x, 0.95) >= var >= x.mean()


def test_episode_metrics_drawdown_and_turnover():
    v0 = 100.0
    value = jnp.array([[110.0, 99.0, 121.0, 108.9]])
    z = jnp.zeros_like(value)
    hi = HourInfo(value, z, z, jnp.array([[50.0, 0.0, 0.0, 0.0]]), z, z, z, z, z, z, z, z, z, z, z)
    m = episode_metrics(hi, v0)
    assert np.isclose(m["net_return"][0], 0.089)
    assert np.isclose(m["max_drawdown"][0], 0.1)  # 110 -> 99 and 121 -> 108.9
    assert np.isclose(m["turnover"][0], 50.0 / np.mean([100, 110, 99, 121, 108.9]))
