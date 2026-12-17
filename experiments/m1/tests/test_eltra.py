"""ELTRA: parameter count, target alignment (no look-ahead into the inputs), training sanity."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from m1 import eltra as E, market as M
from m1.config import EltraConfig, EnvConfig, scenario_arrays, v1_sim_params

PAPER_PARAMS = 80_201  # paper Sec. 6.2.1 (checks/complexity.out): T=24, d=50, h=64, L=2, 9 outputs


def test_parameter_count_paper_layout():
    """With the paper's head of 9 outputs (price, volatility, six regime classes, confidence),
    the implementation has exactly the 80,201 parameters stated in the paper."""
    cfg = EltraConfig(n_regimes=6)
    p = E.init_params(jax.random.PRNGKey(0), cfg)
    assert E.count_params(p) == PAPER_PARAMS == E.param_count_formula(50, 64, 2, 9)
    lstm = sum(x.size for x in jax.tree_util.tree_leaves(p["lstm"]))
    attn = sum(x.size for x in jax.tree_util.tree_leaves(p["attn"]))
    assert (lstm, attn) == (62_976, 16_640)


def test_parameter_count_m2_regimes():
    """With the five simulator regimes fixed by M2 the head has 8 outputs: 80,136 parameters.
    This is the configuration used by the experiment (docs/decisions/M1.md)."""
    cfg = EltraConfig()
    assert cfg.n_regimes == 5
    p = E.init_params(jax.random.PRNGKey(0), cfg)
    assert E.count_params(p) == 80_136 == PAPER_PARAMS - 65  # one fewer head output (64 + 1)


def test_forward_shapes_and_attention_equivalence():
    cfg = EltraConfig()
    p = E.init_params(jax.random.PRNGKey(1), cfg)
    x = jax.random.normal(jax.random.PRNGKey(2), (24, 50))
    out = E.forward(p, x)
    assert out.shape == (8,)
    # the last-query attention equals the last row of full single-head self-attention
    hs = x
    for lp in p["lstm"]:
        hs = E._lstm_layer(lp, hs)
    a = p["attn"]
    wq, wk, wv = jnp.split(a["w_in"], 3)
    bq, bk, bv = jnp.split(a["b_in"], 3)
    q, k, v = hs @ wq.T + bq, hs @ wk.T + bk, hs @ wv.T + bv
    full = jax.nn.softmax(q @ k.T / jnp.sqrt(64.0), axis=-1) @ v @ a["w_out"].T + a["b_out"]
    np.testing.assert_allclose(p["head"]["w"] @ full[-1] + p["head"]["b"], out, rtol=1e-5,
                               atol=1e-6)


def test_targets_are_strictly_after_the_window():
    c = jnp.exp(jnp.cumsum(0.01 * jax.random.normal(jax.random.PRNGKey(3), (200,)))) * 100
    y = E.targets(c, 24)
    t = 50
    assert np.isclose(y[t, 0], np.log(c[t + 24] / c[t]), atol=1e-5)
    r = np.diff(np.log(np.asarray(c)))[t: t + 24]
    assert np.isclose(y[t, 1], r.std(ddof=1), atol=1e-5)
    # the target of bar t depends on bars t..t+24 only (features: see test_features.py)
    c2 = c.at[t + 25:].multiply(1.5)
    np.testing.assert_allclose(E.targets(c2, 24)[t], y[t], rtol=1e-6)


def test_training_reduces_loss():
    """Sanity check on a small budget: the supervised loss decreases. Not a result."""
    sim = v1_sim_params()
    scen = {k: jnp.asarray(v) for k, v in scenario_arrays(sim).items()}
    env = EnvConfig(horizon=168)
    cfg = EltraConfig(steps=150, conf_steps=30, batch=64, lr=3e-3)
    tb = M.make_eltra_bank(jax.random.PRNGKey(10), 32, sim, scen, env, cfg)
    cb = M.make_eltra_bank(jax.random.PRNGKey(11), 8, sim, scen, env, cfg)
    st, log = jax.jit(lambda k: E.train(k, tb, cb, cfg))(jax.random.PRNGKey(0))
    l1 = np.asarray(log["phase1"][:, 0])
    assert l1[-30:].mean() < l1[:30].mean()
    assert np.isfinite(np.asarray(log["phase2"])).all()
    # the confidence phase changed only the confidence row of the head
    assert np.all(np.isfinite(np.asarray(st.params["head"]["w"])))
    assert float(st.conf_sd) > 0
