"""Environment invariants: cash and position accounting, conservation of quantity of parent
orders, non-negative costs, long-only, no use of the latent regime or of the next bar."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from m1 import arms as A, baselines as BL, eltra as E, market as M
from m1.config import CostConfig, EltraConfig, EnvConfig, PPOConfig, scenario_arrays, v1_sim_params
from m1.execution import hour_step, init_port
from m1.nets import gaussian_logp, gru_hidden, gru_step

ENV = EnvConfig(horizon=48)
N = 8


@pytest.fixture(scope="module")
def setup():
    sim = v1_sim_params()
    scen = {k: jnp.asarray(v) for k, v in scenario_arrays(sim).items()}
    s = A.Setup(sim, scen, ENV, CostConfig(), PPOConfig(), EltraConfig())
    st = E.EltraState(E.init_params(jax.random.PRNGKey(0), s.eltra), jnp.zeros(50), jnp.ones(50),
                      jnp.zeros(2), jnp.ones(2), jnp.float32(1.0))
    norm = M.Normalizer(jnp.zeros(50), jnp.ones(50))
    return s, st, norm


def _episodes(s, st, norm, spec, seed=0):
    ids = jnp.arange(N) % 5
    return A.episodes_for(spec, s, jax.random.PRNGKey(seed), ids, norm, st, N)


def _rollout(s, spec, ep, seed=1, det=False):
    params = A.init_params(jax.random.PRNGKey(seed), spec, s)
    return jax.jit(jax.vmap(lambda e, k: A.rollout(params, e, k, spec, s, det)))(
        ep, jax.random.split(jax.random.PRNGKey(seed + 1), N))


def test_hour_step_accounting():
    """Accounting is in float32: on a 1e6 portfolio one rounding is ~0.06, so identities are
    checked to 2 currency units per step and 1e-5 of V0 (10 units) over the episode; costs of
    one bp of V0 are 100 units."""
    env = EnvConfig()
    cost = CostConfig()
    rng = np.random.default_rng(0)
    close = 50_000 * np.exp(np.cumsum(rng.normal(0, 0.005, 301)))
    step = jax.jit(lambda p, q, c, cn, v, s: hour_step(p, q, c, cn, v, s, cost, env))
    port = init_port(env)
    pnl_hold, costs = 0.0, 0.0
    for t in range(300):
        q = rng.normal(0, 4.0)  # units of a 50,000 asset: up to ~1/2 of the portfolio
        before = float(port.cash + port.units * close[t])
        port, info = step(port, jnp.float32(q), close[t], close[t + 1], 2e6, 0.003)
        c = float(info.spread_cost + info.impact_cost + info.fee)
        assert min(float(info.spread_cost), float(info.impact_cost), float(info.fee)) >= 0.0
        assert float(port.units) >= 0.0  # long-only
        after_at_ref = float(port.cash + port.units * close[t])
        assert abs(after_at_ref - (before - c)) < 2.0  # trading only costs the costs
        assert np.isclose(float(info.dq) * (float(info.p_exec) - close[t]),
                          float(info.spread_cost + info.impact_cost), rtol=1e-3, atol=1e-2)
        pnl_hold += float(port.units) * (close[t + 1] - close[t])
        costs += c
    # value change = holding P&L - costs (cash and position accounting)
    assert abs((float(port.value) - env.initial_capital) - (pnl_hold - costs)) < 1e-5 * 1e6
    assert costs > 0


@pytest.mark.parametrize("arm", ["hrl2", "hrl3"])
def test_parent_orders_complete_and_conserve_quantity(setup, arm):
    s, st, norm = setup
    spec = A.ARMS[arm]
    ep = _episodes(s, st, norm, spec)
    _, hi = _rollout(s, spec, ep)
    k = ENV.k_spa if arm == "hrl2" else ENV.k_taa
    units = np.asarray(hi.units, np.float64).reshape(N, -1, k)
    qt = np.asarray(hi.q_target, np.float64).reshape(N, -1, k)
    close_next = np.asarray(ep.close_next, np.float64).reshape(N, -1, k)
    value = np.asarray(hi.value, np.float64).reshape(N, -1, k)
    # at the end of every option the parent order is filled (forced at the deadline)
    gap = np.abs(units[..., -1] - qt[..., -1]) * close_next[..., -1] / value[..., -1]
    assert gap.max() <= ENV.done_tol * 1.01
    # child fills never overshoot: within an option units move monotonically toward the target
    start = np.concatenate([np.zeros((N, 1)), units[:, :-1, -1]], axis=1)
    path = np.concatenate([start[..., None], units], axis=-1)
    direction = np.sign(qt[..., :1] - start[..., None])
    assert (np.diff(path, axis=-1) * direction >= -1e-3).all()
    assert (units >= 0).all()


@pytest.mark.parametrize("arm", ["flat", "hrl2", "hrl3", "hrl2_no_eltra", "hrl2_no_skb"])
def test_costs_non_negative(setup, arm):
    s, st, norm = setup
    spec = A.ARMS[arm]
    _, hi = _rollout(s, spec, _episodes(s, st, norm, spec))
    for f in ("spread", "impact", "fee", "notional"):
        assert (np.asarray(getattr(hi, f)) >= 0).all(), f
    if arm == "flat":  # immediate fills: shortfall vs the decision price is exactly the costs
        assert (np.asarray(hi.is_cost) >= -1e-3).all()
    assert (np.asarray(hi.w_actual) <= ENV.max_leverage * 1.05).all()


@pytest.mark.parametrize("rule", BL.BASELINES)
def test_baselines_costs_and_long_only(setup, rule):
    s, _, norm = setup
    hi, _ = jax.jit(BL.make_eval(rule, s))(jax.random.PRNGKey(0), jnp.arange(N) % 5, norm,
                                           jax.random.PRNGKey(1))
    assert (np.asarray(hi.is_cost) >= -1e-3).all()
    assert (np.asarray(hi.units) >= 0).all()
    if rule == "cash":
        assert np.allclose(np.asarray(hi.value), ENV.initial_capital)


@pytest.mark.parametrize("arm", ["flat", "hrl2", "hrl3"])
def test_latent_regime_is_never_observed(setup, arm):
    s, st, norm = setup
    spec = A.ARMS[arm]
    ep = _episodes(s, st, norm, spec)
    ep2 = ep._replace(regime=(ep.regime + 1) % 5)
    a = _rollout(s, spec, ep, det=True)[1]
    b = _rollout(s, spec, ep2, det=True)[1]
    np.testing.assert_array_equal(np.asarray(a.value), np.asarray(b.value))


@pytest.mark.parametrize("arm", ["flat", "hrl2", "hrl3"])
def test_decisions_do_not_use_the_next_bar(setup, arm):
    """Perturbing close_{t+1} (used only to mark the portfolio after the decision at t) leaves
    every decision up to and including t unchanged."""
    s, st, norm = setup
    spec = A.ARMS[arm]
    ep = _episodes(s, st, norm, spec)
    t = 29
    ep2 = ep._replace(close_next=ep.close_next.at[:, t].multiply(1.2),
                      volume_next=ep.volume_next.at[:, t + 1:].multiply(3.0))
    a = _rollout(s, spec, ep, det=True)[1]
    b = _rollout(s, spec, ep2, det=True)[1]
    np.testing.assert_array_equal(np.asarray(a.w_target[:, : t + 1]),
                                  np.asarray(b.w_target[:, : t + 1]))
    np.testing.assert_array_equal(np.asarray(a.units[:, : t + 1]), np.asarray(b.units[:, : t + 1]))
    assert not np.array_equal(np.asarray(a.value[:, t]), np.asarray(b.value[:, t]))


@pytest.mark.parametrize("arm", ["hrl2", "hrl3", "hrl2_no_eltra", "hrl2_no_skb"])
def test_eoa_is_recurrent_and_resets_at_episode_start(setup, arm):
    """The EOA's hidden state is zero at the first hour of an episode and is then carried through
    all of its parent orders: what the rollout recorded equals a re-evaluation from a zero state
    over the whole episode (the one PPO uses), and an input changes the outputs of later hours."""
    s, st, norm = setup
    spec = A.ARMS[arm]
    params = A.init_params(jax.random.PRNGKey(1), spec, s)
    p = params["eoa"]
    tr = _rollout(s, spec, _episodes(s, st, norm, spec))[0]["eoa"]
    obs = tr.obs  # [N, H, o]

    mean, log_std, v = A.apply_seq(p, obs)
    np.testing.assert_allclose(np.asarray(v), np.asarray(tr.value), rtol=0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(gaussian_logp(mean, log_std, tr.act)),
                               np.asarray(tr.logp), rtol=0, atol=1e-4)

    # the first hour of an episode sees no past: it is one step from the zero state
    h0 = jnp.zeros((gru_hidden(p),))
    v0 = jax.vmap(lambda o: gru_step(p, h0, o)[3])(obs[:, 0])
    np.testing.assert_allclose(np.asarray(tr.value[:, 0]), np.asarray(v0), rtol=0, atol=1e-5)

    # changing the input of hour t changes later outputs, across parent orders, not earlier ones
    t = 5
    later = ENV.k_spa + 1  # the second day: another parent order
    v2 = A.apply_seq(p, obs.at[:, t].add(1.0))[2]
    np.testing.assert_array_equal(np.asarray(v2[:, :t]), np.asarray(v[:, :t]))
    assert (np.abs(np.asarray(v2[:, t + 1] - v[:, t + 1])) > 1e-6).all()
    assert (np.asarray(v2[:, later]) != np.asarray(v[:, later])).any()
