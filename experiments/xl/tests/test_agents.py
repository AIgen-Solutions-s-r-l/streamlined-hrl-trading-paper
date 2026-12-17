"""Multi-asset agents: shapes, feasible allocations, conservation of parent orders, no look-ahead
from the five-minute bars into hourly decisions, shared per-asset weights."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from m1.nets import gru_init, gru_step
from xl import arms as A
from xl.backend import SimBackend
from xl.campaign import need_of

from helpers import NORM, batch, cell, eltra_ref, first

E64 = eltra_ref(64, 24)


def _ep(rc, pe, spec, n=None, seed=1):
    return batch(rc, pe, need_of(spec), n=n, eref=E64 if spec.uses_eltra else None, seed=seed)


def _params(spec, rc, n, key=2, log_std=0.0):
    p = A.init_params(jax.random.PRNGKey(key), spec, rc, n)
    return {k: dict(v, log_std=v["log_std"] + log_std) for k, v in p.items()}


@pytest.mark.parametrize("execution", [False, True])
@pytest.mark.parametrize("arm", ["hrl2", "hrl3", "flat", "hrl2_no_skb"])
def test_shapes(arm, execution):
    rc, pe, be = cell("s", execution)
    spec = A.ARMS[arm]
    ep = _ep(rc, pe, spec, n=2)
    p = _params(spec, rc, be.n)
    tr, hi = jax.jit(jax.vmap(lambda e, k: A.rollout(p, e, k, spec, be, pe)))(
        ep, jax.random.split(jax.random.PRNGKey(0), 2))
    H, L, n = rc.horizon, rc.n_sub, be.n
    assert hi.value.shape == (2, H) and hi.w_actual.shape == (2, H, n)
    dims, acts = A.obs_dims(spec, n, execution), A.act_dims(spec, n, execution)
    if spec.levels == 1:
        T = H * L
        assert tr["flat"].act.shape == (2, T, n + 1)
        if execution:
            assert tr["flat"].obs.step.shape == (2, T, dims["flat"][0])
            assert tr["flat"].obs.hourly.shape == (2, H, dims["flat"][1])
        else:
            assert tr["flat"].obs.shape == (2, T, dims["flat"])
        return
    assert tr["spa"].obs.shape == (2, H // 24, dims["spa"]) and tr["spa"].act.shape[-1] == n + 2
    K = rc.eoa_assets or n
    assert tr["eoa"].obs.shape == (2, K, H * L, dims["eoa"])
    assert tr["eoa"].act.shape == (2, K, H * L, acts["eoa"])
    if spec.levels == 3:
        assert tr["taa"].obs.shape == (2, H // 4, dims["taa"]) and tr["taa"].act.shape[-1] == n + 1


def test_simplex_weights_feasible():
    k = jax.random.split(jax.random.PRNGKey(0), 3)
    for _ in range(3):
        a = 3 * jax.random.normal(k[0], (200, 21))
        elig = (jax.random.uniform(k[1], (200, 20)) > 0.3).astype(jnp.float32)
        w = jax.vmap(lambda ai, el: A.simplex_weights(ai[0], ai[1:], el, 1.0))(a, elig)
        w = np.asarray(w)
        assert (w >= 0).all() and (w.sum(-1) <= 1 + 1e-6).all()
        assert (w[np.asarray(elig) == 0] == 0).all()
        k = jax.random.split(k[2], 3)


@pytest.mark.parametrize("execution", [False, True])
@pytest.mark.parametrize("arm", ["hrl2", "hrl3", "flat"])
def test_allocations_feasible_in_rollouts(arm, execution):
    """Long-only with signed cash and the gross cap (item C): targets w >= 0 and sum w <= L_max;
    positions never negative; trades never raise gross exposure above the cap. Exploration noise
    is widened so that extreme allocations occur."""
    rc, pe, be = cell("m", execution)
    spec = A.ARMS[arm]
    ep = _ep(rc, pe, spec, n=2)
    p = _params(spec, rc, be.n, log_std=1.0)
    _, hi = jax.jit(jax.vmap(lambda e, k: A.rollout(p, e, k, spec, be, pe)))(
        ep, jax.random.split(jax.random.PRNGKey(5), 2))
    wt, units = np.asarray(hi.w_target), np.asarray(hi.units)
    assert (wt >= 0).all() and (wt.sum(-1) <= 1 + 1e-5).all()
    assert (units >= -1e-6 * np.abs(units).max()).all()
    assert (np.asarray(hi.gross) <= 1 + 1e-4).all()
    assert np.isfinite(np.asarray(hi.value)).all()


@pytest.mark.parametrize("execution", [False, True])
def test_backend_hour_conserves_parent_orders(execution):
    """Positions change only by fills; the hour's fills never exceed the parent order and never
    reverse its sign, whatever the executor does."""
    rc, pe, be = cell("m", execution)
    ep = first(batch(rc, pe, need_of(A.ARMS["flat"]), n=2))
    bs = be.start(ep, pe)
    keys = be.hour_keys(ep)
    rng = np.random.default_rng(0)

    def ex(so, j, c):
        k1, k2, c = jax.random.split(c, 3)
        return jax.random.uniform(k1, so.rem.shape), jax.random.uniform(k2, so.rem.shape), None, c, None

    hour = jax.jit(lambda s, tu, k, c: be.hour(s, tu, k, pe, ex if execution else None, c)[:2])
    for k in range(12):
        pos0 = np.asarray(be.pos(bs), np.float64)
        px, _, v = be.marks(bs, pe)
        w = rng.dirichlet(np.ones(be.n)) * rng.uniform(0, 1)
        tgt = jnp.asarray(w, jnp.float32) * v / px
        parent = np.asarray(tgt, np.float64) - pos0
        bs, out = hour(bs, tgt, keys[rc.warmup + k], jax.random.PRNGKey(k))
        fills = np.asarray(out.fill, np.float64).sum(0)
        pos1 = np.asarray(be.pos(bs), np.float64)
        np.testing.assert_allclose(pos1 - pos0, fills, atol=1e-4 * np.abs(pos0).max() + 1e-3)
        assert (np.abs(fills) <= np.abs(parent) * (1 + 1e-5) + 1e-3).all()
        assert (fills * parent >= -1e-6).all()


def _deadline_gaps(participation: float):
    """Remaining notional / value of every live directive at the end of each day (all deadlines
    fall inside the day), from the recorded prices (independent of the agent's weights)."""
    rc, pe, be = cell("s", False)
    # the env's gross cap above the agents' L_max = 1, so it never binds
    pe = pe._replace(participation=jnp.float32(participation), max_gross=jnp.float32(2.0))
    spec = A.ARMS["hrl2"]
    ep = _ep(rc, pe, spec, n=2)
    p = _params(spec, rc, be.n, log_std=0.5)
    _, hi = jax.jit(jax.vmap(lambda e, k: A.rollout(p, e, k, spec, be, pe)))(
        ep, jax.random.split(jax.random.PRNGKey(1), 2))
    q, u, wt = np.asarray(hi.q_target), np.asarray(hi.units), np.asarray(hi.w_target)
    px, v = np.asarray(hi.px), np.asarray(hi.value)
    end = np.arange(23, rc.horizon, 24)
    live = wt[:, end] > 10 * rc.m1env.done_tol
    gap = np.abs(q[:, end] - u[:, end]) * px[:, end] / v[:, end, None]
    return gap[live], rc.m1env.done_tol


def test_directive_completes_at_the_deadline_without_caps():
    """M1's EOA invariant: with the remainder forced at the deadline and no participation cap, a
    parent order is complete by its deadline (M1's criterion: |q - units| P / V < done_tol)."""
    gap, tol = _deadline_gaps(1e9)
    assert gap.size and (gap < 2 * tol).all(), gap.max()
    # mutation control: with no liquidity nothing fills, and the check must fail
    gap0, _ = _deadline_gaps(0.0)
    assert (gap0 > 10 * tol).any()


def test_partial_rebalance_never_reverses_a_parent():
    """Review finding (2026-12-17): with a sell leg still pending and buys executed faster, the
    hour's target can exceed the gross cap; a proportional projection of the whole target then
    turned buys into sales. The backend scales only exposure-increasing legs."""
    for execution in (False, True):
        rc, pe, be = cell("s", execution)
        pe = pe._replace(participation=jnp.float32(1e9))
        ep = first(batch(rc, pe, need_of(A.ARMS["flat"]), n=2))
        bs = be.start(ep, pe)
        keys = be.hour_keys(ep)
        exe = (lambda so, j, c: (jnp.ones_like(so.rem), jnp.zeros_like(so.rem), None, c, None)) \
            if execution else None
        hour = jax.jit(lambda s, tu, k: be.hour(s, tu, k, pe, exe, None)[:2])
        px, _, v = be.marks(bs, pe)
        bs, _ = hour(bs, jnp.array([0.60, 0.0, 0.38, 0.0]) * v / px, keys[rc.warmup])
        pos0 = np.asarray(be.pos(bs), np.float64)
        px, _, v = be.marks(bs, pe)
        # intermediate target: +0.5 % in asset 0, +32 % in asset 1, -3.7 % in asset 2 (sum > 1)
        w1 = np.asarray(pos0 * np.asarray(px) / float(v)) + np.array([0.005, 0.324, -0.037, 0.0])
        tgt = jnp.asarray(w1, jnp.float32) * v / px
        bs, out = hour(bs, tgt, keys[rc.warmup + 1])
        fills = np.asarray(out.fill, np.float64)
        parent = np.asarray(tgt, np.float64) - pos0
        assert (fills * parent[None] >= -1e-9).all(), (fills.sum(0), parent)
        assert fills.sum(0)[2] <= 0 and fills.sum(0)[0] >= 0 and fills.sum(0)[1] > 0
        assert np.abs(fills.sum(0)[2] - parent[2]) < 1e-3 * abs(parent[2])  # the sale is kept
        g = float((np.asarray(be.pos(bs)) * np.asarray(be.marks(bs, pe)[0])).sum() / be.marks(bs, pe)[2])
        assert g <= 1.0 + 1e-3


def test_feasible_target_properties():
    from xl.backend import feasible_target  # noqa: PLC0415
    k = jax.random.split(jax.random.PRNGKey(0), 2)
    pos = jax.random.uniform(k[0], (500, 6)) * 0.3
    tgt = jax.random.uniform(k[1], (500, 6)) * 0.4
    out = jax.vmap(lambda p_, t_: feasible_target(p_, t_, jnp.ones(6), 1.0, 1.0))(pos, tgt)
    out, pos, tgt = map(np.asarray, (out, pos, tgt))
    assert (out >= 0).all()
    gross = out.sum(-1)
    assert (gross <= np.maximum(1.0, np.minimum(tgt, pos).sum(-1)) + 1e-5).all()
    assert ((out - pos) * (tgt - pos) >= -1e-7).all()  # never reverses a leg
    sells = tgt < pos
    np.testing.assert_allclose(out[sells], tgt[sells], rtol=1e-6)  # sales untouched


def _slot_ep(rc, pe, spec, change_step: int):
    """Episodes whose slot 0 holds another asset from `change_step` on (the replay's monthly
    re-ranking; in the simulator the asset itself does not change)."""
    ep = _ep(rc, pe, spec, n=2)
    slot = np.asarray(ep.slot).copy()
    slot[:, change_step:, 0] = 99
    return ep._replace(slot=jnp.asarray(slot))


def test_slot_change_cancels_only_directives_issued_before_it():
    """Review finding: a directive issued at the hour of a slot change was cancelled too."""
    rc, pe, be = cell("s", False)
    spec = A.ARMS["hrl2"]
    p = _params(spec, rc, be.n)
    p = {k: dict(v, log_std=v["log_std"] + 1.0) for k, v in p.items()}  # targets move every day
    for change in (24, 12):
        ep = _slot_ep(rc, pe, spec, change)
        tr, hi = jax.jit(jax.vmap(lambda e, k: A.rollout(p, e, k, spec, be, pe)))(
            ep, jax.random.split(jax.random.PRNGKey(0), 2))
        vm = np.asarray(tr["eoa"].vmask)[:, 0]  # [E, H] slot 0 (all assets kept at preset s)
        if change == 24:  # day 2's directive is issued after the change: it works the new asset
            assert vm[:, 24].all()
        else:  # day 1's directive is cancelled from the change on, until day 2
            assert not vm[:, 12:24].any() and vm[:, 24].all()


def test_five_minute_completion_is_decided_inside_the_hour():
    """Review finding: completion was decided with hour-end marks while the executor kept trading.
    With no cap and the EOA sending everything at once, the parent completes in slice 0: the
    remaining slices of the hour are masked, carry no reward and trade nothing."""
    rc, pe, be = cell("s", True)
    pe = pe._replace(participation=jnp.float32(1e9))
    spec = A.ARMS["hrl2"]
    p = _params(spec, rc, be.n)
    p["eoa"]["a"]["b"] = jnp.array([12.0, -12.0])  # market share ~1, passive ~0
    ep = _ep(rc, pe, spec, n=2)
    tr, hi = jax.jit(jax.vmap(lambda e, k: A.rollout(p, e, k, spec, be, pe, True)))(
        ep, jax.random.split(jax.random.PRNGKey(0), 2))
    vm = np.asarray(tr["eoa"].vmask).reshape(2, be.n, rc.horizon, 12)
    dn = np.asarray(tr["eoa"].done).reshape(2, be.n, rc.horizon, 12)
    rw = np.asarray(tr["eoa"].reward).reshape(2, be.n, rc.horizon, 12)
    first_hour = vm[:, :, 0, 0] > 0
    assert first_hour.any()
    assert (dn[:, :, 0, 0][first_hour] == 1).all()
    assert (vm[:, :, 0, 1:][first_hour] == 0).all() and (rw[:, :, 0, 1:][first_hour] == 0).all()
    # nothing traded after completion: units after hour 0 = the directive's target
    q, u = np.asarray(hi.q_target)[:, 0], np.asarray(hi.units)[:, 0]
    np.testing.assert_allclose(u[first_hour], q[first_hour], rtol=1e-3)


@pytest.mark.parametrize("arm,execution", [("hrl2", False), ("flat", False), ("hrl3", True)])
def test_ruin_is_absorbing(arm, execution):
    """Review finding: after ruin the agents kept trading and learning. From the ruin hour on, no
    new orders are sent and no PPO sample is used."""
    rc, pe, be = cell("s", execution)
    pe = pe._replace(ruin_frac=jnp.float32(2.0))  # value < 2 v0: ruined in the first hour
    spec = A.ARMS[arm]
    ep = _ep(rc, pe, spec, n=2)
    p = _params(spec, rc, be.n, log_std=0.5)
    tr, hi = jax.jit(jax.vmap(lambda e, k: A.rollout(p, e, k, spec, be, pe)))(
        ep, jax.random.split(jax.random.PRNGKey(0), 2))
    assert np.asarray(hi.ruined).all()
    u = np.asarray(hi.units)
    # no orders after ruin; positions move only by the float32 round trip of the weight interface
    np.testing.assert_allclose(u[:, 1:], np.broadcast_to(u[:, :1], u[:, 1:].shape), rtol=1e-5, atol=1e-6)
    for lv, t in tr.items():
        pm = np.asarray(t.pmask)
        if lv == "eoa":
            assert pm[..., 1 * rc.n_sub:].sum() == 0
        else:
            assert pm[:, 1:].sum() == 0
            assert np.asarray(t.done)[:, 0].all()


@pytest.mark.parametrize("arm,execution,k_star", [("hrl2", True, 24), ("hrl3", True, 4),
                                                   ("hrl3", True, 24), ("hrl2", False, 24)])
def test_no_lookahead_from_five_minute_bars_into_hourly_decisions(arm, execution, k_star):
    """Replacing everything from step k* on, both the environment's random keys of those hours
    (their five-minute bars, fills and prices) and the precomputed market arrays (features, ELTRA
    outputs, closes), leaves every SPA/TAA decision at steps <= k*, every EOA action before step
    k* and the EOA's first slice of hour k* unchanged."""
    rc, pe, be = cell("s", execution)
    spec = A.ARMS[arm]
    ep = first(_ep(rc, pe, spec, n=2))

    class Shifted(SimBackend):
        def hour_keys(self, e):
            k = super().hour_keys(e)
            idx = jnp.arange(k.shape[0])[:, None]
            alt = jax.vmap(lambda kk: jax.random.fold_in(kk, 999))(k)
            return jnp.where(idx >= rc.warmup + k_star, alt, k)

    def garble(a):
        if a.ndim == 0 or a.shape[0] != rc.horizon or not jnp.issubdtype(a.dtype, jnp.floating):
            return a
        z = 1.0 + 0.5 * jax.random.uniform(jax.random.PRNGKey(5), a.shape)
        return jnp.where((jnp.arange(rc.horizon) > k_star).reshape((-1,) + (1,) * (a.ndim - 1)), a * z, a)

    ep2 = ep._replace(**{f: garble(getattr(ep, f)) for f in ("close", "volume", "sigma", "ret", "skb",
                                                            "feats", "filt")})
    be2 = Shifted(rc)
    p = _params(spec, rc, be.n, log_std=0.3)
    run = lambda b, e: jax.jit(lambda e: A.rollout(p, e, jax.random.PRNGKey(3), spec, b, pe))(e)  # noqa: E731
    (t1, h1), (t2, h2) = run(be, ep), run(be2, ep2)
    assert not np.allclose(np.asarray(h1.value[k_star:]), np.asarray(h2.value[k_star:]))
    d_spa = k_star // 24 + 1
    np.testing.assert_array_equal(np.asarray(t1["spa"].act[:d_spa]), np.asarray(t2["spa"].act[:d_spa]))
    np.testing.assert_array_equal(np.asarray(t1["spa"].obs[:d_spa]), np.asarray(t2["spa"].obs[:d_spa]))
    if "taa" in t1:
        d = k_star // 4 + 1
        np.testing.assert_array_equal(np.asarray(t1["taa"].act[:d]), np.asarray(t2["taa"].act[:d]))
    T = k_star * rc.n_sub + 1  # through the first slice of hour k*
    np.testing.assert_array_equal(np.asarray(t1["eoa"].act[:, :T]), np.asarray(t2["eoa"].act[:, :T]))
    np.testing.assert_array_equal(np.asarray(h1.value[:k_star]), np.asarray(h2.value[:k_star]))


def test_eoa_shares_weights_across_assets():
    """The EOA is one policy applied per asset: permuting the assets' observations permutes the
    actions and values."""
    rc, pe, be = cell("m", True)
    p = _params(A.ARMS["hrl2"], rc, be.n)["eoa"]
    obs = jax.random.normal(jax.random.PRNGKey(0), (be.n, A.obs_dims(A.ARMS["hrl2"], be.n, True)["eoa"]))
    h = jax.random.normal(jax.random.PRNGKey(3), (be.n, rc.hidden))
    perm = jax.random.permutation(jax.random.PRNGKey(1), be.n)
    a1, lp1, v1, h1 = A._eoa_policy(p, h, obs, jax.random.PRNGKey(2), True)
    a2, lp2, v2, h2 = A._eoa_policy(p, h[perm], obs[perm], jax.random.PRNGKey(2), True)
    for x, y in ((a1, a2), (v1, v2), (h1, h2)):
        np.testing.assert_allclose(np.asarray(x[perm]), np.asarray(y), rtol=1e-5, atol=1e-6)


def test_gru_step_pre_is_m1_gru_step():
    p = gru_init(jax.random.PRNGKey(0), 30, 5, 16)
    h = jax.random.normal(jax.random.PRNGKey(1), (16,))
    o = jax.random.normal(jax.random.PRNGKey(2), (30,))
    ref = gru_step(p, h, o)
    got = A.gru_step_pre(p, h, o @ p["emb"]["w"] + p["emb"]["b"])
    for a, b in zip(ref, got):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("execution", [False, True])
def test_recurrent_eoa_ppo_reevaluation_matches_rollout(execution):
    """The EOA's per-asset hidden state runs through the whole episode in the rollout; M1's
    recurrent PPO re-evaluates each (environment, asset) sequence from a zero state and must
    reproduce the rollout's values and log-probabilities."""
    rc, pe, be = cell("s", execution)
    spec = A.ARMS["hrl2"]
    ep = _ep(rc, pe, spec, n=2)
    p = _params(spec, rc, be.n)
    tr, _ = jax.jit(jax.vmap(lambda e, k: A.rollout(p, e, k, spec, be, pe)))(
        ep, jax.random.split(jax.random.PRNGKey(0), 2))
    t = A._flatten_eoa(tr["eoa"])
    mean, log_std, v = jax.jit(A._apply_seq("eoa", rc))(p["eoa"], t.obs)
    from m1.nets import gaussian_logp  # noqa: PLC0415
    np.testing.assert_allclose(np.asarray(v), np.asarray(t.value), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(gaussian_logp(mean, log_std, t.act)), np.asarray(t.logp),
                               rtol=1e-4, atol=1e-3)


def test_flat_five_minute_ppo_reevaluation_matches_rollout():
    """The PPO update re-evaluates the flat agent's 5-minute sequence from the split observation
    (per-slice part + hourly part): it reproduces the rollout's values and log-probabilities."""
    rc, pe, be = cell("s", True)
    spec = A.ARMS["flat"]
    ep = _ep(rc, pe, spec, n=2)
    p = _params(spec, rc, be.n)
    tr, _ = jax.jit(jax.vmap(lambda e, k: A.rollout(p, e, k, spec, be, pe)))(
        ep, jax.random.split(jax.random.PRNGKey(0), 2))
    tr = tr["flat"]
    mean, log_std, v = jax.jit(A._apply_seq("flat", rc))(p["flat"], tr.obs)
    from m1.nets import gaussian_logp  # noqa: PLC0415
    np.testing.assert_allclose(np.asarray(v), np.asarray(tr.value), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(gaussian_logp(mean, log_std, tr.act)), np.asarray(tr.logp),
                               rtol=1e-4, atol=1e-3)


def test_eoa_subset_for_ppo():
    rc, pe, be = cell("m", True)
    rc2 = dataclasses.replace(rc, eoa_assets=3)
    be2 = SimBackend(rc2)
    spec = A.ARMS["hrl2"]
    ep = _ep(rc2, pe, spec, n=2)
    p = _params(spec, rc2, be2.n)
    tr, hi = jax.jit(jax.vmap(lambda e, k: A.rollout(p, e, k, spec, be2, pe)))(
        ep, jax.random.split(jax.random.PRNGKey(0), 2))
    assert tr["eoa"].obs.shape[1] == 3
    # every asset still trades
    assert (np.abs(np.asarray(hi.units[:, -1])) > 0).sum() > 6


def test_capacity_control_matches_hrl3_parameters():
    rc, _, be = cell("l", True)
    n3 = A.n_params(A.init_params(jax.random.PRNGKey(0), A.ARMS["hrl3"], rc, be.n))
    h = A.matched_hidden(rc, be.n)
    n2 = A.n_params(A.init_params(jax.random.PRNGKey(0), A.ARMS["hrl2_cap"], rc, be.n, h))
    assert abs(n2 - n3) / n3 < 0.02 and h > rc.hidden


def test_training_step_runs_and_changes_parameters():
    rc, pe, be = cell("s", False)
    spec = A.ARMS["hrl2"]
    ep = _ep(rc, pe, spec)
    params, opt = jax.jit(A.make_init(spec, rc, be.n))(jax.random.PRNGKey(1), 3e-4)
    p2, _, log = jax.jit(A.make_update(spec, be, pe))(params, opt, ep, jax.random.PRNGKey(1), 0, 3e-4)
    assert np.isfinite(float(log["episode_return"]))
    for lv in params:
        diff = jax.tree_util.tree_map(lambda a, b: float(jnp.abs(a - b).max()), params[lv], p2[lv])
        assert max(jax.tree_util.tree_leaves(diff)) > 0
    _ = NORM


def test_eoa_state_follows_the_asset_not_the_slot():
    """Review finding (cycle 2): the recurrent EOA's state followed rank slots. It is keyed by
    asset identity: a swap moves the states with the assets, an entering asset starts at zero,
    an empty slot reads and writes only the dummy row."""
    n_ids = 6
    tab = jnp.arange((n_ids + 1) * 2, dtype=jnp.float32).reshape(n_ids + 1, 2) + 1.0
    prev = jnp.array([0, 1, 2])
    h, idx = A.gather_state(tab, jnp.array([1, 0, 2]), prev, n_ids)  # rank swap of assets 0, 1
    np.testing.assert_array_equal(np.asarray(h), np.asarray(tab[jnp.array([1, 0, 2])]))
    h, idx = A.gather_state(tab, jnp.array([5, 1, -1]), prev, n_ids)  # 5 enters, slot 2 empty
    np.testing.assert_array_equal(np.asarray(h[0]), 0.0)
    np.testing.assert_array_equal(np.asarray(h[1]), np.asarray(tab[1]))
    np.testing.assert_array_equal(np.asarray(h[2]), 0.0)
    assert idx.tolist() == [5, 1, n_ids]


def test_unexecutable_parent_gives_no_policy_sample():
    """Review finding (cycle 2): a pending buy that item C cannot execute (no cash left) still
    produced policy samples and speed penalties. It stays in the directive but is masked."""
    rc, pe, be = cell("s", True)
    pe = pe._replace(participation=jnp.float32(1e9))
    spec = A.ARMS["hrl2"]
    ep1 = first(_ep(rc, pe, spec, n=2))
    bs = be.start(ep1, pe)
    keys = be.hour_keys(ep1)
    exe = lambda so, j, c: (jnp.ones_like(so.rem), jnp.zeros_like(so.rem), None, c, None)  # noqa: E731
    px, _, v = be.marks(bs, pe)
    bs, _, _, _ = be.hour(bs, jnp.full(be.n, 0.25) * v / px, keys[rc.warmup], pe, exe, None)  # fully invested
    pos, px, mid, v, _, _ = A._state_view(be, bs, pe)
    q = pos.at[0].multiply(1.5)  # buy more of asset 0, sell nothing: infeasible under the cap
    dirv = A.Dirv(q, q - pos, mid, v, jnp.int32(5), jnp.array([True, False, False, False]),
                  q * px / v, ep1.slot[0])
    p = _params(spec, rc, be.n)
    hour = A._eoa_hour_fn(spec, rc, be, pe, p["eoa"], True, 24, jnp.arange(be.n))
    hx = A.hours_of(spec, ep1, be)
    hx1 = jax.tree_util.tree_map(lambda a: a[1], hx)
    h0 = (jnp.zeros((be.n_ids + 1, rc.hidden)), ep1.slot[0])
    rk = A.risk_init(v, rc.m1env)
    carry = (bs, rk, dirv, h0, jax.random.PRNGKey(0), jnp.float32(0.0), jnp.float32(0.0))
    (bs2, _, dirv2, _, _, _, _), (tr, hi) = jax.jit(hour)(carry, (hx1, jnp.int32(0)))
    assert float(np.asarray(tr.pmask).sum()) == 0 and float(np.asarray(tr.reward).sum()) == 0
    assert bool(dirv2.active[0])  # the strategic residual is kept
    np.testing.assert_allclose(np.asarray(be.pos(bs2)), np.asarray(pos), rtol=1e-5)


def test_holdings_above_the_cap_never_reverse_a_parent():
    """Review finding (cycle 2): when held positions alone exceed the gross cap (price moves), the
    environment's proportional projection of the target vector turned buys into sales. The
    backend now sets the parent to exactly target - position; exposure-increasing fills stay
    capped by the environment's fill check."""
    for execution in (False, True):
        rc, pe, be = cell("s", execution)
        pe = pe._replace(participation=jnp.float32(1e9))
        ep = first(batch(rc, pe, need_of(A.ARMS["flat"]), n=2))
        bs = be.start(ep, pe)
        keys = be.hour_keys(ep)
        exe = (lambda so, j, c: (jnp.ones_like(so.rem), jnp.zeros_like(so.rem), None, c, None)) \
            if execution else None
        hour = jax.jit(lambda s, tu, k, p_: be.hour(s, tu, k, p_, exe, None)[:2])
        px, _, v = be.marks(bs, pe)
        bs, _ = hour(bs, jnp.array([0.6, 0.0, 0.4, 0.0]) * v / px, keys[rc.warmup], pe)
        # tighten the cap below the held exposure (the same state as after a price rise)
        pe2 = pe._replace(max_gross=jnp.float32(0.9))
        pos0 = np.asarray(be.pos(bs), np.float64)
        req = pos0 + np.array([50.0, 3240.0, -1.0, 0.0])
        bs, out = hour(bs, jnp.asarray(req, jnp.float32), keys[rc.warmup + 1], pe2)
        fills = np.asarray(out.fill, np.float64)
        parent = req - pos0
        assert (fills * parent[None] >= -1e-6).all(), (fills.sum(0), parent)
        assert fills.sum(0)[0] >= -1e-6 and fills.sum(0)[2] <= 1e-6
