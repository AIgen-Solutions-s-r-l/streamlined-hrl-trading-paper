"""Market pass and environment pass: same paths as envs_xl, exact restart, causality, ELTRA per
asset with shared weights."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs_xl.m1_interface import XLSim, simulate_path
from m1.eltra import skb_outputs
from m1.features import FEATURE_LOOKBACK, compute_features
from m1.market import eltra_outputs
from xl.config import SWITCHES, T_MAX, WARMUP
from xl.market import Need, env_config, market_path, raw_features

from helpers import batch, cell, eltra_ref, first


@pytest.mark.parametrize("preset,execution", [("s", False), ("m", True)])
def test_market_path_is_envs_xl_simulate_path(preset, execution):
    rc, pe, _ = cell(preset, execution)
    n = 120
    key = jax.random.PRNGKey(11)
    path, x = jax.jit(lambda k: market_path(k, env_config(rc), pe, n))(key)
    ref = jax.jit(lambda k: simulate_path(k, XLSim(env_config(rc), pe), n))(key)
    for f in path._fields:
        np.testing.assert_array_equal(np.asarray(getattr(path, f)), np.asarray(getattr(ref, f)), f)
    np.testing.assert_allclose(np.asarray(pe.p0 * jnp.exp(x)), np.asarray(path.close), rtol=1e-6)


@pytest.mark.parametrize("preset,execution,cond", [("s", False, "base"), ("m", True, "crash"),
                                                   ("m", False, "all")])
def test_env_pass_reproduces_the_market_pass(preset, execution, cond):
    """The environment, jump-started at bar warmup - 1 and stepped one warm-up hour, reproduces
    the market pass's closes bit for bit at every decision bar (any trades: impact is not in the
    fundamental)."""
    rc, pe, be = cell(preset, execution)
    sw = jnp.broadcast_to(jnp.asarray(SWITCHES[cond], jnp.float32), (2, 4))
    ep = first(batch(rc, pe, Need(), n=2, switches=sw))
    p = be.params(ep, pe)
    bs = jax.jit(lambda e: be.start(e, p))(ep)
    assert int(bs.t) == rc.warmup
    keys = be.hour_keys(ep)
    exe = (lambda so, j, c: (jnp.full_like(so.rem, 0.5), jnp.full_like(so.rem, 0.5), None, c, None)) \
        if execution else None
    hour = jax.jit(lambda s, tu, k: be.hour(s, tu, k, p, exe, None)[:2])
    for k in range(rc.horizon):
        px, _, v = be.marks(bs, p)
        np.testing.assert_array_equal(np.asarray(px), np.asarray(ep.close[k]))  # bit for bit
        w = jnp.where(jnp.arange(be.n) % 2 == k % 2, 0.4, 0.0) / be.n
        bs, out = hour(bs, w * v / px, keys[rc.warmup + k])


def test_warmup_covers_the_longest_eltra_window():
    """M1's eltra_outputs uses dynamic_slice, which maps a negative start to the end of the array
    (future bars). XL's warm-up keeps every window inside the valid feature rows."""
    assert WARMUP >= FEATURE_LOOKBACK + T_MAX - 1
    assert WARMUP - T_MAX + 1 >= FEATURE_LOOKBACK


def test_stress_onsets_after_the_warmup():
    rc, pe, _ = cell("m", False)
    for f in ("crash_start", "shift_start", "drought_start", "corr_start"):
        lo, hi = np.asarray(getattr(pe, f))
        assert lo >= rc.warmup and hi <= rc.warmup + rc.horizon, (f, lo, hi)


def test_eltra_per_asset_with_shared_weights():
    """skb[t, a] = M1's skb_outputs(one state, window of asset a ending at bar t); permuting the
    assets of a path permutes ELTRA's outputs."""
    rc, pe, _ = cell("s", False)
    e = eltra_ref(64, 24)
    ep = batch(rc, pe, Need(skb=True), n=2, eref=e)
    path, _ = market_path(ep.key[0], env_config(rc), pe, rc.n_bars())
    raw = raw_features(path)  # [N, n, 50]
    for k in (0, rc.horizon - 1):
        t = rc.warmup + k
        for a in range(raw.shape[0]):
            ref = skb_outputs(e.state, raw[a, t - 24 + 1: t + 1], 5)
            np.testing.assert_allclose(np.asarray(ep.skb[0, k, a]), np.asarray(ref), rtol=2e-5, atol=2e-6)
    perm = jnp.array([2, 0, 3, 1])
    t = rc.warmup + jnp.arange(rc.horizon)
    out = eltra_outputs(e.state, raw[perm], t, e.ecfg, 256)
    np.testing.assert_allclose(np.asarray(out), np.asarray(jnp.swapaxes(ep.skb[0], 0, 1)[perm]),
                               rtol=2e-5, atol=2e-6)


def test_market_observables_are_causal():
    """Features, ELTRA outputs and the M1 observables at step k depend only on bars <= warmup + k:
    truncating the path after that bar does not change them."""
    rc, pe, _ = cell("s", False)
    path, _ = market_path(jax.random.PRNGKey(3), env_config(rc), pe, rc.n_bars())
    raw = raw_features(path)
    e = eltra_ref(64, 72)
    for k in (0, 20):
        t = rc.warmup + k
        trunc = jax.tree_util.tree_map(lambda a: a[: t + 1], path)
        rt = raw_features(trunc)
        np.testing.assert_allclose(np.asarray(rt[:, t]), np.asarray(raw[:, t]), rtol=1e-5, atol=1e-6)
        a = eltra_outputs(e.state, raw, jnp.array([t]), e.ecfg, 16)
        b = eltra_outputs(e.state, rt, jnp.array([t]), e.ecfg, 16)
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-6)


def test_features_of_a_bar_do_not_see_its_intrahour_future():
    """M1's features at bar t read bar t's high/low (the hour that ended at t) and nothing of
    hour t + 1's five-minute bridge: replacing hour t + 1 changes no feature at t."""
    rc, pe, _ = cell("m", True)
    path, _ = market_path(jax.random.PRNGKey(4), env_config(rc), pe, 300)
    t = 250
    p2 = path._replace(high=path.high.at[t + 1:].multiply(1.5), low=path.low.at[t + 1:].multiply(0.5),
                       close=path.close.at[t + 1:].multiply(1.1), volume=path.volume.at[t + 1:].multiply(3))
    sw = lambda a: jnp.swapaxes(a, 0, 1)  # noqa: E731
    f1 = jax.vmap(compute_features)(sw(path.close), sw(path.high), sw(path.low), sw(path.volume))
    f2 = jax.vmap(compute_features)(sw(p2.close), sw(p2.high), sw(p2.low), sw(p2.volume))
    np.testing.assert_array_equal(np.asarray(f1[:, : t + 1]), np.asarray(f2[:, : t + 1]))
