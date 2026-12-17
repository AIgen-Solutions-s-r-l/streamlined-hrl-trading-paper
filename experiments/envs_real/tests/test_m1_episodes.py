"""Real-data episodes in M1's interface (experiments/m1/README.md, m1.market.make_episodes)."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs_real import data as D
from envs_real import m1_episodes as R

from m1 import execution as X  # noqa: E402  (path set by envs_real.m1_episodes)
from m1 import market as MK  # noqa: E402
from m1.config import CostConfig, EltraConfig, EnvConfig, scenario_arrays, v1_sim_params  # noqa: E402


def toy():
    """One asset: bars 0-9, outage 10-11, bars 12-19, stops after 19, relisted at 200."""
    T = 260
    close = np.full((T, 1), np.nan)
    close[:10, 0] = 100 + np.arange(10)
    close[12:20, 0] = 120 + np.arange(8)
    close[200:, 0] = 5.0
    qv = np.where(np.isfinite(close), 1000.0, np.nan)
    qv[15, 0] = 0.0  # a no-trade bar
    import features as F
    ep = F.episodes_from_presence(np.isfinite(close[:, 0]), gap=R.EPISODE_GAP_HOURS)[:, None]
    return close, close * 1.01, close * 0.99, qv, ep.astype(np.int64)


def test_replay_arrays_hold_gaps_and_write_off_after_an_episode():
    close, high, low, qv, ep = toy()
    c, h, lo, v, vx, life, end_close, end_vol = R._replay_arrays(close, high, low, qv, ep, 0.5)
    assert life[0, 0] == 0 and life[199, 0] == 0
    assert life[200, 0] == 1
    assert c[10, 0] == c[11, 0] == 109 and v[10, 0] == 0 and vx[10, 0] == 1000  # outage held
    assert vx[15, 0] == 1000                                   # no-trade bar: last positive volume
    assert c[19 + 168, 0] == 127                              # 7 days: still an outage
    assert c[19 + 169, 0] == 127 * 0.5                         # episode over: haircut
    assert h[100, 0] == lo[100, 0] == c[100, 0]
    assert end_close[5, 0] == 127 * 0.5 and end_vol[5, 0] == 1000
    assert c[200, 0] == 5.0


def test_window_outlives_its_listing_episode():
    close, high, low, qv, ep = toy()
    arr = R._replay_arrays(close, high, low, qv, ep, 0.0)
    c, h, lo, v, vx, life, end_close, end_vol = arr
    f = lambda x: jnp.asarray(np.nan_to_num(x).astype(np.float32))
    src = R.RealSource(f(c), f(h), f(lo), f(v), f(vx), jnp.asarray(life.astype(np.int32)),
                       f(end_close), f(end_vol), jnp.zeros(c.shape, jnp.int32),
                       jnp.zeros((1, 2), jnp.int32), jnp.array([0, 1], jnp.int32), jnp.int32(240))
    wc, wh, wl, wv, wx, wr = R._window(src, 0, 5, 240)
    assert np.all(np.asarray(wc[195:]) == 127.0)  # the relisted token (5.0) never appears
    assert np.all(np.asarray(wv[195:]) == 0.0) and np.all(np.asarray(wx[195:]) == 1000.0)


def test_window_table_uses_nothing_after_the_first_decision():
    close, high, low, qv, ep = toy()
    T = close.shape[0]
    life = R._replay_arrays(close, high, low, qv, ep, 0.0)[5]
    elig = np.isfinite(close)
    env = EnvConfig(horizon=20, warmup=3)
    splits = {"segments": {"development": ["2018-01-01", "2018-02-01"]},
              "segment_use": {}, "folds": []}
    rows, off = R.window_table(life, elig, np.zeros((T, 1), np.int32), T, env, "development",
                               None, "none", splits)
    assert rows.shape[0] > 0 and off.tolist() == [0, rows.shape[0]]
    t0 = rows[:, 1] + env.warmup
    assert np.all(elig[t0, 0]) and np.all(life[rows[:, 1], 0] == life[t0, 0])
    # A window whose asset stops trading after t0 is kept (no survivorship filter).
    assert np.any((t0 <= 19) & (rows[:, 1] + R.n_bars(env) - 1 > 19))


@pytest.fixture(scope="module")
def real():
    if not (D.data_dir() / "panel" / "dense" / "meta.json").exists():
        pytest.skip("no panel")
    env = EnvConfig(horizon=168)
    src, summary = R.make_source(env, "test", fold=0)
    return env, src, summary


def test_real_episodes_match_m1_interface(real):
    env, src, summary = real
    assert summary["windows"] > 10_000 and summary["assets_with_windows"] >= 20
    ecfg = EltraConfig()
    norm = MK.Normalizer(jnp.zeros(50), jnp.ones(50))
    ids = jnp.arange(16) % 7
    ep = R.make_episodes(jax.random.PRNGKey(0), 16, ids, None, None, env, ecfg, norm, None,
                         True, True, source=src)
    sim = v1_sim_params()
    ref = MK.make_episodes(jax.random.PRNGKey(0), 16, jnp.zeros(16, jnp.int32), sim,
                           scenario_arrays(sim), env, ecfg, norm, None, True, True)
    assert type(ep) is type(ref)
    for name in ref._fields:
        a, b = getattr(ep, name), getattr(ref, name)
        assert a.shape == b.shape, name
    for name in ("close", "close_next", "volume", "volume_next", "sigma", "ret", "feats", "rules"):
        assert bool(jnp.all(jnp.isfinite(getattr(ep, name)))), name
    assert bool(jnp.all(ep.close > 0)) and bool(jnp.all(ep.volume_next > 0))
    assert set(np.unique(np.asarray(ep.regime))) <= set(range(-1, 6))


def test_real_episodes_run_through_m1_execution(real):
    env, src, summary = real
    ep = R.make_episodes(jax.random.PRNGKey(1), 32, jnp.zeros(32, jnp.int32), None, None, env,
                         EltraConfig(), None, None, False, False, source=src)
    cost = CostConfig()

    def run(e):
        def body(port, k):
            q = X.target_units(port, jnp.float32(0.5), e.close[k], env) - port.units
            port, info = X.hour_step(port, q, e.close[k], e.close_next[k], e.volume_next[k],
                                     e.sigma[k], cost, env)
            return port, info.ret
        return jax.lax.scan(body, X.init_port(env), jnp.arange(env.horizon))

    port, rets = jax.vmap(run)(ep)
    assert bool(jnp.all(jnp.isfinite(rets))) and bool(jnp.all(port.value > 0))


def test_real_luna_windows_through_the_collapse_are_admitted(real):
    env, src, summary = real
    luna = summary["columns"].index("LUNAUSDT")
    rows = np.asarray(src.table)
    t0 = rows[:, 1] + env.warmup
    end = rows[:, 1] + R.n_bars(env) - 1
    last_terra = (np.datetime64("2022-05-13T23:00") - np.datetime64("2018-01-01T00:00")) \
        // np.timedelta64(1, "h")
    hit = (rows[:, 0] == luna) & (t0 < last_terra) & (end > last_terra)
    assert hit.sum() > 0


def test_bank_needs_longer_windows(real):
    env, src, summary = real
    with pytest.raises(ValueError):
        R.make_eltra_bank(jax.random.PRNGKey(0), 4, src, env, EltraConfig())
    longer = dataclasses.replace(env, horizon=env.horizon + EltraConfig().target_horizon)
    src2, _ = R.make_source(longer, "train", fold=0)
    bank = R.make_eltra_bank(jax.random.PRNGKey(0), 4, src2, env, EltraConfig())
    assert bank.feats.shape[0] == 4 and bool(jnp.all(jnp.isfinite(bank.y[:, bank.lo:bank.hi])))
