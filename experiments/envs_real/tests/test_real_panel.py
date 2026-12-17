"""Mechanics on the real panel (skipped when the data are absent)."""
from __future__ import annotations

import datetime as dt
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs_real import data as D
from envs_real import env as E

SYMS = ["BTCUSDT", "ETHUSDT", "LUNAUSDT", "FTTUSDT", "SOLUSDT"]


@pytest.fixture(scope="module")
def panel():
    if not (D.data_dir() / "panel" / "dense" / "meta.json").exists():
        pytest.skip("no panel; run experiments/data/fetch.py all and build.py")
    host, meta = D.load_host(assets=SYMS, eligibility="listed")
    return host, meta, D.to_device(host)


def hour_of(day: str) -> int:
    t = dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc)
    return int((t - D.T0).total_seconds() // 3600)


def test_luna_collapse_writeoff(panel):
    host, meta, data = panel
    cfg = E.Config(episode_hours=24 * 20, lookback=24)
    s, obs = E.reset_at(cfg, data, hour_of("2022-05-01"))
    step = jax.jit(lambda st, w: E.step_hour(cfg, data, st, w))
    w = jnp.full(len(SYMS), 1.0 / len(SYMS))
    luna = SYMS.index("LUNAUSDT")
    writeoffs, vals, held_luna = 0, [], []
    for _ in range(24 * 20):
        q_before = np.asarray(s.q)
        elig = np.asarray(data.eligible[s.h])
        s, obs, r, d, info = step(s, w)
        writeoffs += int(info["writeoffs"])
        vals.append(float(info["value"]))
        held_luna.append(float(s.q[luna]))
        assert np.isfinite(float(r))
        assert np.all((np.asarray(s.q) <= q_before + 1e-6) | elig)  # no buys when ineligible
    assert writeoffs == 1
    assert held_luna[-1] == 0.0
    assert 0 < min(vals) and max(vals) < 2 * cfg.initial_value
    # Terra's last bar is on 2022-05-13; seven days later the position is written off.
    gone = hour_of("2022-05-21") - hour_of("2022-05-01")
    assert all(x == 0.0 for x in held_luna[gone:])


def test_luna_last_bar_buy_does_not_inherit_the_new_token(panel):
    """Review finding: buying Terra in its last bar and holding through the relisting valued
    the old units at the new LUNA price (1e6 -> 2.3e9 USDT)."""
    host, meta, data = panel
    luna = SYMS.index("LUNAUSDT")
    cfg = E.Config(episode_hours=24 * 30, lookback=24)
    close5 = np.where(host["qv5"][:, luna] > 0, 1, 0)
    last = int(np.nonzero(close5[: 12 * hour_of("2022-05-20")])[0][-1])
    h = last // 12 - 1
    s, _ = E.reset_at(cfg, data, h)
    w = np.zeros(len(SYMS), np.float32)
    w[luna] = 0.5
    fr = np.zeros((12, len(SYMS)), np.float32)
    fr[last % 12, luna] = 1.0
    s, *_ = E.step_hour(cfg, data, s, jnp.asarray(w), jnp.asarray(fr))
    step = jax.jit(lambda st, ww: E.step_hour(cfg, data, st, ww))
    for _ in range(24 * 25):
        s, _, r, d, info = step(s, jnp.asarray(w))
        assert float(info["value"]) < 2 * cfg.initial_value
    assert float(s.q[luna]) == 0.0 or int(s.h) >= hour_of("2022-05-31")


def test_fills_respect_participation_on_real_bars(panel):
    host, meta, data = panel
    cfg = E.Config(initial_value=1e9, episode_hours=48)  # large book: the cap binds
    s, _ = E.reset_at(cfg, data, hour_of("2021-03-01"))
    s = E.decide(cfg, data, s, jnp.full(len(SYMS), 0.2))
    for k in range(12):
        j = 12 * (int(s.h) + 1) + k
        q0 = np.asarray(s.q)
        s, ex = E.execute(cfg, data, s, jnp.ones(len(SYMS)))
        fill = np.asarray(ex["fill"], np.float64)
        cap = cfg.participation * host["qv5"][j] / np.where(np.isfinite(host["vwap5"][j]),
                                                           host["vwap5"][j], np.inf)
        assert np.all(np.abs(fill) <= cap * (1 + 1e-4) + 1e-9)
    assert np.any(np.asarray(s.parent) > 0)


def test_segment_sampling_uses_splits(panel):
    host, meta, data = panel
    splits = json.loads(D.SPLITS.read_text())
    starts = D.episode_starts(meta["n_hours"], 720, 24, "test", 8, splits)
    a, b = D.segment_bounds("test", 8, splits)
    assert starts.size > 0
    assert D.T0_MS + (int(starts.max()) + 721) * D.HOUR_MS <= b
