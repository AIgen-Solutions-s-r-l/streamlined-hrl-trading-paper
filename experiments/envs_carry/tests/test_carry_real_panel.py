"""The carry environment on the real panels (skips without them). Mechanics only: these tests
check accounting, timing and listing events; they record no strategy return."""
from __future__ import annotations

import datetime as dt
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs_carry import data as D
from envs_carry import env as E
from envs_real.data import data_dir

jax.config.update("jax_platforms", "cpu")


def hour(day: str) -> int:
    return int((dt.datetime.fromisoformat(day) - dt.datetime(2018, 1, 1)).total_seconds() // 3600)


@pytest.fixture(scope="module")
def panel():
    root = data_dir() / "panel"
    if not (root / "perp" / "dense" / "meta.json").exists():
        pytest.skip("no perp panel; run fetch_perp.py all and build_perp.py")
    host, meta = D.load_host(assets=["BTCUSDT", "ETHUSDT", "LUNAUSDT", "FTTUSDT"])
    return host, meta, D.to_device(host)


def test_columns_and_shapes(panel):
    host, meta, data = panel
    T = meta["n_hours"]
    assert host["feat"].shape == (T, 4, len(meta["features"]))
    assert len(meta["features"]) == 32
    full, fmeta = D.load_host(assets="matched", n_assets=None)
    assert len(fmeta["columns"]) == len({g["spot"] for g in fmeta["perp_segments"]})


def test_identity_on_real_bars_through_luna_and_ftt(panel):
    """Hedged and unhedged positions through the Terra collapse (May 2022) and the FTX collapse
    (Nov 2022): the NAV identity holds every hour, exits settle, the wallet never goes negative."""
    host, meta, data = panel
    cfg = E.Config(episode_hours=24 * 30, perp_leverage=2.0)
    for a, start in ((2, "2022-04-25"), (3, "2022-10-25"), (0, "2022-10-25")):
        s, _ = E.reset(cfg, data, a, hour(start))
        exits, liq = 0, 0
        for t in range(24 * 30):
            v0 = float(E.value(data, s))
            s, _, r, d, i = E.step(cfg, data, s, jnp.array([0.6, -0.6], jnp.float32))
            parts = sum(float(i[k]) * c for k, c in (
                ("pnl_spot", 1), ("pnl_perp", 1), ("funding", 1), ("cost_spot", -1),
                ("cost_perp", -1), ("liq_fee", -1), ("insurance", 1), ("writeoff_loss", -1)))
            assert float(E.value(data, s)) - v0 == pytest.approx(parts, abs=1e-5 * max(v0, 1))
            assert float(s.W) >= -1e-3 and float(s.cash) >= -1e-3
            exits += int(host["p_exit"][int(s.h), a]) + int(host["s_exit"][int(s.h), a])
            liq += int(i["liquidated"])
            if bool(d):
                break
        if a in (2, 3):  # LUNA and FTT: the joined segment ends in the window
            assert exits >= 1 and float(s.qp) == 0.0


def test_funding_matches_published_events(panel):
    """A short BTC perp receives -qp x mark x rate at each published funding time, and nothing
    in other hours."""
    host, meta, data = panel
    cfg = E.Config(episode_hours=200)
    h0 = hour("2023-03-01")
    s, _ = E.reset(cfg, data, 0, h0)
    for t in range(100):
        s1, _, r, d, i = E.step(cfg, data, s, jnp.array([0.5, -0.5], jnp.float32))
        k = int(s1.h)
        rate = float(host["p_funding"][k, 0])
        want = -float(s1.qp) * float(host["p_mark"][k, 0]) * rate
        assert float(i["funding"]) == pytest.approx(want, rel=1e-5, abs=1e-6)
        if rate == 0.0:
            assert float(i["funding"]) == 0.0
        s = s1
    events = np.nonzero(host["p_funding"][h0:h0 + 101, 0] != 0)[0]
    assert 10 <= events.size <= 14  # 8-hourly on BTC in 2023


def test_pair_starts_inside_segments_and_forbidden_segments(panel):
    host, meta, data = panel
    cfg = E.Config()
    pairs = D.pair_starts(host, meta["n_hours"], cfg.episode_hours, cfg.lookback, "test", fold=2)
    splits = json.loads((D.episode_starts.__globals__["SPLITS"]).read_text())
    a, b = splits["folds"][2]["test"]
    lo, hi = hour(a), hour(b)
    assert pairs.size and pairs[:, 1].min() + 1 >= lo
    assert pairs[:, 1].max() + cfg.episode_hours + 1 <= hi
    assert host["p_ok"][pairs[:, 1], pairs[:, 0]].all()
    for seg in ("unused", "final_test", "warmup"):
        with pytest.raises(PermissionError):
            D.pair_starts(host, meta["n_hours"], cfg.episode_hours, cfg.lookback, seg)
