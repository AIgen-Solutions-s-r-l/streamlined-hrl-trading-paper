"""Unit tests of the replay environment on small hand-built panels (no market data needed)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs_real import data as D
from envs_real import env as E

jax.config.update("jax_platforms", "cpu")


def synth(T=200, N=3, F=4, seed=0, qv=1e9, price=100.0):
    """Host arrays shaped like data.load_host output, deterministic, liquid by default."""
    rng = np.random.default_rng(seed)
    T5 = 12 * T
    close5 = price * np.exp(np.cumsum(rng.normal(0, 1e-3, (T5, N)), 0))
    host = {
        "feat": rng.normal(size=(T, N, F)).astype(np.float32),
        "present_h": np.ones((T, N), bool),
        "eligible": np.ones((T, N), bool),
        "known": np.ones((T, N), bool),
        "adv": np.full((T, N), qv * 288, np.float32),
        "sigma": np.full((T, N), 0.03, np.float32),
        "vwap5": close5.astype(np.float32),
        "qv5": np.full((T5, N), qv, np.float32),
        "mark5": close5.astype(np.float32),
        "exit5": np.zeros((T5, N), bool),
        "half_spread": np.full(N, 5e-4, np.float32),
    }
    return host


def dev(host):
    return D.to_device(host)


ZERO_COST = dict(fee_bps=0.0, impact_coef=0.0, impact_cap=0.0)


def run_hour(cfg, data, s, w, fracs=None):
    return E.step_hour(cfg, data, s, jnp.asarray(w, jnp.float32), fracs)


def test_window_is_gathered_by_index():
    host = synth()
    cfg = E.Config(lookback=8, episode_hours=10)
    s, obs = E.reset_at(cfg, dev(host), 50, check_segments=False)
    np.testing.assert_array_equal(np.asarray(obs.features), host["feat"][43:51])
    np.testing.assert_array_equal(np.asarray(obs.present), host["present_h"][43:51])


def test_observation_does_not_read_the_future():
    host = synth()
    cfg = E.Config(lookback=8, episode_hours=10)
    _, a = E.reset_at(cfg, dev(host), 50, check_segments=False)
    fut = {k: v.copy() for k, v in host.items()}
    fut["feat"][51:] = 1e6
    fut["present_h"][51:] = False
    fut["mark5"][12 * 51:] *= 3.0  # bars of hour 51 onward: after the decision at close of 50
    fut["vwap5"][12 * 51:] *= 3.0
    _, b = E.reset_at(cfg, dev(fut), 50, check_segments=False)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_zero_cost_accounting_is_mark_to_market():
    host = synth(N=2)
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=5, **ZERO_COST, cost_scale=0.0)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    s, _, r, _, info = run_hour(cfg, data, s, [0.5, 0.3])
    # Recompute in numpy: TWAP fills at VWAP of each bar of hour 21, value at its last mark.
    v0 = cfg.initial_value
    mark0 = host["mark5"][12 * 21 - 1].astype(np.float64)
    q_target = np.array([0.5, 0.3]) * v0 / mark0
    q = np.zeros(2)
    cash = v0
    for k in range(12):
        j = 12 * 21 + k
        fill = (q_target - q) / (12 - k)
        cash -= np.sum(fill * host["vwap5"][j])
        q += fill
    v1 = cash + np.sum(q * host["mark5"][12 * 22 - 1])
    np.testing.assert_allclose(float(info["value"]), v1, rtol=2e-6)
    np.testing.assert_allclose(float(r), np.log(v1 / v0), atol=2e-6)
    np.testing.assert_allclose(np.asarray(s.q), q, rtol=1e-5)


def test_cash_identity_with_costs():
    host = synth(N=3, seed=1)
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=5)
    s, _ = E.reset_at(cfg, data, 30, check_segments=False)
    s1 = E.decide(cfg, data, s, jnp.array([0.4, 0.4, 0.2]))
    s2 = s1
    for k in range(12):
        s2, _ = E.execute(cfg, data, s2, E.twap_fracs(cfg, 3)[k])
    acc = dict(zip(E.ACC_NAMES, np.asarray(s2.acc, np.float64)))
    traded = np.asarray(s2.q - s1.q, np.float64)
    vw = host["vwap5"][12 * 31:12 * 32].astype(np.float64)
    # Each bar's fill is 1/(12-k) of the remaining parent, so all bars equal here (liquid).
    fills = traded / 12
    spend = np.sum(fills[None, :] * vw)
    costs = acc["fee"] + acc["spread"] + acc["impact"] + acc["writeoff_loss"]
    np.testing.assert_allclose(cfg.initial_value - float(s2.cash), spend + costs, rtol=1e-5)
    assert acc["fee"] > 0 and acc["spread"] > 0 and acc["impact"] > 0
    np.testing.assert_allclose(acc["fee"], 1e-3 * acc["traded_notional"], rtol=1e-5)


def test_participation_cap_and_partial_fills():
    host = synth(N=1, qv=1e4)  # 1% of 1e4 USDT = 100 USDT per bar
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=5)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    s = E.decide(cfg, data, s, jnp.array([1.0]))
    for k in range(12):
        j = 12 * 21 + k
        q0 = float(s.q[0])
        s, _ = E.execute(cfg, data, s, jnp.ones(1))
        filled_notional = (float(s.q[0]) - q0) * host["vwap5"][j, 0]
        assert filled_notional <= 0.01 * 1e4 * (1 + 1e-5)
        np.testing.assert_allclose(filled_notional, 100.0, rtol=1e-4)
    assert float(s.parent[0]) > 0  # unfilled remainder stays in the parent order


def test_no_fill_without_trades_and_exec_delay():
    host = synth(N=2)
    host["vwap5"][12 * 21:12 * 21 + 6, 0] = np.nan  # no trades in the first 6 bars of hour 21
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=5, exec_delay_5m=2)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    s = E.decide(cfg, data, s, jnp.array([0.5, 0.5]))
    for k in range(12):
        q0 = np.asarray(s.q)
        s, ex = E.execute(cfg, data, s, jnp.ones(2))
        f = np.asarray(ex["fill"])
        if k < 2:
            assert np.all(f == 0)
        if k < 6:
            assert f[0] == 0
    assert float(s.q[0]) > 0 and float(s.q[1]) > 0


def test_impact_depends_on_parent_size_not_on_split():
    host = synth(N=1, qv=1e12)
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=5, fee_bps=0.0)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    s = E.decide(cfg, data, s, jnp.array([1.0]))
    one = s
    one, _ = E.execute(cfg, data, one, jnp.ones(1))  # whole parent in one bar
    split = s
    for k in range(12):
        split, _ = E.execute(cfg, data, split, E.twap_fracs(cfg, 1)[k])
    n1 = float(one.acc[4])
    imp_one = float(one.acc[2])
    expected = cfg.impact_coef * 0.03 * n1 * (n1 / float(data.adv[20, 0])) ** 0.5
    np.testing.assert_allclose(imp_one, expected, rtol=1e-4)
    # Same notional (up to the VWAP path) split over 12 bars: same metaorder impact law.
    n12 = float(split.acc[4])
    exp12 = cfg.impact_coef * 0.03 * n12 * (n12 / float(data.adv[20, 0])) ** 0.5
    np.testing.assert_allclose(float(split.acc[2]), exp12, rtol=1e-3)


def delist(host, asset, last_bar, exit_bar, relist_bar=None, relist_price=None):
    """Asset trades until last_bar; its episode ends (causally) at exit_bar; optional relisting
    of the ticker as a different token at relist_bar with another price level."""
    host["vwap5"][last_bar + 1:, asset] = np.nan
    host["qv5"][last_bar + 1:, asset] = 0
    host["mark5"][last_bar + 1:exit_bar, asset] = host["mark5"][last_bar, asset]
    host["mark5"][exit_bar:, asset] = 0
    host["exit5"][exit_bar, asset] = True
    host["eligible"][exit_bar // 12:, asset] = False
    if relist_bar is not None:
        host["vwap5"][relist_bar:, asset] = relist_price
        host["qv5"][relist_bar:, asset] = 1e9
        host["mark5"][relist_bar:, asset] = relist_price


def test_writeoff_when_listing_episode_ends():
    host = synth(N=2)
    delist(host, 0, last_bar=12 * 22 + 3, exit_bar=12 * 24)
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=10, delist_haircut=0.5)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    s, *_ = run_hour(cfg, data, s, [0.5, 0.5])
    q0 = float(s.q[0])
    assert q0 > 0
    s, *_ = run_hour(cfg, data, s, [0.5, 0.5])      # hour 22: trading stops at bar 3
    assert float(s.q[0]) > 0                        # an outage? not known yet: held
    s, _, _, _, info = run_hour(cfg, data, s, [0.5, 0.5])  # hour 23: still within the episode
    cash_before = float(s.cash)
    q0 = float(s.q[0])
    s, _, _, _, info = run_hour(cfg, data, s, [0.5, 0.5])  # hour 24: episode over
    assert float(s.q[0]) == 0.0 and float(info["writeoffs"]) == 1
    last_mark = host["mark5"][12 * 22 + 3, 0]
    np.testing.assert_allclose(float(info["writeoff_loss"]), 0.5 * q0 * last_mark, rtol=1e-4)
    assert np.isfinite(float(info["value"])) and float(s.cash) > cash_before


def test_buy_on_last_bar_cannot_strand_units_across_a_relisting():
    """Review finding: a buy in the last bar of a delisting kept units that were later valued
    at the price of a different token reusing the ticker."""
    host = synth(N=2)
    last = 12 * 21 + 7
    delist(host, 0, last_bar=last, exit_bar=12 * 23, relist_bar=12 * 24, relist_price=1e5)
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=10)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    fr = np.zeros((12, 2), np.float32)
    fr[7, 0] = 1.0                                   # buy only in the last bar
    s, *_ = run_hour(cfg, data, s, [0.5, 0.0], jnp.asarray(fr))
    assert float(s.q[0]) > 0
    for _ in range(5):
        s, _, r, _, info = run_hour(cfg, data, s, [0.5, 0.0])
        assert float(info["value"]) < 1.1 * cfg.initial_value
    assert float(s.q[0]) == 0.0


def test_gross_cap_holds_on_actual_fills():
    """Review finding: target 100% A, then 100% B while not selling A, gave gross 2."""
    host = synth(N=2)
    host["vwap5"][:] = 100.0
    host["mark5"][:] = 100.0
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=10, **ZERO_COST, cost_scale=0.0)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    s, *_ = run_hour(cfg, data, s, [1.0, 0.0])
    fr = np.zeros((12, 2), np.float32)
    fr[:, 1] = 1.0                                   # buy B, never sell A
    s, _, _, _, info = run_hour(cfg, data, s, [0.0, 1.0], jnp.asarray(fr))
    gross = float(jnp.sum(s.q * 100.0))
    assert gross <= cfg.max_gross * float(info["value"]) * (1 + 1e-5)
    assert float(s.cash) >= -1e-3 * cfg.initial_value


def test_compulsory_exit_when_ineligible():
    host = synth(N=2)
    host["eligible"][21:, 0] = False
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=10)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    s, *_ = run_hour(cfg, data, s, [0.5, 0.5])
    assert float(s.q[0]) > 0
    zero = jnp.zeros((12, 2), jnp.float32)          # the execution agent refuses to trade
    s, *_ = run_hour(cfg, data, s, [0.5, 0.5], zero)
    assert float(s.q[0]) == pytest.approx(0.0, abs=1e-6)


def test_impact_cap_does_not_reward_splitting():
    """Review finding: capping each child separately made two fills cheaper than one."""
    host = synth(N=1, qv=1e12)
    host["adv"][:] = 1e6
    host["sigma"][:] = 0.12
    host["vwap5"][:] = 100.0
    host["mark5"][:] = 100.0
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=5, fee_bps=0.0, max_gross=10.0,
                   initial_value=1e6)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    s = E.decide(cfg, data, s, jnp.array([1.0]))
    one, _ = E.execute(cfg, data, s, jnp.ones(1))
    two, _ = E.execute(cfg, data, s, jnp.array([0.5]))
    two, _ = E.execute(cfg, data, two, jnp.ones(1))
    n1, n2 = float(one.acc[4]), float(two.acc[4])
    assert n1 > 5e5 and abs(n1 - n2) / n1 < 1e-5
    np.testing.assert_allclose(float(one.acc[2]), float(two.acc[2]), rtol=1e-4)
    np.testing.assert_allclose(float(one.acc[2]), 0.10 * n1, rtol=1e-4)  # cap binds


def test_opportunity_shortfall_of_unfilled_parent():
    host = synth(N=1)
    host["qv5"][12 * 21:12 * 22] = 0.0               # no volume: nothing fills
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=5)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    s, _, _, _, info = run_hour(cfg, data, s, [1.0])
    arrival = host["mark5"][12 * 21 - 1, 0]
    end = host["mark5"][12 * 22 - 1, 0]
    parent = cfg.initial_value / arrival
    np.testing.assert_allclose(float(info["shortfall_opportunity"]), parent * (end - arrival),
                               rtol=1e-3, atol=1e-2)
    assert float(info["shortfall_exec"]) == 0.0


def test_bankruptcy_ends_the_episode_with_finite_reward():
    host = synth(N=1)
    host["mark5"][12 * 22:, 0] *= 1e-4               # crash during hour 22
    host["vwap5"][12 * 22:, 0] *= 1e-4
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=10, **ZERO_COST, cost_scale=0.0)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    s, _, r, d, info = run_hour(cfg, data, s, [1.0])
    assert not bool(d)
    s, _, r, d, info = run_hour(cfg, data, s, [1.0])
    assert bool(d) and bool(info["bankrupt"]) and np.isfinite(float(r))


def test_invalid_inputs_are_rejected():
    host = synth(N=2)
    data = dev(host)
    cfg = E.Config(lookback=24, episode_hours=10)
    with pytest.raises(ValueError):
        E.reset_at(cfg, data, 0, check_segments=False)                     # not enough history
    with pytest.raises(ValueError):
        E.reset_at(cfg, data, 195, check_segments=False)                   # not enough future
    with pytest.raises(PermissionError):
        E.reset_at(cfg, data, 50)                    # 2018 is the warm-up segment
    with pytest.raises(TypeError):
        jax.jit(lambda h: E.reset_at(cfg, data, h)[0].h)(jnp.int32(0))
    s, _ = E.reset_at(cfg, data, 50, check_segments=False)
    with pytest.raises(ValueError):
        E.step_hour(cfg, data, s, jnp.ones(2), jnp.ones((13, 2)))
    meta = {"symbols": ["AUSDT", "BUSDT"], "top60": ["AUSDT"], "pit_top20_union": ["AUSDT"]}
    with pytest.raises(ValueError):
        D.select_columns(meta, ["AUSDT", "AUSDT"], None)


def test_exit_flags_mark_the_first_bar_after_an_episode():
    ep = np.array([[-1], [0], [0], [-1], [-1], [1], [2], [2]])
    np.testing.assert_array_equal(D.exit_flags(ep)[:, 0],
                                  [False, False, False, True, False, False, True, False])


def test_long_only_and_gross_cap():
    cfg = E.Config(max_gross=1.0)
    w = E.project_weights(cfg, jnp.array([0.8, -0.3, 0.7, 0.5]),
                          jnp.array([True, True, True, False]))
    np.testing.assert_allclose(np.asarray(w), [0.8 / 1.5, 0.0, 0.7 / 1.5, 0.0], rtol=1e-6)
    s = E.project_weights(cfg, jnp.array([0.2, 0.1, 0.0, 0.0]), jnp.ones(4, bool))
    np.testing.assert_allclose(np.asarray(s), [0.2, 0.1, 0, 0])


def test_vmap_equals_loop_and_autoreset():
    host = synth(N=3, T=300)
    data = dev(host)
    cfg = E.Config(lookback=6, episode_hours=3)
    starts = jnp.arange(10, 200, dtype=jnp.int32)
    keys = jax.random.split(jax.random.PRNGKey(0), 8)
    s, _ = jax.vmap(lambda k: E.reset(cfg, data, k, starts))(keys)
    w = jax.random.uniform(jax.random.PRNGKey(1), (8, 3)) / 3
    step = jax.jit(jax.vmap(lambda st, a: E.step_hour(cfg, data, st, a)))
    sb, ob, rb, db, ib = step(s, w)
    for i in range(8):
        si = jax.tree_util.tree_map(lambda x: x[i], s)
        s1, o1, r1, d1, _ = E.step_hour(cfg, data, si, w[i])
        np.testing.assert_allclose(float(rb[i]), float(r1), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(np.asarray(sb.q[i]), np.asarray(s1.q), rtol=1e-6)
    # Auto-reset: after episode_hours steps every environment has restarted.
    ar = jax.jit(jax.vmap(lambda k, st, a: E.step_hour_autoreset(cfg, data, k, starts, st, a)))
    st = s
    for t in range(3):
        st, _, _, d, _ = ar(jax.random.split(jax.random.PRNGKey(10 + t), 8), st, w)
    assert bool(jnp.all(d))
    assert bool(jnp.all(st.cash == cfg.initial_value)) and bool(jnp.all(st.q == 0))


def test_episode_starts_stay_inside_segment(tmp_path):
    import json
    splits = json.loads(D.SPLITS.read_text())
    n_hours = 9 * 365 * 24
    H, L = 720, 24
    for k in (0, 8):
        for seg in ("train", "validation", "test"):
            h0 = D.episode_starts(n_hours, H, L, seg, k, splits)
            a, b = D.segment_bounds(seg, k, splits)
            assert h0.size > 0
            first = D.T0_MS + (h0.astype(np.int64) + 1) * D.HOUR_MS
            last = D.T0_MS + (h0.astype(np.int64) + H + 1) * D.HOUR_MS
            assert first.min() >= a and last.max() <= b
    for seg in ("unused", "final_test", "warmup"):
        with pytest.raises(PermissionError):
            D.episode_starts(n_hours, H, L, seg, None, splits)


def test_ffill_within_does_not_cross_episodes():
    x = np.array([[1.0], [np.nan], [np.nan], [4.0], [np.nan], [np.nan]])
    ep = np.array([[0], [0], [-1], [1], [1], [-1]])
    out = D.ffill_within(x, ep)
    np.testing.assert_array_equal(np.isnan(out[:, 0]), [False, False, True, False, False, True])
    assert out[1, 0] == 1.0 and out[4, 0] == 4.0


def _hold(cfg, data, h, w):
    s, _ = E.reset_at(cfg, data, h, check_segments=False)
    s, *_ = run_hour(cfg, data, s, w)
    return s


def _gross_ok(s, data, j, cfg, tol=1e-5):
    mark = np.asarray(data.mark5[j], np.float64)
    q = np.asarray(s.q, np.float64)
    g = float(np.sum(q * mark))
    v = float(s.cash) + g
    return g <= cfg.max_gross * v * (1 + tol) + 1e-6 and float(s.cash) >= -tol * cfg.initial_value


def test_rotation_with_sale_costs_respects_the_gross_cap():
    """Cycle-2 finding: proceeds valued at stale marks and sale costs ignored."""
    host = synth(N=2)
    host["vwap5"][:] = 100.0
    host["mark5"][:] = 100.0
    host["vwap5"][12 * 22:12 * 23, 0] = 50.0  # A sells at half the previous mark
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=10)
    s = _hold(cfg, data, 20, [1.0, 0.0])
    s, _, _, _, info = run_hour(cfg, data, s, [0.0, 1.0], jnp.ones((12, 2)))
    assert float(s.q[0]) == pytest.approx(0.0, abs=1e-3) and float(s.q[1]) * 100 > 4e5
    assert float(s.cash) >= -1e-6 * cfg.initial_value
    assert _gross_ok(s, data, 12 * 23 - 1, cfg)


def test_impact_cannot_exceed_the_buy_budget():
    """Cycle-2 finding: incremental impact above impact_cap broke the budget."""
    host = synth(N=1, qv=1e12)
    host["adv"][:] = 1e6
    host["sigma"][:] = 0.12
    host["vwap5"][:] = 100.0
    host["mark5"][:] = 100.0
    host["half_spread"][:] = 0.0
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=5, fee_bps=0.0, initial_value=750_000.0)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    s = E.decide(cfg, data, s, jnp.array([1.0]))
    s, _ = E.execute(cfg, data, s, jnp.array([0.8]))
    s, _ = E.execute(cfg, data, s, jnp.array([1.0]))
    assert float(s.q[0]) * 100 > 5e5                 # most of the order filled
    assert float(s.cash) >= -1e-3
    assert _gross_ok(s, data, 12 * 21 + 1, cfg)


def test_episode_transition_cancels_parents_without_holdings():
    """Cycle-2 finding: a flat account kept its buy parent across a direct episode change."""
    host = synth(N=2)
    j = 12 * 21 + 5
    host["exit5"][j, 0] = True                     # old token ends, a new one trades from j
    host["vwap5"][j:, 0] = 1.0
    host["mark5"][j:, 0] = 1.0
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=10)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    fr = np.zeros((12, 2), np.float32)
    fr[5:, 0] = 1.0                                # try to buy only from the transition on
    s, _, _, _, info = run_hour(cfg, data, s, [0.5, 0.0], jnp.asarray(fr))
    assert float(s.q[0]) == 0.0 and float(s.parent[0]) == 0.0


def test_compulsory_exit_persists_when_eligibility_returns():
    host = synth(N=2)
    host["eligible"][21, 0] = False                # ineligible at one decision only
    host["qv5"][12 * 22 + 1:12 * 23, 0] = 0.0      # liquidity only in the first bar
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=10, initial_value=1e4)
    s = _hold(cfg, data, 20, [0.5, 0.5])
    zero = jnp.zeros((12, 2), jnp.float32)
    s, *_ = run_hour(cfg, data, s, [0.5, 0.5], zero)
    assert float(s.q[0]) > 0 and bool(s.must_exit[0])
    q_before = float(s.q[0])
    s, *_ = run_hour(cfg, data, s, [0.5, 0.5], zero)  # eligible again, agent wants to keep it
    assert float(s.q[0]) < q_before or float(s.q[0]) == 0.0
    assert bool(s.must_exit[0]) or float(s.q[0]) == 0.0


def test_weights_with_small_positive_equity():
    host = synth(N=1)
    host["vwap5"][:] = 100.0
    host["mark5"][:] = 100.0
    host["mark5"][12 * 22 - 1:, 0] = 50.0
    host["vwap5"][12 * 22 - 1:, 0] = 50.0
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=5, initial_value=1.0, min_value_frac=0.01,
                   **ZERO_COST, cost_scale=0.0)
    s, _ = E.reset_at(cfg, data, 20, check_segments=False)
    s, obs, _, d, info = run_hour(cfg, data, s, [1.0])
    v = float(info["value"])
    assert v < 1.0 and not bool(d)
    np.testing.assert_allclose(float(obs.weights[0]) + float(obs.cash), 1.0, atol=1e-5)


def test_finish_hour_executes_skipped_bars():
    """Cycle-2 finding: finish_hour right after decide skipped a write-off."""
    host = synth(N=1)
    host["exit5"][12 * 22 + 3, 0] = True
    host["vwap5"][12 * 22:, 0] = np.nan
    host["qv5"][12 * 22:, 0] = 0.0
    host["mark5"][12 * 22 + 3:, 0] = 0.0
    data = dev(host)
    cfg = E.Config(lookback=4, episode_hours=10, delist_haircut=1.0)
    s = _hold(cfg, data, 20, [1.0])
    assert float(s.q[0]) > 0
    s1 = E.decide(cfg, data, s, jnp.array([0.0]))
    s2, _, _, info = E.finish_hour(cfg, data, s1)
    assert float(s2.q[0]) == 0.0 and float(info["writeoffs"]) == 1
    assert float(info["shortfall_cancelled"]) > 0           # the missed sale is recorded
    s3, _ = E.execute(cfg, data, s2._replace(sub=jnp.int32(12)), jnp.ones(1))
    assert int(s3.sub) == 12                                 # no-op after the 12th bar


def test_unknown_assets_are_hidden_from_observations():
    host = synth(N=2)
    host["known"][:40, 1] = False
    data = dev(host)
    cfg = E.Config(lookback=8, episode_hours=5)
    _, obs = E.reset_at(cfg, data, 30, check_segments=False)
    assert float(jnp.abs(obs.features[:, 1]).sum()) == 0.0 and not bool(obs.present[:, 1].any())
    _, obs = E.reset_at(cfg, data, 45, check_segments=False)
    assert float(jnp.abs(obs.features[:, 1]).sum()) > 0.0


def test_runs_with_x64_enabled():
    import subprocess
    import sys
    from pathlib import Path
    code = (
        "import jax; jax.config.update('jax_enable_x64', True)\n"
        "import jax.numpy as jnp, numpy as np, sys\n"
        f"sys.path[:0] = [{str(Path(__file__).resolve().parents[2])!r}, "
        f"{str(Path(__file__).resolve().parent)!r}]\n"
        "from test_env import synth, dev\n"
        "from envs_real import env as E\n"
        "data = dev(synth(N=2)); cfg = E.Config(lookback=4, episode_hours=5)\n"
        "s, _ = E.reset_at(cfg, data, 20, check_segments=False)\n"
        "s, o, r, d, i = E.step_hour(cfg, data, s, jnp.array([0.5, 0.5], jnp.float64))\n"
        "assert np.isfinite(float(r)); print('ok')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr[-2000:]
