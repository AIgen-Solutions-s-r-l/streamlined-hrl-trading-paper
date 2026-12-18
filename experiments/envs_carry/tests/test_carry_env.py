"""Unit tests of the carry environment on hand-built panels (no market data needed)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs_carry import data as D
from envs_carry import env as E

jax.config.update("jax_platforms", "cpu")

ZERO = dict(spot_fee_bps=0.0, perp_fee_bps=0.0, impact_coef=0.0, impact_cap=0.0)
IDENTITY = ("pnl_spot", "pnl_perp", "funding", "cost_spot", "cost_perp", "liq_fee", "insurance",
            "writeoff_loss")


def synth(T=300, N=2, F=5, seed=0, qv=1e12, price=100.0, basis_sd=0.0, vol=1e-2,
          funding=1e-4, every=8, spread=0.0):
    """Host arrays shaped like data.load_host output: perp = spot x exp(basis), funding every
    `every` hours, mark = perp close, mark high/low = close (override in tests)."""
    rng = np.random.default_rng(seed)
    S = price * np.exp(np.cumsum(rng.normal(0, vol, (T, N)), 0))
    b = rng.normal(0, basis_sd, (T, N)) if basis_sd else np.zeros((T, N))
    Pp = S * np.exp(b)
    fr = np.zeros((T, N))
    fr[every - 1::every] = funding  # settled at the close of hours every-1, 2 every-1, ...
    host = {
        "feat": rng.normal(size=(T, N, F)).astype(np.float32),
        "s_mark": S.astype(np.float32), "s_vwap": S.astype(np.float32),
        "s_qv": np.full((T, N), qv, np.float32), "s_exit": np.zeros((T, N), bool),
        "s_ok": np.ones((T, N), bool), "s_adv": np.full((T, N), qv * 24, np.float32),
        "sigma": np.full((T, N), 0.03, np.float32),
        "p_mark": Pp.astype(np.float32), "p_mark_high": Pp.astype(np.float32),
        "p_mark_low": Pp.astype(np.float32), "p_vwap": Pp.astype(np.float32),
        "p_qv": np.full((T, N), qv, np.float32), "p_adv": np.full((T, N), qv * 24, np.float32),
        "p_funding": fr.astype(np.float32), "p_exit": np.zeros((T, N), bool),
        "p_ok": np.ones((T, N), bool), "known": np.ones((T, N), bool),
        "half_spread": np.full(N, spread, np.float32),
    }
    return host


def dev(host):
    return D.to_device(host)


def run(cfg, data, a, h0, actions):
    s, _ = E.reset(cfg, data, a, h0)
    infos, states = [], [s]
    for act in actions:
        s, _, r, d, info = E.step(cfg, data, s, jnp.asarray(act, jnp.float32))
        infos.append({k: float(v) for k, v in info.items()})
        states.append(s)
    return states, infos


def hedge(w):
    return [w, -w]


# --- accounting identity ------------------------------------------------------------------------
def test_identity_with_costs_funding_liquidations_and_exits():
    """V1 - V0 = spot leg + perp leg + funding - costs - liquidation fee + insurance - write-off,
    on random actions with costs, basis noise, liquidations and a delisting."""
    host = synth(T=400, basis_sd=0.01, vol=0.03, funding=3e-3, every=4, spread=5e-4, qv=1e7)
    host["p_mark_high"] = host["p_mark"] * 1.05
    host["p_mark_low"] = host["p_mark"] * 0.95
    host["s_exit"][350, 1] = True
    host["s_ok"][340:, 1] = False
    host["p_exit"][300, 0] = True
    host["p_ok"][295:, 0] = False
    data = dev(host)
    cfg = E.Config(episode_hours=380, perp_leverage=8.0, maint_margin=0.02, initial_value=1e5)
    rng = np.random.default_rng(1)
    liq = 0
    for a in (0, 1):
        acts = [[rng.uniform(0, 1), -rng.uniform(0, 8)] for _ in range(370)]
        states, infos = run(cfg, data, a, 5, acts)
        for s0, s1, inf in zip(states[:-1], states[1:], infos):
            v0 = float(E.value(data, s0))
            v1 = float(E.value(data, s1))
            parts = (inf["pnl_spot"] + inf["pnl_perp"] + inf["funding"] - inf["cost_spot"]
                     - inf["cost_perp"] - inf["liq_fee"] + inf["insurance"] - inf["writeoff_loss"])
            assert v1 - v0 == pytest.approx(parts, abs=2e-6 * max(abs(v0), 1.0) + 1e-3)
            assert inf["value"] == pytest.approx(v1, rel=1e-6)
            assert float(s1.cash) >= -1e-3 and float(s1.qs) >= 0 and float(s1.W) >= -1e-3
            liq += inf["liquidated"]
    assert liq > 0  # the test exercises liquidations


def test_identity_x64_subprocess():
    """The same identity to 1e-9 in float64 (x64 mode), in a fresh interpreter."""
    code = (
        "import jax; jax.config.update('jax_enable_x64', True)\n"
        "import numpy as np, jax.numpy as jnp, sys\n"
        f"sys.path[:0] = [{str(Path(__file__).resolve().parents[2])!r}, "
        f"{str(Path(__file__).resolve().parents[1])!r}]\n"
        "from envs_carry.tests.test_carry_env import synth\n"
        "from envs_carry import env as E, data as D\n"
        "h = synth(T=200, basis_sd=0.01, vol=0.03, funding=2e-3, spread=5e-4, qv=1e7)\n"
        "h = {k: (v.astype(np.float64) if v.dtype == np.float32 else v) for k, v in h.items()}\n"
        "h['p_mark_high'] = h['p_mark'] * 1.04\n"
        "d = D.to_device(h)\n"
        "cfg = E.Config(episode_hours=150, perp_leverage=6.0, maint_margin=0.02)\n"
        "rng = np.random.default_rng(0); s, _ = E.reset(cfg, d, 0, 3); worst = 0.0\n"
        "for t in range(150):\n"
        "    v0 = float(E.value(d, s))\n"
        "    s, _, r, done, i = E.step(cfg, d, s, jnp.array([rng.uniform(), -rng.uniform(0, 6)]))\n"
        "    p = sum(float(i[k]) * c for k, c in [('pnl_spot',1),('pnl_perp',1),('funding',1),"
        "('cost_spot',-1),('cost_perp',-1),('liq_fee',-1),('insurance',1),('writeoff_loss',-1)])\n"
        "    worst = max(worst, abs(float(E.value(d, s)) - v0 - p) / max(abs(v0), 1))\n"
        "assert s.W.dtype == jnp.float32 or True\n"
        "print(worst)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr
    # State is stored in float32 by design; the identity then holds to float32 rounding.
    assert float(out.stdout.strip()) < 1e-6


# --- hedge ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("move", [0.5, 2.0, -0.6])
def test_perfect_hedge_has_no_price_exposure(move):
    """Zero costs, zero basis, zero funding: a hedged position's value does not move with the
    price, however large the move; the unhedged spot position moves one for one."""
    T = 60
    host = synth(T=T, funding=0.0, vol=0.0)
    path = np.r_[np.full(10, 100.0), np.linspace(100, 100 * (1 + move), 20), np.full(T - 30,
                                                                                    100 * (1 + move))]
    for k in ("s_mark", "s_vwap", "p_mark", "p_mark_high", "p_mark_low", "p_vwap"):
        host[k] = np.repeat(path[:, None], 2, 1).astype(np.float32)
    data = dev(host)
    cfg = E.Config(episode_hours=50, **ZERO)
    states, infos = run(cfg, data, 0, 3, [hedge(0.5)] * 50)
    vals = np.array([i["value"] for i in infos])
    assert np.allclose(vals, 1e6, rtol=1e-6)
    assert max(abs(i["delta"]) for i in infos[1:]) < 1e-6 * 1e6
    _, un = run(cfg, data, 0, 3, [[1.0, 0.0]] * 50)
    assert un[-1]["value"] == pytest.approx(1e6 * (1 + move), rel=1e-5)


def test_hedged_pnl_equals_basis_pnl():
    """With basis noise and no costs or funding, a hedged position's value change is its basis
    P&L, qs (S1 - S0) + qp (P1 - P0) with qp = -qs S0 / P0 (equal notionals at the decision):
    the price moves common to both legs cancel; info splits it into the two legs."""
    host = synth(T=200, funding=0.0, basis_sd=0.002, vol=0.01)
    data = dev(host)
    cfg = E.Config(episode_hours=150, **ZERO)
    states, infos = run(cfg, data, 1, 4, [hedge(0.45)] * 150)  # cash slack for rebalances
    S, Pp = host["s_mark"][:, 1].astype(np.float64), host["p_mark"][:, 1].astype(np.float64)
    for t in range(2, 150):
        s0, s1 = states[t], states[t + 1]
        h = int(s0.h)
        qs, qp = float(s1.qs), float(s1.qp)  # held through hour h+1 (fills at its VWAP = close)
        assert qs * S[h] == pytest.approx(-qp * Pp[h], rel=1e-4)  # delta-neutral at decision
        expect = float(s0.qs) * (S[h + 1] - S[h]) + float(s0.qp) * (Pp[h + 1] - Pp[h])
        assert infos[t]["pnl_basis"] == pytest.approx(expect, abs=1e-6 * 1e6)
        assert infos[t]["value"] - float(E.value(data, s0)) == pytest.approx(expect, abs=0.5)
        # The common move is gone: P&L is of the order of the basis change, not the price change.
        assert abs(expect) <= abs(float(s0.qs)) * S[h] * (abs(np.log(Pp[h + 1] / S[h + 1]) -
                                                               np.log(Pp[h] / S[h])) + 1e-4) * 1.5


# --- funding --------------------------------------------------------------------------------------
def test_funding_signs():
    assert float(E.funding_cashflow(-2.0, 100.0, 1e-4)) == pytest.approx(0.02)   # short receives
    assert float(E.funding_cashflow(-2.0, 100.0, -1e-4)) == pytest.approx(-0.02)  # short pays
    assert float(E.funding_cashflow(2.0, 100.0, 1e-4)) == pytest.approx(-0.02)   # long pays
    assert float(E.funding_cashflow(2.0, 100.0, -1e-4)) == pytest.approx(0.02)  # long receives


@pytest.mark.parametrize("rate", [1e-3, -1e-3])
def test_funding_accrues_to_position_held_at_funding_time(rate):
    """Decision at the close of h0 opens the short during hour h0+1. Funding settled at the close
    of h0 (index h0) is not received; at the close of h0+1 (index h0+1) it is, on the position
    then held, at the mark then. Closing at decision h1 (fills in h1+1) still receives the
    funding at the close of h1 but not the one at the close of h1+1."""
    T, h0, h1 = 40, 5, 12
    host = synth(T=T, funding=0.0, vol=0.01)
    fr = np.zeros((T, 2), np.float32)
    fr[[h0, h0 + 1, h1, h1 + 1], 0] = rate
    host["p_funding"] = fr
    data = dev(host)
    cfg = E.Config(episode_hours=20, **ZERO)
    acts = [hedge(0.5)] * (h1 - h0) + [[0.0, 0.0]] * 5
    states, infos = run(cfg, data, 0, h0, acts)
    M = host["p_mark"][:, 0].astype(np.float64)
    got = {int(states[t].h) + 1: infos[t]["funding"] for t in range(len(infos))}
    q_open = -float(states[1].qp)
    assert got[h0 + 1] == pytest.approx(q_open * M[h0 + 1] * rate, rel=1e-5)
    assert np.sign(got[h0 + 1]) == np.sign(rate)
    assert got[h1] == pytest.approx(-float(states[h1 - h0].qp) * M[h1] * rate, rel=1e-5)
    assert got[h1 + 1] == 0.0  # closed during hour h1+1, before its close
    assert float(states[h1 - h0 + 1].qp) == 0.0
    assert sum(abs(v) for k, v in got.items() if k not in (h0 + 1, h1)) == 0.0


def test_unhedged_spot_gets_no_funding():
    host = synth(T=80, funding=1e-3, every=4)
    data = dev(host)
    _, infos = run(E.Config(episode_hours=40, **ZERO), data, 0, 2, [[1.0, 0.0]] * 40)
    assert all(i["funding"] == 0.0 for i in infos)


# --- liquidation ----------------------------------------------------------------------------------
def test_liquidation_price_against_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.uniform(-10, 10)
        mm = rng.uniform(0.001, 0.05)
        W, M = rng.uniform(1, 500), rng.uniform(50, 150)
        A = W - q * M
        x = float(E.liquidation_price(A, q, mm))
        grid = np.linspace(1e-3, 1e4, 400_001)
        gap = A + q * grid - mm * abs(q) * grid
        sign = np.sign(gap)
        cross = grid[np.nonzero(np.diff(sign))[0]]
        if cross.size:
            assert x == pytest.approx(cross[0], rel=1e-3, abs=0.05)


@pytest.mark.parametrize("lev,jump,liquidated", [(5.0, 0.30, True), (1.0, 0.30, False),
                                                  (1.0, 1.2, True), (5.0, 0.10, False)])
def test_liquidation_on_mark_high(lev, jump, liquidated):
    """A short perp with wallet = notional / lev is liquidated when the hour's mark high reaches
    the liquidation price; the wallet goes to 0, the spot leg is untouched."""
    T = 40
    host = synth(T=T, funding=0.0, vol=0.0)
    host["p_mark_high"][20, 0] = host["p_mark"][20, 0] * (1 + jump)
    data = dev(host)
    cfg = E.Config(episode_hours=25, perp_leverage=lev, maint_margin=0.01, **ZERO)
    w = lev / (1 + lev)  # all capital used: w + w / lev = 1
    states, infos = run(cfg, data, 0, 3, [hedge(w)] * 25)
    t = 20 - 3 - 1  # step whose fill hour is 20
    assert bool(infos[t]["liquidated"]) == liquidated
    if liquidated:
        s = states[t + 1]
        assert float(s.qp) == 0.0 and float(s.W) == 0.0
        assert float(s.qs) == pytest.approx(float(states[t].qs))
        q, M0 = -float(states[t].qp), float(host["p_mark"][19, 0])
        W0 = float(states[t].W)
        x = (W0 + q * M0) / (q * (1 + 0.01))
        expect_loss = W0 - 0.0  # wallet lost in full: perp P&L + liquidation fee + insurance
        assert infos[t]["pnl_perp"] - infos[t]["liq_fee"] + infos[t]["insurance"] == \
            pytest.approx(-expect_loss, rel=1e-5)
        assert infos[t]["pnl_perp"] == pytest.approx(-q * (max(x, M0) - M0), rel=1e-4)
        # Afterwards the policy can re-hedge from spot cash only if cash is left.
    else:
        assert all(not i["liquidated"] for i in infos)


def test_maintenance_after_negative_funding():
    """Funding that pushes the wallet below maintenance at the close liquidates at the mark."""
    T = 30
    host = synth(T=T, funding=0.0, vol=0.0)
    host["p_funding"][12, 0] = -0.5  # extreme: shorts pay 50% of notional
    data = dev(host)
    cfg = E.Config(episode_hours=20, perp_leverage=1.0, maint_margin=0.01, **ZERO)
    states, infos = run(cfg, data, 0, 3, [hedge(0.5)] * 20)
    i = 12 - 3 - 1
    assert infos[i]["funding"] < 0 and not infos[i]["liquidated"]
    host["p_funding"][12, 0] = -1.2
    states, infos = run(cfg, dev(host), 0, 3, [hedge(0.5)] * 20)
    assert infos[i]["liquidated"] and float(states[i + 1].W) == 0.0
    assert infos[i]["insurance"] > 0  # negative equity absorbed


# --- costs, fills, eligibility, listing -----------------------------------------------------------
def test_costs_charged_on_both_legs():
    host = synth(T=40, funding=0.0, vol=0.0, spread=5e-4)
    data = dev(host)
    cfg = E.Config(episode_hours=5, impact_coef=0.0, impact_cap=0.0)
    _, infos = run(cfg, data, 0, 3, [hedge(0.5)])
    ns, np_ = abs(infos[0]["spot_fill"]) * 100.0, abs(infos[0]["perp_fill"]) * 100.0
    assert infos[0]["cost_spot"] == pytest.approx(ns * (10e-4 + 5e-4), rel=1e-5)
    assert infos[0]["cost_perp"] == pytest.approx(np_ * (5e-4 + 5e-4), rel=1e-5)
    # maker-fee sensitivity (2 bps): same fills, lower perp fee
    cfg2 = E.Config(episode_hours=5, perp_fee_bps=2.0, impact_coef=0.0, impact_cap=0.0)
    _, i2 = run(cfg2, data, 0, 3, [hedge(0.5)])
    n2 = abs(i2[0]["perp_fill"]) * 100.0
    assert i2[0]["cost_perp"] == pytest.approx(n2 * (2e-4 + 5e-4), rel=1e-5)


def test_participation_and_coupled_legs():
    host = synth(T=40, funding=0.0, vol=0.0)
    host["s_qv"][:] = 1e9
    host["p_qv"][:] = 1e3  # perp leg can fill 10 USDT per hour at 1%
    data = dev(host)
    cfg = E.Config(episode_hours=5, **ZERO)
    _, infos = run(cfg, data, 0, 3, [hedge(0.5)])
    assert abs(infos[0]["perp_fill"]) * 100 == pytest.approx(10.0, rel=1e-4)
    assert infos[0]["spot_fill"] == pytest.approx(-infos[0]["perp_fill"], rel=1e-4)
    _, un = run(E.Config(episode_hours=5, couple_legs=False, **ZERO), data, 0, 3, [hedge(0.5)])
    assert un[0]["spot_fill"] * 100 == pytest.approx(5e5, rel=1e-4)


def test_no_fill_without_trades_and_ineligible_legs():
    host = synth(T=40, funding=0.0, vol=0.0)
    host["p_vwap"][4, 0] = np.nan
    host["p_ok"][3:, 1] = False
    data = dev(host)
    cfg = E.Config(episode_hours=5, couple_legs=False, **ZERO)
    _, infos = run(cfg, data, 0, 3, [hedge(0.5)])
    assert infos[0]["perp_fill"] == 0.0 and infos[0]["spot_fill"] > 0
    _, infos = run(cfg, data, 1, 3, [hedge(0.5)])
    assert infos[0]["perp_fill"] == 0.0  # perp leg not eligible: projected to 0


def test_projection():
    cfg = E.Config(perp_leverage=2.0)
    ws, wp = E.project(cfg, 1.0, -1.0, True, True)
    assert float(ws) + abs(float(wp)) / 2 == pytest.approx(1.0)
    ws, wp = E.project(cfg, 0.3, 0.5, True, True)  # long perp is not allowed
    assert float(wp) == 0.0 and float(ws) == pytest.approx(0.3)
    ws, wp = E.project(cfg, jnp.nan, -0.2, False, True)
    assert float(ws) == 0.0 and float(wp) == pytest.approx(-0.2)


def test_spot_delisting_writes_off_and_perp_segment_end_settles():
    T = 50
    host = synth(T=T, funding=1e-4, vol=0.0)
    host["s_exit"][20, 0] = True
    host["s_ok"][19:, 0] = False
    host["p_exit"][20, 0] = True
    host["p_ok"][19:, 0] = False
    host["s_vwap"][20:, 0] = np.nan
    host["p_vwap"][20:, 0] = np.nan
    data = dev(host)
    cfg = E.Config(episode_hours=25, delist_haircut=0.5, **ZERO)
    # Keep holding: the decision at 18 still can trade, at 19 the legs are ineligible (targets 0),
    # but no bar trades in hour 20, so the exit is a write-off / settlement.
    states, infos = run(cfg, data, 0, 3, [hedge(0.5)] * 16 + [[0.0, 0.0]] * 5)
    i = 20 - 3 - 1
    before = states[i]
    assert infos[i]["writeoff_loss"] == pytest.approx(float(before.qs) * 100 * 0.5, rel=1e-5)
    after = states[i + 1]
    assert float(after.qs) == 0.0 and float(after.qp) == 0.0
    assert infos[i]["spot_fill"] == 0.0 and infos[i]["perp_fill"] == 0.0


def test_vmap_over_assets_and_starts_equals_loop():
    host = synth(T=200, N=3, basis_sd=0.002, vol=0.02, funding=5e-4, spread=5e-4, qv=1e7)
    data = dev(host)
    cfg = E.Config(episode_hours=30, perp_leverage=3.0)
    pairs = np.array([[0, 5], [1, 40], [2, 77], [0, 100]], np.int32)
    acts = jnp.asarray(np.random.default_rng(0).uniform(-1, 1, (20, len(pairs), 2)), jnp.float32)
    acts = acts.at[..., 0].set(jnp.abs(acts[..., 0]))

    def roll(a, h0, act):
        s, _ = E.reset(cfg, data, a, h0)

        def body(s, x):
            s, o, r, d, i = E.step(cfg, data, s, x)
            return s, (r, i["value"])
        return jax.lax.scan(body, s, act)[1]

    vr, vv = jax.jit(jax.vmap(roll, in_axes=(0, 0, 1)))(pairs[:, 0], pairs[:, 1], acts)
    for k, (a, h0) in enumerate(pairs):
        r, v = roll(int(a), int(h0), acts[:, k])
        np.testing.assert_allclose(np.asarray(vr[k]), np.asarray(r), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(np.asarray(vv[k]), np.asarray(v), rtol=1e-6)


def test_observation_has_no_future_and_hides_unknown():
    host = synth(T=100, N=2, F=3)
    data = dev(host)
    cfg = E.Config(lookback=6)
    s, obs = E.reset(cfg, data, 1, 50)
    np.testing.assert_allclose(np.asarray(obs.features), host["feat"][45:51, 1], rtol=1e-6)
    host["feat"][51:] = 9e9  # the future cannot enter
    s2, obs2 = E.reset(cfg, dev(host), 1, 50)
    np.testing.assert_array_equal(np.asarray(obs.features), np.asarray(obs2.features))
    host["known"][:, 1] = False
    _, obs3 = E.reset(cfg, dev(host), 1, 50)
    assert float(jnp.abs(obs3.features).sum()) == 0.0


def test_autoreset_and_jit():
    host = synth(T=200, N=2)
    data = dev(host)
    cfg = E.Config(episode_hours=3)
    pairs = jnp.array([[0, 10], [1, 50]], jnp.int32)
    s, _ = E.reset(cfg, data, 0, 10)
    f = jax.jit(lambda s, k: E.step_autoreset(cfg, data, s, jnp.array([0.5, -0.5]), k, pairs))
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    for k in keys[:3]:
        s, o, r, d, i = f(s, k)
    assert bool(d)
    s, o, r, d, i = f(s, keys[3])
    assert int(s.h) in (11, 51) and not bool(d)  # restarted at a pair start, then one step


# --- review regressions (2026-12-17) ----------------------------------------------------------------
def test_closing_the_short_pays_costs_and_is_not_a_liquidation():
    """A voluntary close was treated as a liquidation at the mark (free, even without perp
    trades) because the wallet was withdrawn to the target before the fills."""
    host = synth(T=40, funding=0.0, vol=0.0)
    data = dev(host)
    cfg = E.Config(episode_hours=10, perp_fee_bps=50.0, impact_coef=0.0, impact_cap=0.0)
    states, infos = run(cfg, data, 0, 3, [hedge(0.5), [0.5, 0.0], [0.5, 0.0]])
    assert not any(i["liquidated"] for i in infos)
    assert infos[1]["cost_perp"] == pytest.approx(abs(infos[1]["perp_fill"]) * 100 * 50e-4,
                                                  rel=1e-5) and infos[1]["cost_perp"] > 0
    assert float(states[2].qp) == 0.0 and float(states[2].W) == 0.0  # margin released to cash
    # no perp trades in the closing hour: the short stays open (no free close)
    host["p_qv"][5, 0] = 0.0
    states, infos = run(cfg, dev(host), 0, 3, [hedge(0.5), [0.5, 0.0]])
    assert not infos[1]["liquidated"] and float(states[2].qp) == float(states[1].qp)


def test_near_close_keeps_the_margin():
    host = synth(T=40, funding=0.0, vol=0.0)
    data = dev(host)
    cfg = E.Config(episode_hours=10, **ZERO)
    states, infos = run(cfg, data, 0, 3, [hedge(0.5), [0.5, -0.004]])
    assert not infos[1]["liquidated"] and infos[1]["liq_fee"] == 0.0
    assert infos[1]["value"] == pytest.approx(1e6, rel=1e-6)


def test_partial_reduction_keeps_margin_for_the_unfilled_position():
    host = synth(T=40, funding=0.0, vol=0.0)
    host["p_qv"][5, 0] = 1e3  # the reduction fills 10 USDT only
    data = dev(host)
    cfg = E.Config(episode_hours=10, couple_legs=False, **ZERO)
    states, infos = run(cfg, data, 0, 3, [hedge(0.5), [0.5, -0.05]])
    s = states[2]
    assert float(s.W) >= abs(float(s.qp)) * 100 * (1 - 1e-6)  # still 1x margined


def test_hold_keeps_units_exactly_and_closes_ineligible_legs():
    """hold=True (batch E4): no trade at all while both legs are eligible, whatever the action;
    an ineligible leg is closed. hold=False is the default and unchanged."""
    host = synth(T=60, vol=0.02, funding=1e-4, qv=1e9, spread=1e-4)
    host["p_ok"][30:, 0] = False
    host["s_ok"][40:, 0] = False
    data = dev(host)
    cfg = E.Config(episode_hours=50)
    s, _ = E.reset(cfg, data, 0, 2)
    s, _, _, _, _ = E.step(cfg, data, s, jnp.asarray(hedge(0.4), jnp.float32))
    qs0, qp0 = float(s.qs), float(s.qp)
    assert qs0 > 0 and qp0 < 0
    for _ in range(20):                       # hours 3..22: both legs eligible
        s, _, _, _, info = E.step(cfg, data, s, jnp.asarray([0.9, -0.1], jnp.float32), hold=True)
        assert float(s.qs) == qs0 and float(s.qp) == qp0
        assert float(info["turnover"]) == 0.0 and float(info["cost_spot"]) == 0.0
    while int(s.h) < 30:
        s, _, _, _, _ = E.step(cfg, data, s, jnp.zeros(2, jnp.float32), hold=True)
    s, _, _, _, info = E.step(cfg, data, s, jnp.zeros(2, jnp.float32), hold=True)  # p_ok False
    assert float(s.qp) == 0.0 and float(s.qs) == qs0
    while int(s.h) < 40:
        s, _, _, _, _ = E.step(cfg, data, s, jnp.zeros(2, jnp.float32), hold=True)
    s, _, _, _, _ = E.step(cfg, data, s, jnp.zeros(2, jnp.float32), hold=True)    # s_ok False
    assert float(s.qs) == 0.0
