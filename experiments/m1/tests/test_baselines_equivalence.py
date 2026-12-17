"""The JAX v1 rules reproduce the original strategies (AlphaPulse @ 7e29554d) on the same path.

With the cost model switched off (cost multiplier 0), filling at close_t and marking at
close_{t+1} gives the same portfolio values as v1's fill-and-mark at close_t, so the original
strategy objects (their own generate_signal and execute_trade) can be run on the same path and
compared. The random strategy is excluded (different random generators). On every path the final
value must agree within a relative 1e-4 (float32 in JAX, float64 in pandas) and the number of
trades within one.
"""
from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from m1 import arms as A, baselines as BL, market as M
from m1.config import CostConfig, EltraConfig, EnvConfig, PPOConfig, scenario_arrays, v1_sim_params

REF = Path(__file__).resolve().parents[1] / "reference" / "alphapulse_baselines_7e29554d.py"
V0 = 100_000.0


def _orig():
    spec = importlib.util.spec_from_file_location("ap_baselines", REF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rules_match_original():
    orig = _orig()
    sim = v1_sim_params()
    scen = {k: jnp.asarray(v) for k, v in scenario_arrays(sim).items()}
    env = EnvConfig(horizon=168, initial_capital=V0)
    s = A.Setup(sim, scen, env, CostConfig(cost_multiplier=0.0), PPOConfig(), EltraConfig())
    n = 12
    ids = jnp.arange(n) % 5
    key = jax.random.PRNGKey(4)
    paths = M.simulate_scenarios(key, sim, scen, ids, M.n_bars(env))
    norm = M.Normalizer(jnp.zeros(50), jnp.ones(50))
    makers = {
        "buy_and_hold": lambda: orig.BuyAndHoldStrategy(V0),
        "ma_5_20": lambda: orig.MovingAverageCrossoverStrategy(V0, 5, 20),
        "ma_10_50": lambda: orig.MovingAverageCrossoverStrategy(V0, 10, 50),
        "mean_reversion_z2": lambda: orig.MeanReversionStrategy(V0, 20, 2.0),
        "momentum_12h": lambda: orig.MomentumStrategy(V0, 12, 0.02),
    }
    for rule, make in makers.items():
        hi, _ = jax.jit(BL.make_eval(rule, s))(key, ids, norm, jax.random.PRNGKey(0))
        mine = np.asarray(hi.value[:, -1], np.float64)
        trades_mine = np.asarray(hi.new_order).sum(1)
        ok = 0
        for i in range(n):
            close = np.asarray(paths.close[i], np.float64)
            df = pd.DataFrame({"close": close})
            st = make()
            for t in range(env.warmup, len(df)):  # v1 run_backtest loop, started at the warm-up
                sig = st.generate_signal(df.iloc[: t + 1], t)
                st.execute_trade(sig, df.iloc[t]["close"], pd.Timestamp(0))
            ref = st.trades[-1].portfolio_value
            trades_ref = sum(1 for tr in st.trades if tr.action != "hold")
            if abs(mine[i] / ref - 1) < 1e-4 and abs(trades_mine[i] - trades_ref) <= 1:
                ok += 1
        assert ok == n, f"{rule}: {ok}/{n} paths match the original"
