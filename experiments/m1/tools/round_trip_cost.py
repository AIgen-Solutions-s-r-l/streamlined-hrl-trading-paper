"""Expected cost of one full round trip of the portfolio under the M1 cost model, per scenario.

Used to motivate the minimum relevant effect and the non-inferiority margin of
docs/protocol-m1.md (Section 8). Writes tools/round_trip_cost.txt.

    uv run python tools/round_trip_cost.py

A round trip buys the whole portfolio value V0 and sells it again. One leg costs, per unit of
notional, half spread + fee + impact, impact = c * sigma_t * (notional / volume_{t+1})^0.5
(m1/execution.py). The expectation over (sigma_t, volume_{t+1}) is taken by simulation: random
hours of simulated paths of each scenario (seeded). Two executions of a leg: all at once, and
split into 24 equal hourly child orders (each at 1/24 of the participation).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from m1.config import SCENARIOS, CostConfig, EnvConfig, scenario_arrays, v1_sim_params  # noqa: E402
from m1.features import realized_vol  # noqa: E402
from m1.market import simulate_scenarios  # noqa: E402

N_PATHS = 512
N_BARS = 816
V0 = EnvConfig().initial_capital


def main():
    sim = v1_sim_params()
    scen = {k: jnp.asarray(v) for k, v in scenario_arrays(sim).items()}
    cost = CostConfig()
    lines = [f"V0 = {V0:,.0f}; half spread {cost.half_spread * 1e4:.0f} bps, fee "
             f"{cost.fee * 1e4:.0f} bps, impact {cost.impact_coef} * sigma * participation^"
             f"{cost.impact_exp}; {N_PATHS} paths x hours 96..{N_BARS - 2} per scenario", "",
             "scenario   impact one-shot  round trip one-shot  impact split/24  round trip split/24",
             "           (bps per leg)    (bps of V0)          (bps per leg)    (bps of V0)"]
    rows = []
    for k, sc in enumerate(SCENARIOS):
        ids = jnp.full((N_PATHS,), k)
        paths = simulate_scenarios(jax.random.PRNGKey(100 + k), sim, scen, ids, N_BARS)
        sig = np.asarray(jax.vmap(realized_vol)(paths.close))[:, 96:-1]
        vol_next = np.asarray(paths.volume)[:, 97:]
        one = cost.impact_coef * sig * np.sqrt(V0 / vol_next)
        split = cost.impact_coef * sig * np.sqrt(V0 / 24 / vol_next)
        fixed = cost.half_spread + cost.fee
        rt_one = 2 * (fixed + one.mean())
        rt_split = 2 * (fixed + split.mean())
        rows.append((rt_one, rt_split))
        lines.append(f"{sc.name:10s} {1e4 * one.mean():15.1f}  {1e4 * rt_one:19.1f}  "
                     f"{1e4 * split.mean():15.1f}  {1e4 * rt_split:19.1f}")
    rows = np.array(rows)
    lines += ["", f"mean over scenarios: round trip one-shot {1e4 * rows[:, 0].mean():.1f} bps, "
              f"split over 24 h {1e4 * rows[:, 1].mean():.1f} bps"]
    text = "\n".join(lines) + "\n"
    (HERE / "round_trip_cost.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
