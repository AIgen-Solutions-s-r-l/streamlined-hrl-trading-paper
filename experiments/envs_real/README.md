# `envs_real`: JAX replay environment on the Binance panel

Replays the panel built by `experiments/data/` (hourly features, 5-minute bars) for the M1
experiments (issues #1, #8). Pure JAX: every function maps `(cfg, data, state, action)` to new
values, so it can be `jit`-compiled, `vmap`-ped over environments and `scan`-ned over time.

When this was written, `experiments/m1/README.md` did not exist on `v2`, so the interface below
is defined here. If M1 fixes a different one, an adapter belongs in `experiments/m1/`.

## Quick start

```python
import jax, jax.numpy as jnp
from envs_real import Config, load_host, to_device, episode_starts, reset, step_hour

host, meta = load_host(assets="top60", n_assets=20, eligibility="listed")  # numpy, once
data = to_device(host)                                                      # device, once
cfg = Config(episode_hours=720, lookback=24)
starts = jnp.asarray(episode_starts(meta["n_hours"], cfg.episode_hours, cfg.lookback,
                                    "train", fold=3))
keys = jax.random.split(jax.random.PRNGKey(0), 256)
state, obs = jax.vmap(lambda k: reset(cfg, data, k, starts))(keys)
step = jax.jit(jax.vmap(lambda s, w: step_hour(cfg, data, s, w)))
state, obs, reward, done, info = step(state, jnp.full((256, 20), 0.05))
```

Run from `experiments/data` with `uv run` (the uv project there carries the dependencies); the
package is importable once `experiments/` is on `sys.path` (the tests' `conftest.py` does this).

## Data

`load_host(ddir=None, assets="top60" | "pit20_union" | "all" | [symbols], n_assets=None,
eligibility="listed" | "pit20", pit_k=20)` reads `$HRL_DATA_DIR/panel/dense` and returns numpy
arrays for the chosen columns plus `meta` (`symbols`, `columns`, `features`, `n_hours`, ...).
`to_device` puts them on the device once, as a `ReplayData` named tuple:

| Field | Shape | Meaning |
|---|---|---|
| `feat` | [T, N, F] | causal features (`experiments/data/FEATURES.md`), NaN if unavailable |
| `present_h` | [T, N] | hourly bar observed |
| `eligible` | [T, N] | may be held after the decision at the close of hour h |
| `adv`, `sigma` | [T, N] | as-of 30-day daily quote volume and daily volatility (impact model) |
| `vwap5`, `qv5`, `mark5` | [12T, N] | 5-minute VWAP (NaN if no trade), quote volume, last close in the episode |
| `last5` | [12T, N] | last bar of a listing episode that ends before the panel (forced sale; never observed) |
| `half_spread` | [N] | assumed half spread (2 bps BTC/ETH, 10 bps others; item B) |

`eligible`: inside a listing episode, with known `adv`, `sigma` and price; with `"pit20"` also
in the point-in-time top `pit_k` of the month (`pit_rank`). Assets that become ineligible are
sold at the next decision.

Episodes are sampled only inside a split segment: `episode_starts(n_hours, episode_hours,
lookback, segment, fold)` returns the decision hours whose whole episode (decisions, fills,
final valuation) lies in `fold`'s `train`, `validation` or `test` block, or in `development`.
`warmup`, `unused` and `final_test` raise `PermissionError`.

## Clock and actions

- Decision hour *h*: the strategic action is taken at the close of hourly bar *h*, seeing
  feature rows *h-L+1..h* (`StrategicObs`). Its parent order is executed in the twelve 5-minute
  bars of hour *h+1*; then the next decision is at the close of *h+1*.
- **Strategic action** (`decide`): target weights `w` [N]. Projected to the long-only set of
  item C (`w >= 0`, ineligible assets 0, `sum(w) <= max_gross`, cash `c = 1 - sum(w)`), converted
  to units `q* = w V / P` at the decision mark, parent order `q* - q`.
- **Execution action** (`execute`, once per 5-minute bar): fraction in [0, 1] of each remaining
  parent to send in this bar (`ExecObs` before each bar). `twap_fracs` gives equal slices.
- `step_hour(cfg, data, state, w, fracs=None)` = `decide` + 12 × `execute` (scan) +
  `finish_hour`; `fracs` is [12, N], TWAP when `None`. Returns
  `(state, StrategicObs, reward, done, info)`; reward = log(V_{h+1} / V_h), net of all costs.
- `step_hour_autoreset` resets finished environments to a new random start.
- For a learned execution agent, call `decide`, then `exec_obs` / `execute` per bar, then
  `finish_hour` and `strategic_obs`.

## Costs (`Config`; all values are assumptions until calibrated before the freeze)

| Parameter | Default | Source |
|---|---|---|
| `fee_bps` | 10 | item B proposal (taker fee, assumed) |
| half spread | 2 / 10 bps | item B proposal (assumed), per asset in `data.py` |
| `impact_coef`, `impact_exp` | 1, 0.5 | item B: `c * sigma_d * sqrt(Q / ADV)`; paper Sec. 9 alternative 0.1, 0.6 |
| `impact_cap` | 0.10 | upper bound per unit notional, also used when `sigma`/`ADV` are unknown |
| `participation` | 0.01 | item B: at most 1% of each bar's quote volume (partial fills) |
| `cost_scale` | 1 | sensitivity 0.5 / 1 / 2 (item B) |
| `exec_delay_5m` | 0 | latency in 5-minute bars (item B: one and two bars) |
| `max_gross` | 1 | item C `L_max`; leverage would need a financing cost, not modelled |
| `initial_value` | 1e6 USDT | impact depends on size |
| `delist_haircut` | 0 | extra loss on forced sales at delisting |

Impact is charged on the hour's parent order as a metaorder: executed notional *Q* costs
`c * sigma_d * (Q/ADV)^gamma * Q` in total, charged incrementally per child, so splitting within
an hour does not reduce it; splitting across hours does (a limitation, `docs/decisions/DATA.md`).
Replayed prices do not react to our trades. Every fill is at most `participation` of the bar's
volume; the unfilled remainder stays in the parent until the next decision, which replaces it by
`target - holdings`. At the last bar of a listing episode that ends (delisting) the position is
sold at that bar, ignoring the participation cap.

`info` per hour: `value`, `drawdown`, `turnover`, `fee`, `spread`, `impact`, `haircut`,
`traded_notional`, `shortfall` (implementation shortfall against the decision price, costs
included, USDT), `unfilled_notional`, `forced_sales`.

## Tests and throughput

    cd experiments/data && uv run pytest ../envs_real/tests -q
    cd experiments/data && uv run python ../envs_real/bench.py

`tests/test_env.py` runs on synthetic arrays (no data needed): window gather, no future in the
observation, zero-cost mark-to-market against a numpy recomputation, cash identity with costs,
participation cap, no fill without trades and with latency, impact independent of the split,
forced sale at delisting, projection, vmap = loop, auto-reset, episodes inside segments.
`tests/test_real_panel.py` runs on the real panel when it is present. CPU throughput:
`docs/envs-real-sizing.md`.
