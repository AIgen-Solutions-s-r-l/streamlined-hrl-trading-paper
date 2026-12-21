# `envs_real`: JAX replay environment on the Binance panel

Replays the panel built by `experiments/data/` (hourly features, 5-minute bars) for the M1
experiments (issues #1, #8). Pure JAX: every function maps `(cfg, data, state, action)` to new
values, so it can be `jit`-compiled, `vmap`-ped over environments and `scan`-ned over time.

Two interfaces:

- **M1's** (`experiments/m1/README.md`): single-asset hourly `Episodes` for `m1.market.make_episodes`,
  provided by `m1_episodes.py` from the real panel (section "M1 interface" below). This is the one
  the M1 code consumes.
- **Native**: N assets, hourly strategic decisions and 5-minute execution (`env.py`), for the
  multi-asset portfolio and execution levels that M1's single-asset episodes do not cover.

## Quick start

```python
import jax, jax.numpy as jnp
from envs_real import Config, load_host, to_device, episode_starts, reset, step_hour

host, meta = load_host()            # all monthly top-20 members, point-in-time eligibility
data = to_device(host)              # device, once
n = len(meta["columns"])
cfg = Config(episode_hours=720, lookback=24)
starts = jnp.asarray(episode_starts(meta["n_hours"], cfg.episode_hours, cfg.lookback,
                                    "train", fold=3))
keys = jax.random.split(jax.random.PRNGKey(0), 256)
state, obs = jax.vmap(lambda k: reset(cfg, data, k, starts))(keys)
step = jax.jit(jax.vmap(lambda s, w: step_hour(cfg, data, s, w)))
state, obs, reward, done, info = step(state, obs.eligible / 20.0)   # equal weight, eligible
```

Run from `experiments/data` with `uv run` (the uv project there carries the dependencies); the
package is importable once `experiments/` is on `sys.path` (the tests' `conftest.py` does this).

## Data

`load_host(ddir=None, assets="pit20_dev" | "pit20_union" | "all" | [symbols], n_assets=None,
eligibility="pit20" | "listed", pit_k=20, allow_partial=False, with_5m=True, end_hour=None)` reads
`$HRL_DATA_DIR/panel/dense` and returns numpy arrays for the chosen columns plus `meta`
(`symbols`, `columns`, `features`, `n_hours`, ...).

**Development cut** (`docs/hrl-search.md`, section 8.3, item 9; `docs/decisions/DATA.md`,
2026-12-21). Rows at or after 2026-07-01 00:00 UTC (`dev_end_hour()`, the first hour of `unused`)
are never read from disk: every read goes through `read_rows(panel, name, pairs)`, which needs a
panel opened by `open_panel` and slices the memory-mapped file before copying, and `end_hour` can
only stop earlier. Rows from 2018-01-01 are read (the warm-up
year is feature look-back). `open_panel` checks the panel's schema from its headers and
recomputes the metadata from the rows read: `symbols` and `pit_top20_union` are the monthly top-20
members before the end, and only fields that do not depend on later rows pass (`DEV_META_KEYS`).
`dev_copy.py` writes a **development-only copy** (only the arrays the replay reads, rows before
the cut, those pairs, a manifest with SHA-256 checksums; 2.49 GiB); `load_host` on the copy and
the cut loader on the full panel return byte-identical arrays (tested). GPU pods receive the copy
in a fresh directory, with `HRL_DATA_DIR` pointing at it and `HRL_DEV_ONLY=1`, which refuses a
panel that is not such a copy.

**Research default:** `assets="pit20_dev"` (159 columns: every pair that is in a monthly
point-in-time top 20 before the cut; `"all"` is the same list) with `eligibility="pit20"`
(tradable only in the months it is a member; at most 20 at a time). `"pit20_union"` is the union
as built (on the full panel 165 columns, 6 of them members only from 2026-07 on, never known before
the cut), with the file's fingerprints in `meta`; it is kept because the published E1 run asks for
it and reproduces with it, and on a development-only copy it is the 159-pair list. `"top60"` is
not available. With `"pit20"`, columns that leave out a monthly member raise unless
`allow_partial=True`. Duplicate symbols raise.
`to_device` puts them on the device once, as a `ReplayData` named tuple:

| Field | Shape | Meaning |
|---|---|---|
| `feat` | [T, N, F] | causal features (`experiments/data/FEATURES.md`), NaN if unavailable |
| `present_h` | [T, N] | hourly bar observed |
| `eligible` | [T, N] | may be held after the decision at the close of hour h |
| `known` | [T, N] | asset known at h (ever a monthly member, or ever listed with `"listed"`); observations hide the others |
| `adv`, `sigma` | [T, N] | as-of 30-day daily quote volume and daily volatility (impact model) |
| `vwap5`, `qv5`, `mark5` | [12T, N] | 5-minute VWAP (NaN if no trade), quote volume, last close in the episode |
| `exit5` | [12T, N] | first bar after a listing episode ended (7 days without bars): holdings are written off |
| `half_spread` | [N] | assumed half spread (2 bps BTC/ETH, 10 bps others; item B) |

`eligible`: inside a listing episode, with known `adv`, `sigma` and price; with `"pit20"` also
in the point-in-time top `pit_k` of the month (`pit_rank`). A held asset that becomes ineligible
must be sold: its target is 0 and its execution fraction at least the TWAP pace until the
holding is gone, even if it becomes eligible again meanwhile. Listing episodes are causal (more
than 168 missing hours end one; `experiments/data/FEATURES.md`). The column set (every pair
that is ever a monthly member) is chosen with hindsight, so observations zero the features, and
clear `present`, of columns not yet `known` at the decision.

Episodes are sampled only inside a split segment: `episode_starts(n_hours, episode_hours,
lookback, segment, fold)` returns the decision hours whose whole episode (decisions, fills,
final valuation) lies in `fold`'s `train`, `validation` or `test` block, or in `development`.
`warmup`, `unused` and `final_test` raise `PermissionError`; their rows are not loaded anyway.

## Clock and actions

- Decision hour *h*: the strategic action is taken at the close of hourly bar *h*, seeing
  feature rows *h-L+1..h* (`StrategicObs`). Its parent order is executed in the twelve 5-minute
  bars of hour *h+1*; then the next decision is at the close of *h+1*.
- **Strategic action** (`decide`): target weights `w` [N]. Projected to the long-only set of
  item C (`w >= 0`, ineligible assets 0, `sum(w) <= max_gross`, cash `c = 1 - sum(w)`), converted
  to units `q* = w V / P` at the decision mark, parent order `q* - q`.
- **Execution action** (`execute`, once per 5-minute bar): fraction in [0, 1] of each remaining
  parent to send in this bar (`ExecObs` before each bar). `twap_fracs` gives equal slices.
  Within a bar, sales execute first (proceeds at the bar's VWAP, costs paid); buys are then
  scaled so that gross exposure after the bar is at most `max_gross` x value after the bar, at
  the bar's prices, with the marginal cost bounded by fee + half spread + (1 + gamma) x
  `impact_cap` (a proven bound of the impact function). The cap holds on fills, not only on
  targets. `execute` is a no-op after the 12th bar; `finish_hour` first executes any bar not
  yet executed with zero actions, so no compulsory exit or write-off can be skipped.
- `step_hour(cfg, data, state, w, fracs=None)` = `decide` + 12 × `execute` (scan) +
  `finish_hour`; `fracs` must be [12, N], TWAP when `None`. Returns
  `(state, StrategicObs, reward, done, info)`; reward = log(V_{h+1} / V_h), net of all costs.
  `done` at the episode end or when V <= `min_value_frac` x initial value (reward stays finite).
- `reset(cfg, data, key, starts)` draws from `episode_starts` (jit/vmap-able).
  `reset_at(cfg, data, h0)` is host-side only (a traced `h0` raises): it checks history, length
  and that the episode touches no forbidden segment (`check_segments=False` for synthetic
  tests).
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
| `delist_haircut` | 0 | loss fraction when a position is written off at delisting (sensitivity: 0.5, 1) |
| `min_value_frac` | 0.01 | episode ends below this fraction of the initial value |

Impact is charged on the hour's parent order as a metaorder: executed notional *Q* costs
`I(Q) = min(c * sigma_d * (Q/ADV)^gamma, impact_cap) * Q` in total, charged as
`I(Q_after) - I(Q_before)` per child, so splitting within an hour does not change it, with or
without the cap; splitting across hours does lower it (a limitation, `docs/decisions/DATA.md`).
Replayed prices do not react to our trades. Every fill is at most `participation` of the bar's
volume; the unfilled remainder stays in the parent until the next decision, which replaces it by
`target - holdings`. When a pair stops trading nothing can be sold; positions are marked at the
last price. If no bar comes for 7 days the listing episode ends and the position is written off
at the last price x (1 - `delist_haircut`), with no fee, spread or impact. An outage and a
delisting are indistinguishable until then (no future information).

`info` per hour (USDT unless stated): `value`, `drawdown`, `turnover` (fraction of value),
`fee`, `spread`, `impact`, `traded_notional`, `writeoffs` (count), `writeoff_loss`,
`shortfall_exec` (fills against the decision price, costs included), `shortfall_opportunity`
(unfilled parent x (end-of-hour mark - decision price), plus `shortfall_cancelled`: parents
cancelled at a write-off x (recovery price - decision price)), `shortfall_total`,
`unfilled_notional`, `bankrupt`. Positive shortfall is a cost, for buys and sells.

## Tests and throughput

    cd experiments/data && uv run pytest ../envs_real/tests -q
    cd experiments/data && uv run python ../envs_real/bench.py

`tests/test_env.py` runs on synthetic arrays (no data needed): window gather, no future in the
observation, zero-cost mark-to-market against a numpy recomputation, cash identity with costs,
participation cap, no fill without trades and with latency, impact independent of the split
(cap inactive and binding), write-off when an episode ends, no stranded units after a last-bar
buy and a relisted ticker, gross cap on actual fills, compulsory exit, opportunity shortfall,
bankruptcy, invalid starts/shapes/duplicates, projection, vmap = loop, auto-reset, episodes
inside segments; and the second review's triggers: rotation with sale costs and a falling VWAP,
impact above the cap within the buy budget, episode transition with a parent but no holdings,
compulsory exit across re-eligibility, small positive equity, skipped bars before
`finish_hour`, hidden unknown assets, x64 mode. `tests/test_real_panel.py` runs on the real
panel when it is present (Terra collapse and write-off, the last-bar exploit on LUNA,
participation on real bars, segment sampling). `tests/test_m1_episodes.py` covers the M1
adapter. CPU throughput: `docs/envs-real-sizing.md`.

## M1 interface (`m1_episodes.py`)

```python
import dataclasses, functools, jax, jax.numpy as jnp
from envs_real import m1_episodes as R          # puts experiments/m1 on sys.path
from m1.config import EnvConfig, EltraConfig

env = EnvConfig()                               # horizon 720, warm-up 96
src, summary = R.make_source(env, "train", fold=3)   # once per split block, device arrays
ep = R.make_episodes(key, n_envs, scenario_ids, None, None, env, EltraConfig(), norm, eltra,
                     need_feats=True, source=src)    # -> m1.market.Episodes
real = functools.partial(R.make_episodes, source=src)   # drop-in for m1.market.make_episodes
bank_src, _ = R.make_source(dataclasses.replace(env, horizon=env.horizon + 24), "train", fold=3)
bank = R.make_eltra_bank(key, 256, bank_src, env, EltraConfig(n_regimes=6))
```

Same arguments and the same `Episodes` as `m1.market.make_episodes` (`sim` and `scen` are
ignored): one asset per environment, hourly, step *k* = bar warm-up + *k*, observables from bars
<= *t*, `close_next` / `volume_next` for M1's `execution.hour_step` (fill at `close_t`, mark at
`close_{t+1}`). Volume is the hourly quote volume (M1 reads volume as notional).

- A window (asset, first bar) is admissible if the asset is eligible (monthly point-in-time top
  20 by default) at the first decision bar, the warm-up lies in the same listing episode, and the
  whole window lies in the split block. Nothing after the first decision admits or rejects a
  window, so windows running into a delisting are kept.
- In a gap (outage, or after a pair stops trading) the path holds the last close with high =
  low = close and observable volume 0; trades then use the last positive volume in the impact
  model (optimistic: the exchange allows none). When the listing episode ends (more than 168
  missing hours) the held price drops by `delist_haircut` (default 0) to the end of the window,
  even if the ticker is relisted.
- `scenario_ids[i]` selects a stratum: `"regime"` (default) = the causal trend x volatility class
  0..5 of the asset at the first decision (item B), 6 if undefined; `"none"` = one stratum. An
  empty stratum falls back to all windows (`Episodes.scenario` = -1). `Episodes.regime` holds the
  causal class per bar (-1 undefined): diagnostics only; real data have no latent regime, and
  ELTRA's regime head needs `n_regimes = 6` on these labels.
- To run M1's arms on real data, M1's setup must draw `scenario_ids` in `0..6` and route
  `m1.arms.make_episodes` / `m1.market.make_episodes` to `real`; that wiring, the real-data
  normalizer and the protocol belong to `experiments/m1` and are not done here.

Window counts for M1's default `EnvConfig` (720 hours) are in `make_source`'s summary; e.g. the
fold-0 test block with a 168-hour horizon has 83,254 admissible windows over 31 assets.
