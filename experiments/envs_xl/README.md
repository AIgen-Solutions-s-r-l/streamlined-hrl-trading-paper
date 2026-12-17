# XL environments (exploratory, part of issue #1)

Large simulated environments for the exploratory experiments in [`docs/protocol-xl.md`](../../docs/protocol-xl.md):
a multi-asset market whose assets share the M2 regime process, an intrahour execution layer with a
fixed-shape limit-order-book-lite, and stress/shift scenarios. Pure JAX: every function is pure,
`jit`- and `vmap`-able, with fixed array shapes.

**Status: exploratory.** Nothing in the paper rests on these environments. Every parameter that is
not the M2 regime process is an illustrative simulator setting, **not calibrated to market data**
(see `docs/decisions/XL.md`).

```bash
cd experiments/envs_xl
uv sync
uv run pytest                      # 65 tests, about 2.5 minutes on CPU
uv run python bench/throughput.py  # CPU throughput, writes bench/results/cpu.json
```

## Interface

### M1's interface (`envs_xl.m1_interface`)

`experiments/m1/README.md` reached `origin/v2` during this work (992c346). XL implements its environment
interface, the three contracts through which M1 builds environments:

| M1 contract | XL implementation |
|---|---|
| market data: `simulate_path(key, sim, n_steps) -> Path(open, high, low, close, volume, regime, jump)`, `simulate_batch(key, sim, n_paths, n_steps)`; exogenous prices, one episode generated at reset | same names and `Path` fields; `sim = XLSim(cfg, params)`; arrays `[n_steps, N]` (regime `[n_steps]`); `asset_major(path)` gives `[N, n_steps]`, so M1's per-environment functions (`compute_features`, `realized_vol`, `apply_condition`, `eltra_outputs`) run with one asset per environment. M1's `make_episodes` calls M1's own simulator, so it needs an XL counterpart (part of extending M1's arms to N assets). Its warm-up must be at least `FEATURE_LOOKBACK + T − 1` (see `docs/protocol-xl.md`). `close` = the fundamental path `XLEnv` generates from the same keys; `open_t = close_{t-1}`; `high`/`low` = extremes of the 5-minute bridge; `volume` notional per bar |
| timing: decide at close t, fill at open t+1 = close_t, mark at close t+1 | `XLEnv` hourly mode: trade at P_f(t) plus costs, mark at P_f(t+1) |
| per-hour output `HourInfo` and `m1/metrics.py` definitions | `HourInfo` with M1's field names (per-asset fields are `[N]`), `hour_info(info, obs, v_before, target_w, units, decisions)`, `episode_metrics` (M1's definitions; tracking gap and mean weight generalised to N assets) |

Tested against M1's own code in the tree (`tests/test_m1_interface.py`): field names equal M1's;
M1's `compute_features`, `realized_vol` and `apply_condition` run on XL paths; preset `s` closes have
the law of M1's simulator port (KS, 3,000 paths, 24 and 168 h); `episode_metrics` equals M1's
`metrics.episode_metrics` on every portfolio-level metric.

M1's single-asset `execution.hour_step` (temporary power-law impact) is **not** reimplemented. XL's
execution model is `XLEnv.step`/`step_hour` below. M1's arms need multi-asset policy heads to use XL in
any case.

### Step API (multi-asset execution)

```python
import jax
from envs_xl import XLEnv, Action, make_config, default_params, with_scenario, twap_executor

cfg = make_config("m", execution=True)          # static: shapes, mode, episode length
env = XLEnv(cfg)
params = default_params(cfg)                    # pytree of arrays (vmap-able)
params = with_scenario(params, "liquidity_drought")

state, obs = env.reset(key, params)
state, obs, reward, done, info = env.step(state, action, key, params)     # one hour or one slice
state, obs, reward, done, info = env.step_hour(state, target_w, key, params, twap_executor)
state, obs, reward, done, info = env.step_auto(state, action, key, params) # resets when done
```

| Object | Kind | Content |
|---|---|---|
| `EnvConfig` | frozen dataclass, static | `n_assets`, `n_factors`, `execution`, `n_sub` (12 = 5 min), `episode_hours` (720), `obs_window` (W), `init_regime` (`"sideways"` as in the M2 code, or `"stationary"`) |
| `EnvParams` | NamedTuple of arrays | everything numeric, including the scenario switches, so one compiled step serves all scenarios and `vmap` can run a different scenario per lane |
| `Action` | NamedTuple | `target_w` (N) target weights of portfolio value, net, cash = 1 − Σw, gross capped at `max_gross`; `aggr` (N) ∈ [0,1] share of the remaining parent order sent as a market order; `passive` (N) ∈ [0,1] share of what remains rested at the touch |
| `Obs` | NamedTuple | `ret` (W×N) hourly mid log-returns, `sub_ret` (N), `weights` (N), `cash_w`, `half_spread` (N, last observed), `volume` (N, last slice / expectation), `remaining` (N, as a weight), `sub_frac`, `t_frac` |
| `Info` | NamedTuple | latent `regime` (ELTRA label; **never in `obs`**), `value`, `gross`, fills, cap, slice volume, parent/remaining, cost components, implementation shortfall at the hour end, turnover |

Modes:

- `execution=False`: one `step` = one hour. The target is traded at the start of the hour as one
  market slice (half spread, temporary and permanent impact, participation cap of the hourly volume),
  then the market moves to the end of the hour. `aggr`/`passive` are ignored.
- `execution=True`: one `step` = one 5-minute slice. At slice 0 `target_w` fixes the hour's parent order
  (target units − position); at each slice `aggr`/`passive` act on what remains. The unfilled remainder
  is dropped at the end of the hour and reported as opportunity cost. This is the SPA/EOA split:
  the hourly policy writes `target_w`, the execution policy writes `aggr`/`passive`.
- `step_hour` runs a whole hour with an executor function `(obs, j, n_sub) -> (aggr, passive)` in a
  nested `lax.scan`. With `vmap` this is the efficient path (hour-start work once per hour, not under a
  select at every slice). The executor sees what it would see through 12 calls of `step`: the
  pre-hour observation at slice 0, then the observation after each slice (tested: identical results).
  Scripted executors: `twap_executor`, `immediate_executor`, `passive_first_executor`.

The base `step` does not auto-reset; `step_auto` does (both branches are evaluated under `vmap`).
An episode ends after `episode_hours` hours, or at the first step (slice, with execution on) where the
value falls below `ruin_frac × v0`; `step_hour` finishes the hour and then reports `done`.

## Model

### Regime (M2, unchanged)

One regime chain `R_t` per environment, shared by all assets: the five states of M2 (bull, bear,
sideways, high-vol, low-vol), one draw per hour from row `R_{t-1}` of the 5×5 one-step matrix `P` of
`docs/m2-regimes.md`. Start in sideways (the M2 code default) or from the stationary law.

### Prices

Per asset `a`, log fundamental `x_a = log(P_f / p0)`, per hour with regime `i = R_t`:

```
x_a' = x_a + ξ_a + [μ(i) − κ(i)(x_a + ξ_a)] dt + m_a σ(i) √dt g_a
g_a  = √ρ(i) · L_i[a]·z + √(1−ρ(i)) · ε_a        z ~ N(0, I_K), ε ~ N(0, I_N), ‖L_i[a]‖ = 1
```

so every `g_a` is N(0, 1) and the factors only set the correlations, `corr(g_a, g_b) = ρ(i) L_i[a]·L_i[b]`.
`μ, σ, κ, λ, μ_J, σ_J` are the M2 values; `m_a` is a per-asset volatility multiplier (all 1 in preset `s`).
`L_i` is built from a market factor and `K−1` sector factors with regime-dependent factor vols;
`ρ(i)` (factor share of variance) is higher in bear and high-vol.

Jumps: per hour, a common Bernoulli with probability `1 − exp(−c(i) λ(i) dt)` and an idiosyncratic one per
asset with `1 − exp(−(1−c(i)) λ(i) dt)`. An asset jumps if either fires (at most one jump per hour, as in
M2), size `m_a (μ_J(i) + σ_J(i) e_a)`, and for a common jump `e_a = √ρ_J z_c + √(1−ρ_J) ε'_a`, so common
jumps are correlated across assets (crash jumps in bear/high-vol, where `c(i) = 0.5`). Per asset,
P(jump) = `1 − exp(−λ dt)` and the jump size is N(μ_J, σ_J²): the marginal law of each asset is exactly
the M2 discretization when `m_a = 1`. This is what `tests/test_reduction_m2.py` checks against an
independent NumPy transcription.

The agent never changes `x`. Its own permanent impact is a separate displacement `d_a` (fraction of the
fundamental): mid = `P_f (1 + d)`. Only preset `s` has M2 marginals; in `m` and `l` the multipliers
`m_a` ∈ [0.7, 1.5] make a heterogeneous cross-section on purpose.

### Intrahour path

With execution on, the hour's endpoint `x'` is drawn exactly as above (same random keys as the hourly
mode, so the hourly path is identical in both modes given the keys; tested), then filled in with a
Brownian bridge over the 12 slices, with the same factor structure, and the hour's jump placed at a
random slice. The plan for the hour is stored in the state; the observation only ever contains realised
prices (see "Leakage" below).

### Execution (LOB-lite, fixed shape)

Per asset and hour, a liquidity level `ℓ = volume_regime(i) × lognormal(sd 0.25)` and a half spread
`hs = half_spread_a × spread_regime(i) × lognormal(sd 0.25)`. Per slice, the volume is
`vol = E[vol] × lognormal(sd 0.5)` with `E[vol] = ADV/24/12 × ℓ`, and the touch depth is
`depth_ratio × E[vol]`. Expected volume, depth and temporary impact all go through `ℓ`, so what the
agent can learn from fills and prices about the regime is as noisy as `ℓ` and `hs` themselves.
Observed volume is normalised by the regime-free baseline `ADV/24/12`.

- Market order `q` (signed, capped at `participation × vol`) executes at
  `P_f (1 + d + sgn(q) hs + (k̂ + ê) q)`, then `d ← d + k̂ q`, with `k̂ = kappa_perm / ADV` and
  `ê = eta / E[vol]`. This is the convention of item M3 (paper eq. (80)): each order pays the permanent
  impact of all orders up to and including itself, plus linear temporary impact. With a frozen price
  and no spread a schedule costs `κ_p X0²/2 + (η + κ_p/2) Σ q_t²` with `κ_p = P k̂`, `η = P ê`
  (tested, including that the uniform schedule beats a front-loaded one at φ = 0).
  Because `ê` is normalised by the *expected slice* volume, TWAP over 12 slices costs the same
  temporary impact as one hourly slice (tested).
- Passive order (signed, resting at the touch): on (re)posting a larger size it joins the back of the
  queue (`queue = depth`); reducing keeps priority. The flow on its side is `vol × φ`, with
  `φ = sigmoid(∓ flow_adverse × slice return / slice sd)`: sell flow hits the bid more when the price
  falls (adverse selection). The slice sd uses a regime-free volatility `flow_vol_ref` (0.5),
  so fill rates do not reveal σ(R). Fill = `min(resting, max(flow − queue, 0), cap − |market fill|)`: partial
  fills; the queue then shrinks by the flow and by cancellations (`queue_cancel`). Fills at the touch
  plus its own permanent impact, `P_f (1 + d ∓ hs + k̂ q)`, no temporary impact, and moves `d` by `k̂ q`.
  Every fill pays its own permanent impact, so at a frozen price with zero spread no sequence of trades
  ends above its start (tested, with a mutation control).
- Gross exposure: fills that raise |position| are scaled by one factor so that gross ≤ `max_gross` ×
  pre-trade value (fixed-shape, closed form). Trades never push the book past the cap; price moves and
  the step's own costs can (no forced deleveraging).
- Participation limit: `|market| + |passive| ≤ participation × vol` per slice (tested).
- Costs reported per step: `spread_paid`, `temp_impact`, `perm_own` (k̂ q² P_f), `fees` (taker/maker, 0 by
  default) and `spread_captured` are each ≥ 0; `perm_carry` (earlier own impact in the price) is signed.
  The change in value at fixed `P_f` equals `−(spread_paid + temp_impact + perm_own + perm_carry + fees −
  spread_captured)` (tested). Implementation shortfall vs the arrival mid and the opportunity cost of the
  unfilled remainder are reported at the hour end.

### Portfolio and reward

Cash and positions in units, each stored as a float32 (hi, lo) pair with compensated summation;
value `V = cash + Σ pos · P_f` (marked at the fundamental, not at the impacted mid: see
`docs/decisions/XL.md`). Reward = `log1p(ΔV / V_before)` per step, with `ΔV` computed from the exact trade costs and
`pos · P_f · expm1(Δx)`, so rounding of large balances neither creates nor hides reward (per slice with execution on; the slice rewards of an hour sum to the hourly log return).
Targets: `w · V / P_f − pos`, the same price as `obs.weights`, so submitting `obs.weights` trades
nothing; `Σ|w| ≤ max_gross` (1 by default).

### Stress and shift scenarios

All off by default; select with `with_scenario(params, name, **overrides)` (exclusive: it sets all four
switches, so `"base"` turns everything off). Onsets are drawn uniformly at reset in `*_start = [lo, hi)`
hours, by default `[min(24, H/4), max(H/2, lo + 1))`, so they fall inside any episode and the agent
cannot time them.

| Scenario | Effect while active |
|---|---|
| `crash` | onset: common log-jump `m_a (crash_jump + crash_jump_sd ε)` (−15 % ± 3 %); for `crash_len` (48 h): regime forced to bear, jump intensity × `crash_lam_mult` (5), common share `crash_common` (0.9) |
| `vol_shift` | from the onset to the episode end: σ × 2, λ × 2, and `P` replaced by a chain with the same exit law and 10× mean holding times; outside the training distribution in level and persistence |
| `liquidity_drought` | for `drought_len` (72 h): half spread × k, touch depth / k, temporary impact × k (k = 5); volume unchanged |
| `corr_breakdown` | for `corr_len` (72 h): loadings replaced by a set where half the assets flip their market loading and sectors are reassigned, ρ = 0.6; marginal volatilities unchanged |
| `all` | all four |

### Presets

| Preset | Assets | Factors | Vol multipliers | ADV (notional) | Half spread |
|---|---:|---:|---|---|---|
| `s` | 4 | 2 | all 1 (M2 marginals) | 1e9 each | 1 bp × regime |
| `m` | 20 | 3 | 0.7–1.5 | 1e9 … 2.5e7 (geometric) | 1 bp × √(ADV_max/ADV), ≤ 25 bp |
| `l` | 100 | 5 | 0.7–1.5 | 1e9 … 5e6 | same rule |

Initial value 1e7 (the paper's $10M example), prices 100, `eta = 0.01`, `kappa_perm = 0.1`,
participation 10 %, depth 0.2 × expected slice volume. All illustrative.

## Leakage and look-ahead

- The state holds the current hour's planned fundamental path, volumes and flows (fixed shapes need
  them pre-drawn). `Obs` is built only from realised quantities: the window of past hourly returns,
  the last slice return, positions, the last observed spread and volume. Nothing in `Obs` depends on
  the not-yet-realised part of the plan.
- The regime is latent: it is in `Info` (as the training label for ELTRA's regime head) and never in `Obs`.
- Stress onsets are random within a range, drawn at reset; they are in the state, not in `Obs`.

## Tests

| File | What |
|---|---|
| `test_invariants.py` | cash/value accounting identity (float64 from the hi/lo pairs), reward = log value change, positions change only by fills, per-hour quantity conservation (fills + remainder = parent), no overshoot or sign reversal, non-negative cost components, fills ≤ participation × volume (and the cap binds), trades never raise gross above the cap; random actions, all scenarios on, presets s and m, both modes; the rebalance case found in review (1.36× without the check) |
| `test_m1_interface.py` | `Path`/`HourInfo` field names equal M1's; `close`/`regime`/`jump` equal an `XLEnv` rollout with the same keys; bar consistency (open = previous close, high/low bracket open and close); M1's features, realised volatility and scenario transform run on XL paths; preset `s` closes vs M1's simulator port (KS); `hour_info` (notional, capped target, shortfall from an earlier issuing price) and `episode_metrics` = M1's `metrics.episode_metrics` |
| `test_execution.py` | M3 Almgren–Chriss convention (exact cost of a schedule, reduced form, uniform < front-loaded), TWAP = one hourly slice, identical hourly fundamental path in both modes, queue position and partial fills, adverse-selection direction, no gain from rounding tiny trades, no round-trip arbitrage with passive orders, holding `obs.weights` trades nothing, `step_hour` = 12 × `step` with an observation-dependent executor, intrahour ruin ends the episode, rewards keep cent-sized costs, execution mechanics reveal the regime only through the noisy liquidity level |
| `test_regimes.py` | occupancy vs stationary law of `P`, transition-matrix MLE vs `P`, durations: mean and geometric law (χ²), in both modes; regime constant within an hour |
| `test_reduction_m2.py` | preset `s`, execution off, 4,000 paths × 168 h vs an independent NumPy transcription of M2 with its own copy of the constants: env constants equal the transcription; KS on levels at 1/6/24/72/168 h and on increments, jump-tail frequency (moves beyond 4 regime sds), regime occupancy by hour vs `e_sideways Pᵏ`; assets are coupled (corr > 0.1) |
| `test_determinism_and_stress.py` | same key ⇒ bit-identical trajectories, different key ⇒ different; vmap = per-env loop; crash, vol shift and correlation breakdown have their effect in their window, drought exactly k inside and 1 outside; one compiled step with a different scenario per lane; scenario selection exclusive; onsets inside short episodes; spread noise; float64 actions under x64 |

Negative controls (`bench/reduction_power.py`, output `bench/results/reduction_power.txt`, run once,
not part of the suite). With the test's seeds and sizes:

- σ × 1.1 fails the reduction test: min KS p 5.1e-4 on levels, jump-tail z 4.3–5.8.
- Removing jumps fails it: z ≈ −19.
- κ = 0 passes. Over 168 hours the mean-reversion term is below the test's resolution.

Mutations of `env.py`, applied in memory:

- Without the gross check, the review's rebalance reaches 1.389× (1.000× with it).
- With passive fills at the pre-impact touch, frozen-market round trips gain about 207,000 currency
  units. With the correct code they lose 2,411.

## Limitations

- No calibration: spreads, impact, volumes, factor shares, stress sizes are illustrative.
- Volume is lognormal per slice, with no intraday seasonality, no autocorrelation and no dependence
  on returns; the side flow depends on the slice return only through `flow_adverse`.
- The book has one level (the touch); no deeper levels, no hidden liquidity, no cancel/replace latency.
- At most one jump per asset and hour (as in M2); all of the hour's jumps fall in the same slice.
- Permanent impact never decays and is not subject to the mean reversion of the fundamental.
- `float32` throughout; cash and positions use compensated sums; the accounting identities hold to
  1e-6 of portfolio value per step in the tests.
