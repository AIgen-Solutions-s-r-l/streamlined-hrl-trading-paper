# Decisions, XL environments and exploratory plan (part of issue #1)

Scope: `experiments/envs_xl/`, `docs/envs-xl-sizing.md`, `docs/protocol-xl.md`. Nothing here
changes the paper or M1's confirmatory protocol.

## 2026-12-17: M1's environment interface for market data and outputs; own step API for execution

`experiments/m1/README.md` was not on `origin/v2` when this work started. It appeared before the pull
request (992c346), so XL implements its environment interface. M1 builds environments from
exogenous market paths (`simulate_path`/`simulate_batch` returning `Path(open, high, low, close,
volume, regime, jump)`), a fixed hourly timing, and the per-hour record `HourInfo` with the metric
definitions of `m1/metrics.py`. `envs_xl.m1_interface` provides all three for the XL market, and the
tests run M1's own feature, scenario and metric code on XL output. M1's `make_episodes` calls M1's own simulator,
so it cannot take XL paths directly. An XL `Episodes` builder belongs with the multi-asset extension
of M1's arms, which needs N-weight policy heads anyway.

M1's single-asset `execution.hour_step` is not reimplemented. M1 assumes temporary impact only,
while XL's point is multi-asset execution with permanent impact, queues and 5-minute slices. That
part keeps the functional step API (`reset(key, params)`, `step(state, action, key, params) ->
(state, obs, reward, done, info)`, plus `step_hour`). Static choices live in a frozen `EnvConfig`
closed over by `XLEnv`, and all numbers in the `EnvParams` pytree, so `vmap` can run a different
scenario per lane.

## 2026-12-17: one shared regime chain, M2's, unchanged

All assets share one regime process: the five-state hourly chain `P` of M2, with M2's per-regime
`μ, σ, κ, λ, μ_J, σ_J`. The task says the regime process is "as fixed by M2"; changing `P` or
adding per-asset regimes would make a second regime model. Start in sideways by default, as in
the M2 code; `init_regime="stationary"` is available.

## 2026-12-17: per-asset marginal law equal to M2 by construction (preset `s`)

The factor model sets only correlations. Each asset's shock is `√ρ L·z + √(1−ρ) ε` with
unit-norm loading rows, so it is N(0, 1) whatever the regime, loadings or factor vols. Jumps are split
into a common and an idiosyncratic Bernoulli with intensities `cλ` and `(1−c)λ`. "Either fires" has
probability `1 − exp(−λ dt)`, as in M2's one-jump-per-hour rule, and the size is N(μ_J, σ_J²) in
both cases. In preset `s` the volatility multipliers are 1, so each asset has exactly M2's law.
The `s` reduction is then an identity that the test checks against a separate implementation,
not an approximation. Presets `m` and `l` scale σ and jump sizes per asset (0.7–1.5) to get a
heterogeneous cross-section. They do **not** have M2 marginals, by design.

## 2026-12-17: the agent's own impact is kept apart from the market path; marking at the fundamental

The exogenous log fundamental `x` never depends on actions. Permanent impact is a separate
displacement `d`, with mid = P_f(1+d). This keeps the market path identical across policies
given the key, which is what paired comparisons need, and keeps M2's mean reversion acting on the
market rather than on the agent's footprint. Value, weights, targets and rewards use P_f. Marking at the
impacted mid would let an agent push the mid with its own buys and book the result as profit on
inventory it holds (`d = k̂ × net position change`).

## 2026-12-17: execution prices follow item M3's convention

The M3 decision keeps eq. (80) as stated: each child order pays the permanent impact of all orders up
to and including itself. Market orders execute at `P_f(1 + d + sgn·hs + (k̂+ê)q)`. Passive fills
execute at the touch plus their own permanent impact, `P_f(1 + d − sgn·hs + k̂q)`. An earlier draft
filled passive orders at the pre-impact touch. Review (Codex, see below) showed that this allowed
profitable round trips at a frozen price. With every fill paying `k̂q` on itself, the permanent-impact
cost of any sequence from a flat start is `P k̂ (cum² + Σq²)/2 ≥ 0`: at a frozen price, with zero
spread and fees, no sequence gains. A passive fill can still earn the half spread, which is market making, not arbitrage. A test checks
this with a mutation control. Temporary impact `ê = eta / E[slice volume]`, so TWAP over 12 slices
costs the same as one hourly slice, and the two modes price the same order alike.

## 2026-12-17: intrahour path is a bridge of the hourly draw

With execution on, the hour's endpoint is drawn with the same keys and formula as the hourly mode,
and the 12 slices are a Brownian bridge (same factor structure) with the hour's jump at a random
slice. The hourly law, and so M2's reduction and all regime statistics, is the same in both modes
(tested bit-for-bit on the end-of-hour fundamental). Drawing slices independently with `dt/12` would
have changed the hourly law (mean reversion, jump probability) between modes.

## 2026-12-17: "non-negative costs" means sign-definite components

A passive fill earns the half spread, so "total cost ≥ 0" is false by design. The env reports
`spread_paid`, `temp_impact`, `perm_own`, `fees`, `spread_captured`, each ≥ 0. It also reports
the signed `perm_carry`: earlier own impact carried in the price, negative when unwinding. The
exact identity (trade value change = −sum) is tested.

## 2026-12-17: unfilled remainder dropped at the hour end

A parent order lives one hour. The unfilled part is dropped and reported as opportunity cost; the next
hour's target recomputes the parent order. Carrying it over would mix two hours' decisions in one
parent order and complicate credit assignment between the strategic and the execution level.

## 2026-12-17: gross-exposure check on fills, against pre-trade value

Targets are capped at `max_gross`. Codex's review showed that per-asset participation caps can fill
buys while sells are capped, which reached 1.36× gross. Fills that raise |position| are now scaled
by one factor, the largest that keeps gross ≤ `max_gross × pre-trade value`. The factor is closed
form and fixed-shape, using convexity of |pos + αf|. Pre-trade equity is the usual margin
convention. The step's own costs and later price moves can still push gross/value above the cap.
The env never deleverages by force.

## 2026-12-17: compensated float32 accounting

`float32` keeps GPU throughput, but cash of 1e7 has a resolution of 1 currency unit, and Codex showed
that repeated $0.40 purchases left cash unchanged. Cash and positions are now (hi, lo) float32 pairs
with TwoSum. The reward is computed from the exact value change (trade costs plus
`pos · P_f · expm1(Δx)`), not from a difference of two large rounded values. The reward is
`log1p(ΔV / V)`: computing it as `log(V_after / V_before)` in float32 rounded cent-sized costs away
(second review). Tests check that tiny trades and round trips never end above the start, and that
the summed rewards equal the log of the exact value change.

## 2026-12-17: liquidity is informative about the regime, but not a function of it

The spread and expected volume scale with the regime, as liquidity does in real markets. Anything
that is a deterministic function of the regime and reaches the agent reveals the latent label and
makes ELTRA's classification task trivial. That includes the observed spread, and also quantities
the agent can infer from its own fills: expected volume (from the participation cap and observed
volume), depth (from queue fills), temporary impact (from execution prices), and the volatility
scale of the side flow (from passive fill rates against the observed slice return). The second
review found these execution channels. The fix:

- half spreads carry lognormal noise (sd 0.25 per asset and hour);
- expected volume, depth and temporary impact all go through one liquidity level per asset and hour,
  the regime multiplier times lognormal noise (sd 0.25);
- slice volumes add noise (sd 0.5);
- observed volume is normalised by the regime-free baseline;
- the side flow uses a regime-free volatility scale (`flow_vol_ref` = 0.5 per √year, close to the
  stationary RMS of σ(R)).

A test checks the dispersion of the liquidity level within a regime and the regime-free flow formula. With many assets the cross-section still identifies the regime well: the regime is
shared, and the same holds for returns. `docs/protocol-xl.md` therefore declares ELTRA's input set
and gives the Bayes filter the same inputs.

## 2026-12-17: the execution layer sees the same information through both APIs

`step_hour` gives the executor the pre-hour observation at slice 0, as the 5-minute `step` does,
where one action carries both the target and the first slice. A test checks that both APIs give
identical results with an observation-dependent executor.

## 2026-12-17: stress parameters are data, onsets random

Scenario switches and sizes are arrays in `EnvParams`. One compiled step serves all scenarios,
and evaluation batches can mix them. `with_scenario` sets all four switches, so a selection
replaces the previous one. Onsets are drawn at reset in `[min(24, H/4), max(H/2, lo+1))` hours, so
they fall inside any episode and cannot be timed. Liquidity drought also multiplies temporary
impact by k, since depth / k means k× impact per unit. Correlation breakdown changes only loadings
and the factor share, so marginal volatilities are unchanged and the scenario isolates correlation.

## 2026-12-17: all non-M2 numbers are illustrative

Factor shares, loadings, common-jump shares, spreads, ADV, impact coefficients, queue parameters and
stress sizes are simulator settings chosen for XL. They are **not calibrated** to any market and
are not results. They must not be quoted as properties of any market. Calibration, if wanted,
belongs with `experiments/envs_real/`.

## 2026-12-17: tooling

`uv` project with lockfile, Python pinned to 3.12 (`.python-version`), JAX 0.12.1, CPU. Tests use
SciPy for KS and χ² tests. They are deterministic given the fixed seeds, so they cannot flake, and
the reduction test's power and two mutation controls were checked once
(`experiments/envs_xl/bench/reduction_power.py`, output in `bench/results/reduction_power.txt`).

## 2026-12-17: independent review of the environments

A read-only adversarial review (Codex, reasoning effort xhigh) of the first version returned 12
findings. Accepted and fixed, each with a regression test: passive-fill impact arbitrage, gross-cap
overshoot, `step_hour`/`step` information mismatch at slice 0, float32 rounding exploit, ruin
checked only at hour ends, targets at impacted mid vs weights at fundamental, hour-aggregated
cap/volume, non-exclusive scenario selection, reversed onset ranges for short episodes, x64 dtype
leak, and an M2 reference that imported production constants. Rejected: "volatility multipliers
≠ 1 break M2 marginals in m/l". Only preset `s` is required to reduce to M2, and m/l are
heterogeneous by design (see above). Added after the review: spread noise (see above).

The second cycle (Codex, xhigh, on the revised code, the M1 adapter and the docs) returned 12
findings, all accepted:

- regime leaks through execution mechanics and the flow scale;
- reward rounding;
- the adapter's notional, its uncapped target, and shortfall measured from the hour start instead of
  the issuing decision;
- the docs' claim that M1's `make_episodes` takes XL paths;
- the future-price wrap of long ELTRA windows under M1's warm-up, a latent M1 issue that the
  protocol guards against (M1's code is not changed here);
- budget arithmetic that left out XL-1's second input set and XL-3's three path sets;
- stale XL-5 and state-size numbers;
- negative-control numbers with no saved artifact, now in
  `experiments/envs_xl/bench/results/reduction_power.txt`.

A first attempt at this cycle stopped on the provider's content filter and produced no findings.
It was rerun with a neutrally worded brief.

## 2026-12-17: multi-asset agents, environments wiring and campaign script (`experiments/xl/`)

Code: `experiments/xl/` (README there). M1's code is imported unchanged (networks, PPO update,
reward definitions and weights, option structure and deadline rule, ELTRA and its training phases,
features, CVaR estimator); `envs_xl` and `envs_real` are unchanged (the adapters live in
`experiments/xl/`). Exploratory: no output goes into the paper; M1's frozen test split is never
generated (XL has its own key streams, root 20261218); the real-data final test period is never
read (envs_real refuses it; only the folds' development `test` blocks are replayed).

### Environments

- **Two passes over one market path.** An episode's market data (M1's `make_episodes` on XL
  paths) are computed first from the episode key with `envs_xl.m1_interface.simulate_path`'s keys
  and bars (`xl.market.market_path`, tested equal bar for bar, plus the log fundamental). The
  environment is then jump-started at bar `warmup - 1` from that pass and steps one non-trading
  warm-up hour, so its clock, regime, fundamental and observation buffers at the first decision
  are those of an environment that ran from bar 0. Tested: the environment reproduces the market
  pass's closes bit for bit at every decision bar, in both cadences and under stress (exact
  equality in `tests/test_market.py`). Reason:
  M1's agents read features of the whole warm-up; stepping 217 warm-up hours through the
  environment would cost about 30 % more environment work for the same numbers.
- **Warm-up 217 bars for every run** (`FEATURE_LOOKBACK + 168 - 1`), so all arms and experiments
  decide on the same bars and no ELTRA window wraps (the latent M1 issue recorded above).
- **Stress onsets moved past the warm-up.** envs_xl's onset window for an episode of H decision
  hours, shifted by the warm-up: no stress falls in the warm-up.
- **Conditions share paths.** An evaluation episode is fixed by (key stream, path set, index); the
  condition changes only the four scenario switches, so crash vs base is paired per episode.
  Stress-randomised training (XL-3b) draws the condition per episode uniformly from the six
  (base, four stresses, all): the protocol does not fix the mixture.
- **Real-data replay as 20 slots.** A policy trained on preset m has 20 asset slots; slot k at
  hour h holds the column with point-in-time rank k + 1 (`pit_rank`, causal). A directive whose
  slot changed asset is cancelled; the replay forces the sale of an asset that left the top 20.
  A slot is tradable only if the column is eligible (envs_real) and its listing life covers the
  217 warm-up bars. Market data per slot: M1's 50 features on the column's hourly bars as
  `envs_real.m1_episodes` replays them. Hourly cadence on the replay = fraction 1 of the remaining
  parent at every 5-minute bar (as fast as the 1 % participation cap allows: the analogue of the
  simulator's single hourly slice); the replay's own cost model (item B) applies; passive orders
  do not exist there. Episodes tile each fold's test block without overlap. Sim-trained ELTRA and
  feature normaliser are applied unchanged (the transfer is the question). Initial value: the
  replay's 1e6 (the simulator's is 1e7); returns are comparable, cost levels are not.
- **Not wired:** training on the replay (no experiment of the plan needs it) and the flat
  agent's per-slice retargeting on the replay.

### Agents (N assets)

- **SPA action set (item C):** leverage `l = L_max sigmoid(a_0)` times a softmax over the
  eligible assets, `w = l s`: long-only, signed cash `1 - sum w`, gross `<= L_max = 1`. One urgency
  gives one deadline for the whole directive (M1's rule). For N = 1 this is M1's SPA plus an inert
  logit.
- **Three levels:** SPA band centre `w_c = l s` and absolute half-width `b = 0.5 L_max sigmoid(a_1)
  / N` (M1's band for N = 1; without 1/N a band of +-0.5 per asset would dwarf weights of 1/N);
  TAA position per asset in the band and one urgency; targets scaled down if their sum exceeds
  `L_max`.
- **EOA: one policy with shared weights applied per asset** (as ELTRA). It is M1's recurrent EOA
  (M1 decision "recurrent EOA policy", merged on `v2` during this work): a GRU actor-critic, here
  with one hidden state per asset, zero at the episode start and carried through the episode; it
  is evaluated for every asset at every decision (every hour; every slice at 5 minutes), with or
  without an order to work, and PPO re-evaluates each (environment, asset) sequence from a zero
  state (tested to reproduce the rollout). Observation: M1's eight
  quantities of the asset's parent order (+ the asset's ELTRA outputs unless `hrl2_no_skb`); with
  5-minute execution, four more (slice index, last slice return, slice volume, spread). Hourly
  cadence: M1's action (fraction of the remaining parent this hour, remainder forced in the
  deadline hour). 5-minute cadence: per slice, the share of the remaining parent sent as a market
  order and the share rested at the touch; in the deadline hour the market share is at least the
  TWAP pace. XL's parent orders live one hour, so the directive's remainder is re-sent every hour
  until complete or past its deadline; with participation caps a directive can end incomplete
  (counted in tracking gap and opportunity cost; M1's forced completion is exact only without
  caps, tested). Reward per asset and decision: M1's `-(IS + fees)/V_arr - lambda_speed
  |remaining|/|parent|`, with IS against the issuing decision's mid (own impact included) and the
  speed weight divided by 12 per slice. In 5-minute mode the policy mask includes the deadline hour
  (the policy's share still acts above the TWAP floor).
- **EOA PPO batch:** all assets unless the update would exceed 2M EOA decisions; then a random
  subset of assets per environment and update (at full scale: 21 of 100 for preset l hourly, one
  asset per environment in every 5-minute cell, all assets otherwise). Every asset acts in the
  environment; the subset only bounds the update. The recurrent EOA back-propagates through whole
  episodes (8,640 steps at 5 minutes), so the update's cost and memory grow with the number of
  sequences. A first budget of 8M was lowered to 2M on 2026-12-17, before any full-scale run, to
  bound that cost: XL-0 on CPU measured 5.2 GB (m) and 8.1 GB (l) of program memory with 20 and
  31 sequences per environment and 168-hour episodes
  (`experiments/xl/runs/bench-cpu-2026-12-17-eoa-budget-8M.txt`); one sequence per environment
  still gives 1.1M EOA decisions per update at 5 minutes, 12 times M1's 92,160.
- **Flat agent:** hourly, item C's target weights filled at once (M1). At the finest cadence
  (5-minute XL-4/XL-5 cells) it sets a new target at every slice, sent as market orders (the
  remaining parent is replaced before each slice); its reward per slice is the slice return minus
  the hour's risk terms / (24 x 12), so the hour's sum is M1's hourly reward to first order. Its
  hourly part of the observation (the 50 x N features) is stored once per hour and the PPO update
  embeds it once per hour (`SplitObs`, `gru_step_pre`; tested to reproduce the rollout's values
  and log-probabilities).
- **Portfolio reward** from XL's value marked at the fundamental: `R_t = expm1(env reward)` (the
  env's exact log value change), then M1's CVaR and drawdown terms.
- **Metrics:** `envs_xl.m1_interface.episode_metrics` (M1's definitions, N assets), plus XL's
  opportunity cost of unfilled parents (`opp_bps`), ruin flag and mean gross. Orders per day
  count assets with a new parent order; decisions per day count every policy evaluation: N EOA
  steps per hour (12 N at 5 minutes) plus the SPA's and the TAA's.
- **Capacity control (XL-5):** hrl2 with the hidden size of all its levels chosen so that its total
  parameter count is closest to hrl3's (within 2 %, tested).
- **Learning rate:** 3e-4 (the middle of M1's grid) wherever XL does not tune; `xl4lr` checks M1's
  three rates per (preset, cadence) cell and arm on 1 seed and 1M ticks, selected on validation
  net return (the protocol's reserve item).
- **XL-5 extension:** continues each fit from its saved parameters and Adam states on the
  following blocks of the same training pool.

### ELTRA and regime classification (XL-1)

- Per-asset ELTRA with shared weights (M1's `eltra_outputs` over assets as environments; tested
  equal to per-asset `skb_outputs` and permutation-equivariant).
- **Banks:** preset m, hourly, base; 98 training paths (8 years x 20 assets = 1.41M windows), 25
  validation and 25 test paths (2 years each), 8 calibration paths, disjoint key streams; window
  ends at bars 217 .. 217 + 719 for every T, so the nine (h, T) are trained and tested on the same
  windows. Targets and losses are M1's.
- **Training:** phase 1 in epochs (windows / batch steps, sampled with replacement as M1), at most
  15, early stopping on validation log-loss (16,384 fixed windows) with patience 2, best epoch
  kept; phase 2 (confidence head) is M1's with 2,000 steps. Batch 512 (M1 full scale).
- **Second input set:** the six volume-based features (indices 4, 5, 43, 44, 45, 46 of
  `m1.features`) set to zero in every bank and window (a constant standardises to 0).
- **Reference filter:** true P; Gaussian return emissions with the true per-regime mean
  (`(mu - kappa x_{t-1}) dt`) and factor covariance (`sigma^2 dt D (rho L L' + (1 - rho) I) D`);
  jumps ignored; with volume, an independent lognormal per asset for the hourly volume, moment-
  matched to the liquidity level times the mean of 12 slice lognormals. The protocol's sentence
  ("plus lognormal liquidity emissions in the second input set") is ambiguous; the filter is
  given the same inputs as ELTRA (decision above): with volume emissions it is the reference for
  the 50-feature set, without them for the no-volume set. Both are reported.
- **XL-2 filter arm:** ELTRA 64/24's outputs with the filter's posterior (with volume) in place of
  the five regime probabilities, the same posterior for every asset. Under stress (XL-3) the
  filter keeps the base model, so it is misspecified there by construction. It is not replayed on
  real data (XL-3c): it needs the simulator's model, so it is a reference, not a deployable arm.
- **Raw-feature normaliser** (hrl2_no_eltra, flat) from XL-1's training bank, applied to every
  preset and to the replay; **ELTRA 64/24 seed 0** (trained on preset m) serves XL-3/4/5 on
  presets s and l as well. For l this is a transfer within the same per-asset volatility range
  (multipliers 0.7-1.5) but to smaller volumes; for s, to a homogeneous cross-section (every
  multiplier 1, M2's marginal law) and larger volumes. Both are transfers, stated with the results.

### Campaign mechanics

- **Common random numbers:** all arms, seeds and experiments use the same training pool (PPO
  iteration u uses pool episodes `u x n_envs ..`), validation set and evaluation sets for a preset.
  The stress-randomised training of XL-3b uses its own key stream (`rl_train_stress`), so its
  episodes are not paired with the base pool's; its evaluation is paired (same sets).
- **ELTRA-output cache:** ELTRA is frozen during RL, so its outputs on a path set depend only on
  (set, condition, preset, ELTRA). They are computed once, sharded over blocks, stored as float16
  (`cache/`), and read by every fit and evaluation (the protocol's "cached once per configuration on
  a shared training pool"). float16 rounds probabilities and standardised forecasts to about 3
  significant digits (tested within 2e-3 of the float32 values).
- **Sharding:** `SHARD`/`NSHARDS`; seeds `s mod NSHARDS`; XL-1 fits by longest-processing-time on
  their planned cost; cache blocks `b mod NSHARDS`; file barriers; shard 0 merges.
- **Analysis:** unit = (seed, path set); per-unit means over episodes and episode CVaR across the
  unit's episodes; paired differences with 95 % t-intervals over units, descriptive only;
  non-finite outcomes counted as -100 % (as M1) and reported. Baselines have one unit per path
  set (seed 0).
- **Smoke scale:** 2 seeds, 4 environments, 48-hour episodes, 2 PPO iterations per fit, tiny
  ELTRA banks: it checks that every experiment runs end to end; its numbers are not results.
- **Sizing** (`docs/xl-sizing.md`): CPU rates measured with `xl0` on this host; GPU time estimated
  from M1's RTX 4090 rates **with the recurrent EOA** (merged on `v2` during this work; the task
  named the earlier feed-forward-EOA rates, kept as a comparison) through three ceilings
  (compute, CPU ratio, latency), the lowest used: 34.4 GPU-h with XL-0, 2 % above the plan's
  33.7 and inside its +20 %. The protocol's compute table is not amended here: XL-0 must measure
  the rates first, as the plan says. Running XL-1's diagonal seed 0 first and the rest of XL-1
  last, and five seeds per GPU for the latency-bound 5-minute cells, are left to that amendment.
- **XL-3(c)** is wired (the protocol marked it blocked until `envs_real` exposed an interface).

### Independent review of this code (Codex, reasoning effort xhigh), 2026-12-17

A read-only adversarial review of `experiments/xl/` and this section, briefed neutrally, returned
1 BLOCKER, 18 MAJOR and 15 MINOR findings (confidence 96). Every BLOCKER and MAJOR was fixed with
a regression test where the defect is testable:

- **Parent reversal (BLOCKER).** A partially executed rebalance could ask for an hourly target
  above the gross cap; envs_xl (and envs_real) then scale the whole target vector, which turned a
  pending buy into a sale. The backends now apply item C to targets by scaling only the
  exposure-increasing legs by one factor (`backend.feasible_target`); sales are kept. Baselines
  record the target actually sent. (Completed in cycle 2, below.)
- **Slots.** A directive is bound to the asset each slot held at its issue and cancelled only if
  the slot changes asset later (a directive issued at the change hour was cancelled before).
  Baseline quantities and v1 sleeves follow the asset: a changed slot drops its fixed quantity and
  its sleeve inherits the departed holding's value as cash.
- **Replay accounting.** The sale of an asset that left the top 20 happens outside the slots; its
  shortfall (fills against the decision mark, costs included) is added to the hour's
  implementation shortfall (`HourOut.extra_is`), and the cash weight comes from the replay's cash,
  not from 1 - slot weights.
- **Replay protection.** The source is cut at the first hour of `unused` / `final_test` whatever
  the panel holds, and every episode start is validated on the host (`check_start`, inside the
  cut source) before any JAX code runs.
- **Five-minute completion.** Completion is decided inside the slice scan with the marks of that
  moment; a completed parent stops trading; done flags, masks and rewards come from the same
  state. The policy mask excludes the deadline's last slice, where the market share is forced to 1.
- **Ruin is absorbing.** From the hour the environment reports ruin (replay: bankruptcy) no order
  is sent, every level's PPO samples are masked, and its trajectory ends there.
- **Divergence.** Episodes with non-finite values, targets or weights are flagged and count as a
  total loss (a NaN policy traded nothing and scored like cash); fits record non-finite parameters.
- **Flat agent at 5 minutes.** The remainder replaced at each slice is charged its opportunity
  cost from its own arrival mid, and the last slice's remainder from the last slice's mid; the
  recorded target quantity is the slice's own.
- **Campaign.** The cache namespace is a hash of every input that determines a block (encoder
  weights and configuration, environment parameters, preset, horizon, warm-up, key stream,
  condition, block size, campaign seed) and shapes are checked on load. A run directory holds a
  manifest (experiment, scale, shard count, options, dependencies); an incompatible resume is
  refused. Dependencies must be merged runs of the named experiment at the same scale, and the
  XL-5 extension checks the saved update index. XL-3 consolidates XL-2's policies by label (any
  shard counts), and its replay results are accumulated over shards. `--experiment all` at full
  scale stops after XL-0 unless `--budget-approved` (the protocol's budget gate) and stops before
  any experiment once `--max-gpu-hours` device-hours are spent.
- **Contrasts.** XL-3 adds stress-randomised vs base training for hrl2_no_eltra, and base-condition
  costs of randomised training; XL-5ext compares the extended hierarchies.
- **Sizing.** The flat agent's PPO FLOPs at 5 minutes count the hourly embedding once per hour;
  cache work counts each block once across experiments; evaluation work includes validation
  checkpoints, baselines and the replay, each at its own arm's rate.

MINOR findings fixed: switch-detection delay now requires the arg-max to switch into the new
regime (the time to the first correct arg-max is reported separately); paired intervals list only
the units they use; the reported best ELTRA epoch is the one whose parameters are kept; XL-0
unrolls the 12-slice scan (not the hour loop) and runs XLA's cost analysis on one compiled hour;
budgets use the nearest number of PPO iterations (the actual ticks are recorded); the deadline,
conservation and look-ahead tests were strengthened (prices recorded independently, a no-fill
mutation control, the reversal scenario, future market arrays perturbed as well as keys);
documentation of pairing, preset s and the exactness test.

MINOR finding not changed: the TAA's targets are scaled down when their sum exceeds `L_max`,
which can move a weight below its band; the band is a soft constraint of the TAA, and the gross cap
(item C) takes precedence.

Second cycle (Codex, xhigh, on the revised code after the rebase): of the 19 BLOCKER/MAJOR findings
7 were verified fixed, 11 partially and 1 not; 6 new MAJOR and 3 MINOR findings. Changes:

- **Exact parents.** When held positions alone exceed the cap (after price moves), the
  environments' proportional projection of the target vector still bound and reversed pending
  orders. Both backends now start the hour with envs_xl's / envs_real's own logic and then set
  each tradable asset's parent to exactly `target - position`; exposure-increasing fills remain
  capped by the environments' fill checks (envs_real: compulsory exits and ineligible assets keep
  its rule). Holdings above the cap are not force-sold (envs_xl never deleverages by force).
- **State by asset identity.** The recurrent EOA's hidden state, the baselines' fixed quantities
  and their v1 sleeves are kept per asset (replay column), not per rank slot; an asset entering
  the slots starts from zero (EOA) or a new sleeve. Training happens only in the simulator, where
  slots never change asset, so PPO's re-evaluation per slot sequence is exact there.
- **Executable parents.** A pending parent that item C cannot execute this hour (no room) stays in
  the directive but gives no policy sample, reward or speed penalty.
- **Ruin** also ends every active parent's PPO episode, and baselines send nothing after ruin.
  Positions are held (not liquidated) after ruin, so the value still moves with prices.
- **Divergence:** a non-finite policy output in any hour (any level) flags the episode; the
  learning-rate check scores a fit with non-finite parameters as a total loss.
- **Replay protection:** episode starts must lie inside a walk-forward `test` block (not only
  outside forbidden segments). envs_real's loader reads the whole panel into host memory before
  the cut; nothing beyond the cut reaches any array the replay or the agents use (envs_real is
  not modified here).
- **Campaign:** the cache fingerprint also covers the numeric key stream and the PRNG
  implementation; the manifest is claimed atomically (O_EXCL), lists only the options that matter
  to its experiment (so a later cut of XL-4 cells does not invalidate the pilot), and directories
  with artifacts but no manifest are refused; dependencies need every shard's completion marker;
  a merge refuses missing shards; `--experiment all` admits an experiment only through one
  decision of shard 0 that every shard reads, from spending persisted across restarts plus the
  experiment's approved estimate (`--budget`, from `tools/xl_sizing.py`), within `--max-gpu-hours`.
- **Contrasts:** XL-5ext adds decisions per day and compares each extended hierarchy with its own
  5M-hour fit on the same seeds.
- **Sizing:** evaluation FLOPs of the flat agent, the replayed policy count (the filter arm is not
  replayed) and the replay's uncached encoder windows.

Kept as designed (cycle 2, PARTIAL): the SPA's execution feedback covers its own directive's
parents; the replay's compulsory exits of assets outside the slots enter the hour's
implementation shortfall but not that feedback.

### Final adjudication (AGY, Gemini 4 Carbon high), 2026-12-17

Given the brief, both Codex outputs and the code, the adjudicator found every cycle-2 PARTIAL,
NOT_FIXED and NEW finding resolved except one MAJOR introduced by the cycle-2 gate: a negative
admission decision (taken at full scale without `--budget`, i.e. the stop after XL-0) was stored
and blocked the approved restart with `--budget` in the same directory. Verdict FIX, no BLOCKER.
Fixed: admission files are keyed by the invocation's settings (scale, budget, limit), and an
experiment already started in the directory is admitted again on resume without charging its
estimate twice (`run_xl.admission`, tested). As the review protocol allows two cycles, no further
external review was run.

## 2026-12-21: real-data training infrastructure (HRL search, section 8.3, items 1, 2, 3 and 9)

Code: `experiments/xl/xl/real_sampler.py`, `real_train.py`, `real_inputs.py`, `real.py` (changed),
`tools/real_smoke.py`; tests `tests/test_real_training.py`. The disk-level date cut is recorded in
`docs/decisions/DATA.md` (same date). Shared files touched: `xl/arms.py` only (an optional
`skb_dim` argument of `mkt_dim`, `obs_dims`, `init_params`, `matched_hidden`, `hidden_for` and
`make_init`, default 8, so every existing caller is unchanged); `campaign.py` and `run_xl.py` are
not touched. Nothing here computes a return or compares arms.

- **Training episodes (item 1).** `real_sampler.train_starts(src, H, block, fold)` for fold k's
  `train` and `validation` blocks and for the confirmation fit's range [2019-01-01, 2026-06-01)
  (`confirm_fit`, the development segment without its last 30 days). A start is admissible when
  the whole episode (first decision to last executed hour) lies in the block, its WARMUP bars of
  history and its last hour are in the source, it overlaps no forbidden segment, and **no slot
  changes asset during the episode**. The 30-day embargo lies between the blocks, so nothing
  crosses into the next block. Fold k's `test` block is refused (`PermissionError`); the test
  blocks stay evaluation only (`validate_starts`). `make_market(..., block=, fold=)` re-validates
  every training batch; `draw_starts` draws uniformly with replacement from a key per iteration,
  so arms and seeds can share episodes. Optional `midnight=True` keeps starts whose first decision
  is at 00:00 UTC (the mandate task's episodes).
- **Month starts and slot changes (item 2): episodes are cut, not re-evaluated by identity.** The
  rollout keeps the EOA's hidden state per asset (`arms.gather_state`); M1's PPO re-evaluates each
  (episode, slot) sequence from a zero state. They agree only if every slot holds one asset for
  the whole episode. Re-evaluating by asset identity would replace M1's per-sequence update (and
  its minibatches over sequences, and the EOA's asset subset) with a joint re-evaluation of all
  slots of an episode, a change to `arms.py` and to the imported PPO update. Cutting changes
  neither. Tested on the replay: re-evaluation reproduces the rollout's values and
  log-probabilities for the SPA, the EOA (hourly and 5 minutes) and the flat agent; across a month
  start it does not (the gap exceeds 1e-2). **Cost of the rule:** at 168-hour episodes it admits
  42,592 of the 55,345 starts inside fold 8's `train` block, 3,390 of 4,249 in its `validation`
  block, and 49,925 of 64,825 in the confirmation fit's range. Training never sees a month start
  or the end of a listing episode inside an episode, so the cancellation of directives at a slot
  change is met only in evaluation. This is a limit of the training distribution, the same for
  every arm.
- **PPO through the replay (item 2).** `real_train.fit` trains one arm for one seed:
  `make_update` is `arms.make_update` without its episode-return log, with `RealEnvParams` as the
  replay's (ignored) environment parameters. Confirmation seeds are refused
  (`confirm.check_seeds`). Supported: hourly cadence for every arm, 5-minute execution for the
  hierarchical arms. The flat agent's 5-minute retargeting on the replay is still missing (item 4).
- **Replay features per row (item 3, found by the look-ahead test).** M1's features have a finite
  look-back (50 bars), but XLA's trailing-window sums for windows of 47 bars or more round
  differently depending on the array's length and on later elements. Computed over the whole
  panel at once, the 48-hour features of one pair moved by up to 3e-5 (1.5 % relative) at hours
  before a fold's training end when the panel was truncated there. `build_source` now computes
  each row on the 64 bars ending at its hour (`window_rows`, `FEATURE_WINDOW`), for every
  (hour, column) that an agent or ELTRA can read (the column is in a slot within the next 168
  hours; `RealSource.has_raw`), and 0 elsewhere. A row then cannot depend on a later bar or on
  where the panel ends. Realised volatility is computed the same way; the v1 rules' inputs were
  already length-independent (explicit windows). **It also corrects a pre-existing error of the
  replay's inputs.** Over the whole panel, M1's price z-scores (features 16-19, windows 5 to 30
  hours) are computed from log prices relative to the panel's first bar, and float32 cancellation
  in mean(x²) - mean(x)² then dominates for pairs far from their 2018 price. Against a float64
  reference on 38,910 rows of five pairs (2020-2026), the whole-series values erred by up to
  5.5e3 (99th percentile 0.07-0.51) in z units; the per-row values by at most 0.012 (99th
  percentile at most 1.4e-4). Other features differ by at most 0.6 of their standard deviation
  (feature 47) and mostly by less than 1e-3 of it. Any XL-3c run made before this change (it
  replays simulator-trained policies with these inputs) carried that error; no XL outcome had been
  read when the programme was adopted (`docs/hrl-search.md`, preamble).
- **Normaliser per fold (item 3).** `real_inputs.fit_normalizer_fold(src, k)`: M1's formula (mean,
  std + 1e-6, here in float64) over the tradable slot-hours of fold k's `train` block, the hours
  whose bar closes inside it.
- **ELTRA per fold (item 3).** `real_inputs.train_eltra_fold(k, ecfg, key)`: M1's two-phase
  training on windows of fold k's `train` block built by `m1_episodes` (`make_source(...,
  end_hour=)` reads the panel only up to the block's end; targets included, every window ends in
  the block). Labels are `m1_episodes`' causal six classes, so `ecfg.n_regimes = 6` and the
  outputs have 2 + 6 + 1 = 9 dimensions; the agents' observation follows through `skb_dim`.
  Windows with an undefined label (less than 90 days of history) at any bar ELTRA trains on are
  left out: `m1.eltra.train` would read the label -1 as the last class. The calibration bank is
  drawn from the same block with another key.
- **Cache of the replay's ELTRA outputs (item 3).** `real_inputs.skb_table`: [T, 20, 9] float32
  per (hour, slot), 0 for empty slots, used by `make_market(..., skb_table=)` instead of the
  in-place pass (equal within 1e-6, tested). Files are named by a SHA-256 over the raw features
  and slots of the source, every leaf of the ELTRA state, the ELTRA configuration, the hours
  computed and a code version; any change gives another key (tested for each). float32, not
  float16 as in the simulator's cache: a fold's table is about 54 MB and stays equal to the
  in-place values.
- **No look-ahead, tested for all three** on fold 0 (10 pairs listed since 2019, development-only
  copies): every value after the fold's training end multiplied by lognormal noise and the regime
  class redrawn, or the panel truncated at the training end. The normaliser and the ELTRA
  parameters are bit-identical in all three cases, and the cached outputs of every hour before the
  training end are bit-identical while those after it change.
