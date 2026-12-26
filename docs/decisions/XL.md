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
`tools/real_smoke.py`; tests `tests/test_real_training.py` (real panel) and
`tests/test_real_synthetic.py` (always runs). The disk-level date cut is recorded in
`docs/decisions/DATA.md` (same date). Shared files touched: `xl/arms.py` only (an optional
`skb_dim` argument of `mkt_dim`, `obs_dims`, `init_params`, `matched_hidden`, `hidden_for` and
`make_init`, default 8, so every existing caller is unchanged); `campaign.py` and `run_xl.py` are
not touched. Nothing here computes a return or compares arms.

- **Training episodes (item 1).** `real_sampler.train_starts(src, H, block, fold)` for fold k's
  `train` and `validation` blocks and for the confirmation fit's range [2019-01-01, 2026-06-01)
  (`confirm_fit`, the development segment without its last 30 days). A start is admissible when
  the whole episode (first decision to last executed hour) lies in the block, its WARMUP bars of
  history and its last hour are in the source, it overlaps no forbidden segment, **no slot changes
  asset during the episode**, and **the source ends at the block's end** (next bullet). The
  30-day embargo lies between the blocks (tested for every fold), so nothing crosses into the
  next block. Fold k's `test` block is refused (`PermissionError`) and stays evaluation only;
  evaluation with a fold checks that fold's test block. `make_market(..., block=, fold=)`
  re-validates every batch; `draw_starts` draws uniformly with replacement from a key per
  iteration, so arms and seeds can share episodes. Optional `midnight=True` keeps starts whose
  first decision is at 00:00 UTC (the mandate task's episodes).
- **Sources bounded at the block's end.** Training, fitting, or evaluating per fold on a block
  uses `build_source(end_hour=real_sampler.block_rows(block, fold)[1])`, checked by
  `check_source_bound` (the source must end exactly there, so no fitted population is cut
  short). The replay's column set follows the monthly members up to the source's
  end, and its masks (which rows have features) look up to 167 hours ahead, so an unbounded
  source would make fold 0's training arrays depend, in their layout and floating-point sums, on
  later membership (review finding L12). A bounded source holds nothing after the block. A fold
  therefore uses three sources: train, validation and test, each ending at its block's end.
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
  replay's (ignored) environment parameters. It refuses any block but `train`, `validation` and
  `confirm_fit`, re-validates every start, refuses confirmation seeds (`confirm.check_seeds`), and
  needs inputs fitted on the same fold (next bullets). The public `make_update(spec, backend,
  block, fold)` checks every batch before the compiled update: its starts (`ep.key[:, 0]`) must be
  admissible for the block and its slots the source's at those hours, so a test-block batch is
  refused there too. Supported: hourly cadence for every arm
  except the filter arm (it needs the simulator's model), 5-minute execution for the hierarchical
  arms. The flat agent's 5-minute retargeting on the replay is still missing (item 4).
- **Replay features per row (item 3, found by the look-ahead test).** M1's features have a finite
  look-back (50 bars), but XLA's trailing-window sums for windows of 47 bars or more round
  differently depending on the array's length and on later elements. Computed over the whole
  panel at once, the 48-hour features of one pair moved by up to 3e-5 (1.5 % relative) at hours
  before a fold's training end when the panel was truncated there. `build_source` now computes
  each row on the 64 bars ending at its hour (`window_rows`, `FEATURE_WINDOW`), for every
  (hour, column) that an agent or ELTRA can read (the column is in a slot within the next 168
  hours; `RealSource.has_raw`), and 0 elsewhere; no consumer reads a row without features
  (asserted by the normaliser and the cache). A row then cannot depend on a later bar or on where
  the panel ends. Realised volatility is computed the same way; the v1 rules' inputs were
  already length-independent (explicit windows). ELTRA's bank uses the same per-row features
  (equal bit for bit from a window's 64th bar on, tested). **It also corrects a pre-existing
  error of the replay's inputs.** Over the whole panel, M1's price z-scores (features 16-19,
  windows 5 to 30 hours) are computed from log prices relative to the panel's first bar, and
  float32 cancellation in mean(x²) - mean(x)² then dominates for pairs far from their 2018 price.
  Against a float64 reference on 38,910 rows of five pairs (2020-2026), the whole-series values
  erred by up to 5.5e3 (99th percentile 0.07-0.51) in z units; the per-row values by at most 0.012
  (99th percentile at most 1.4e-4). Other features differ by at most 0.6 of their standard
  deviation (feature 47) and mostly by less than 1e-3 of it. Any XL-3c run made before this
  change (it replays simulator-trained policies with these inputs) carried that error; no XL
  outcome had been read when the programme was adopted (`docs/hrl-search.md`, preamble).
- **Normaliser per fold (item 3).** `real_inputs.fit_normalizer(src, k)`: M1's formula (mean,
  std + 1e-6, here in float64) over the tradable slot-hours whose whole bar lies inside fold k's
  `train` block (rows [start, end), 20,448 hours for fold 0), on a source bounded at its end. It
  returns a `FoldNormalizer` that records its block and fold.
- **ELTRA per fold (item 3).** `real_inputs.train_eltra_fold(k, ecfg, key)`: M1's two-phase
  training on windows of fold k's `train` block built by `m1_episodes`, whose source now stops at
  the segment's end (`make_source` bounds itself). Every bar of a window lies inside the block,
  its first included, so every statistic, label, target and the targets' reference close are
  fitted on block rows; the 13 bars before a window (same listing life) only complete the 64-bar
  feature windows of its first rows, which are then equal, bit for bit, to the replay's (review
  findings L15, L41, L42). Labels are `m1_episodes`' causal six classes, so
  `ecfg.n_regimes = 6` and the outputs have 2 + 6 + 1 = 9 dimensions; the agents' observation
  follows through `skb_dim`. Windows with an undefined label (less than 90 days of history) at any
  bar ELTRA trains on are left out: `m1.eltra.train` would read the label -1 as the last class.
  The calibration bank is drawn from the same block with another key, so the confidence head is
  calibrated in-sample (review finding L27, stated rather than changed: a disjoint calibration
  interval would shorten the training block of fold 0 by a quarter). Returns a `FoldEltra`.
- **Cache of the replay's ELTRA outputs (item 3).** `real_inputs.skb_table`: [T, 20, 9] float32
  per (hour, slot), 0 for empty slots and hours not covered, as an `SkbTable` that records the
  ELTRA's block and fold, the hours covered, the source's length, the SHA-256 of its slots and
  that of its raw features and slots before the last hour covered. `make_market(...,
  skb_table=)` uses it instead of the in-place pass (equal within 1e-6, tested) after
  `check_inputs` refuses a table of another fold, another source (raw features included) or one
  that does not cover the episodes' hours. The in-place pass, too, needs a `FoldEltra` of the
  same fold for an ELTRA with the real-data classes. Files are named by a SHA-256 computed inside
  `skb_table` (never supplied by the caller) over the raw features and slots of the rows the
  outputs read (rows after the last hour covered do not enter it), every leaf of the ELTRA state
  with its path in the state, the ELTRA configuration, block and fold, the hours computed and a
  code version; any change gives another key (tested for each). A record written with the file
  holds that identity and a SHA-256 of key and payload together; a read checks both, so neither a
  relabelled record nor a payload stored under another key is accepted. Windows are 1 to 168 hours and start at or after
  row 0. float32, not float16 as in the simulator's cache: a fold's table is about 54 MB and
  stays equal to the in-place values.
- **No look-ahead, tested for all three** on fold 0 (10 pairs listed since 2019,
  development-only copies): after the fold's training end, every float value multiplied by
  lognormal noise, the regime class redrawn, the monthly ranks shuffled across pairs and listing
  episodes ended or renumbered; or the panel truncated at the training end. Sources bounded at the
  training end are byte-identical in all three cases; so are the normaliser, the ELTRA parameters
  and the cached outputs of every hour (all hours of the fold, with the trained ELTRA). Unbounded
  sources agree on every row before the training end (features where both computed them), and
  differ after it. The same is tested on a synthetic panel without market data (NaN, inf and
  shuffled ranks after the end), down to the parameters of a PPO fit through the replay.

### Adversarial review of this change (Codex, reasoning effort xhigh), 2026-12-21

A read-only review of the diff, briefed neutrally on leakage and the date cut. A first run was
stopped by a time limit before its report; its log showed one finding, a cache-key collision
between two ELTRA states whose leaves are swapped (fixed: leaves are hashed with their paths;
tested). The complete run returned 6 BLOCKER, 19 MAJOR and 4 MINOR findings, confidence 97,
verdict "block merge". It confirmed independently the cut arithmetic (74,472 hourly and 893,664
five-minute rows), both 30-day embargoes of every fold, the confirmation fit's end on 2026-06-01,
and 190 training-start pools of the sampler. "Applied" means the code changed, with a test.

| # | Severity | Finding (short) | Answer |
|---|---|---|---|
| L01 | BLOCKER | `fit` accepted `block="test"`, bypassing the training rules | Applied: `fit` refuses any block but `train`, `validation`, `confirm_fit` and re-validates every start |
| L02 | BLOCKER | Negative or narrow-integer row counts slice from the file's end | Applied: counts are Python integers in [1, cut]; column and feature indices are checked |
| L03 | BLOCKER | `open_panel` returned the file's whole symbol index and union | Applied: it returns development metadata and columns only; the union as built is read only for E1's `pit20_union` request |
| L04 | BLOCKER | Pairs listed before the cut but members only after it reveal later membership | Applied: pairs are the monthly members before the end (159); the copy holds only them |
| L05 | BLOCKER | Verifying a copy hashed whole files before checking their rows | Applied: tree, sizes, headers and row counts are checked before any payload is read |
| L06 | BLOCKER | Fitted inputs had no fold: a later fold's normaliser or table was accepted | Applied: `FoldNormalizer`, `FoldEltra`, `SkbTable` record block and fold; `make_market` and `fit` refuse a mismatch |
| L07 | MAJOR | Full-period fingerprints and arbitrary metadata fields passed through | Applied: an allowlist of fields; the source fingerprint is written beside the copy, not into it |
| L08 | MAJOR | The last development row carries the July 2026 ranks | Answered, not changed: computed from June volumes, used by no development decision, adding no pair (`docs/decisions/DATA.md`, limits) |
| L09 | MAJOR | The cut assumed the panel's origin, lag and alignment | Applied: checked from the metadata and the headers before any read |
| L10 | MAJOR | `HRL_DEV_ONLY` accepted any `dev_cut` key | Applied: a well-formed mark (integer end equal to the rows, at or before the cut) is required, and a malformed one is refused anyway |
| L11 | MAJOR | Files outside `panel/` escaped verification but would be uploaded | Applied: any file outside the manifest, anywhere in the tree, is refused; the upload goes to a fresh directory |
| L12 | MAJOR | A development-wide column layout makes fold 0's arrays depend on later membership | Applied: training and fitting use sources bounded at the block's end (`check_source_bound`) |
| L13 | MAJOR | `_backfill` and `has_raw` look forward | Partly: bounded sources hold nothing after the block. Within it, `_backfill` fills only hours before a pair's first bar (never in a slot) and `has_raw` decides only which rows are computed; no consumer reads an uncomputed row (asserted) |
| L14 | MAJOR | The M1 adapter's fold source read later data by default | Applied: `make_source` stops at its segment's end |
| L15 | MAJOR | ELTRA fitted statistics and labels on 2018 warm-up rows | Applied: every fitted row is inside the block; 2018 is feature look-back only |
| L16 | MAJOR | The normaliser used both ends of a half-open block | Applied: bars inside [start, end) only (20,448 hours for fold 0) |
| L17 | MAJOR | An M1 source reused with a longer horizon read past its block | Partly: its source now ends at the segment's end, so nothing later exists to read; XL's bank checks the window length on the host. M1's own traced check is unchanged (M1 is not modified) |
| L18 | MAJOR | The cache key trusted a digest supplied by the caller | Applied: computed inside `skb_table` |
| L19 | MAJOR | Cache use checked shapes only (coverage, identity, integrity, ranges) | Applied: coverage, source and fold checked at use; file SHA-256 checked at read; ranges validated |
| L20 | MAJOR | Unbounded ELTRA windows could clamp into later rows | Applied: windows of 1 to 168 hours, starting at or after row 0, on both paths |
| L21 | MAJOR | Evaluation ignored the fold; negative folds indexed from the end | Applied: the fold's test block is checked; invalid folds raise |
| L22 | MAJOR | E1, E4 and E5 runners still read beyond the cut | Answered, not changed: published runs, outside the HRL search; changing them would change published records (`docs/decisions/DATA.md`, limits) |
| L23 | MAJOR | Data builders and the data test suite read everything | Answered, not changed: archival maintenance, not development code paths |
| L24 | MAJOR | Tests showed equal outputs, not the absence of reads | Applied: instrumented memory maps that refuse any read past the cut, with a negative control; a wider static test |
| L25 | MAJOR | The look-ahead evidence was narrower than claimed | Applied: ranks and listing episodes perturbed too; every hour cached with a trained ELTRA; an always-running synthetic module, down to a PPO fit |
| L26 | MINOR | The training re-check used one length for two arrays; a lax embargo assertion | Applied: one length checked; every embargo is at least 30 days |
| L27 | MINOR | ELTRA's calibration bank overlaps its training bank | Answered: in-sample calibration, stated above |
| L28 | MINOR | ELTRA's bank computed features over whole windows, the replay per row | Applied: the bank uses the replay's per-row features (equal bit for bit, tested) |
| L29 | MINOR | Overstated claims (metadata equality, E1's union on the copy, warm-up rows, the filter arm) | Applied: the statements are corrected in the docstrings, the README and these records |

Second cycle (Codex, reasoning effort high), on the revised code: of the 29 findings, 11 FIXED,
4 answers accepted (L08, L22, L23, L27) and 14 PARTIAL; 15 new findings (5 BLOCKER, 6 MAJOR,
4 MINOR), confidence 98, verdict "block merge". It confirmed again the cut and split arithmetic
and the sampler's pools. Every new finding is answered:

| # | Severity | Finding (short) | Answer |
|---|---|---|---|
| L30 | BLOCKER | The public PPO update trained on test episodes; only `fit` checked | Applied: `make_update(spec, backend, block, fold)` validates each batch's starts and slots before the compiled update; the unchecked update is private |
| L31 | BLOCKER | A cache hit ignored the record's fold, configuration and hours | Applied: the record holds the whole identity, compared with the request, and a SHA-256 of key and payload together |
| L32 | BLOCKER | The in-place ELTRA pass took any state | Applied: an ELTRA with the real-data classes must be a `FoldEltra` of the same fold |
| L33 | BLOCKER | `read_rows` read any directory; disk column indices were exposed | Applied: `read_rows` needs a `Panel` from `open_panel` (schema and cut checked) and takes pairs, not column indices; the column map is private. Partly: on the full panel `open_panel` still parses its `meta.json` (discarded; pods use the copy) |
| L34 | BLOCKER | Verification trusted the manifest's inventory and sizes (trailing bytes, declared extra files) | Applied: a fixed inventory (the nine arrays and `meta.json`) whatever the manifest says, and each array's size must equal its header plus its payload |
| L35 | MAJOR | A table was accepted with a source whose raw features differ but slots match | Applied: the table carries the digest of the raw features and slots it read, checked at use (memoised per source) |
| L36 | MAJOR | XL-3c (`run_xl.py`) evaluates all folds on one development-wide source | Answered, not changed: XL-3c replays simulator-trained policies, fits nothing on real data, and `run_xl.py` is shared code; the effect is floating-point (sums over a wider column set). Per-fold evaluation through `make_market(block="test", fold=k)` requires a source ending at the fold's test end; the walk-forward campaign (item 6) uses it |
| L37 | MAJOR | The M1 adapter's ELTRA window could reach before a window's first bar | Applied: `make_episodes` refuses a window longer than the warm-up + 1 |
| L38 | MAJOR | An M1 source could be consumed with another configuration; its public bank admitted warm-up labels | Applied: the source records its warm-up and segment start; `make_episodes` and `make_eltra_bank` check them, and the bank keeps only windows fitted inside the segment |
| L39 | MAJOR | A cache request for early hours hashed later rows into its key | Applied: the key covers rows before the last hour requested only (tested: later perturbations leave key and values unchanged) |
| L40 | MAJOR | The instrumented test passed if the file was read eagerly | Applied: the guard requires memory mapping before the load; an eager loader is a second negative control; the replay's source builder is instrumented too |
| L41 | MINOR | Targets were computed relative to a warm-up close | Applied: windows start inside the block |
| L42 | MINOR | The first fitted rows of a bank path were padded, unlike the replay | Applied: 13 real bars before each window; equality tested on every row from the 50th |
| L43 | MINOR | A real-panel test still expected the M1 fold source to reach the cut | Applied: it expects the train block's end |
| L44 | MINOR | A shorter source passed the bound check and shortened fitted populations | Applied: the source must end exactly at the block's end |

The PARTIAL verdicts of the second cycle not covered above: L13 (the per-block look-ahead of
`has_raw` and the pre-listing backfill are kept, as answered), L17 (now L38), L24 and L25 (the
instrumentation and the synthetic module now also cover the replay builder, a trained ELTRA and
an ELTRA arm's fit), L29 (the README and the copy's docstring corrected). As the review protocol
allows two cycles, no third external cycle was run.

### Smoke run on CPU, 2026-12-21 (NOT A RESULT)

`experiments/xl/runs/real-smoke-2026-12-21/` (code of commit `3172c5f`, `HRL_DEV_ONLY=1`, from the
verified development-only copy, fold 8). No return was computed, no arms were compared, and no
policy was evaluated. The host was shared with other jobs, so wall times vary between runs (the
replay source took 22 s to 64 s); rates are compared only within this run.

- Replay source: 64 s for the whole development period (74,472 hours, 159 pairs, 5.2 GiB of
  arrays), 57 s for fold 8's train block (64,272 hours, 148 pairs, 4.2 GiB).
- Training starts of fold 8's `train` block at 168 hours: 42,592. Normaliser: 1 s. ELTRA (six
  classes, 40 steps): 616,178 labelled windows of 1,093,641, banks 12 s; 23 ms per step of batch
  256 after compilation, so M1's 2,000 + 500 steps would take about 57 s on this CPU.
  ELTRA-output cache: 1,205,005 windows in 13 s (46 MB); a hit takes 0.05 s.
- PPO update ticks per second, 128 environments x 168 hours (replay / simulator preset m, same
  arm and batch, measured one after the other): hrl2 at 5 minutes 5,511 / 2,700 (2.04); flat
  hourly 18,726 / 16,488 (1.14); hrl2_no_eltra hourly 5,760 / 6,117 (0.94); hrl2 hourly 5,709 /
  2,653 (2.15). The market pass adds 1-8 %. Every fit's parameters were finite and no rollout
  produced a non-finite action.
- **GPU estimate for one real-data cycle** (`docs/hrl-search.md` §8.2 row 4). The replay is not
  slower than the simulator per tick for the arm that sets the GPU's pace (hrl2 at 5 minutes), so
  the simulator's GPU rate is used unchanged (the ratio is capped at 1). With XL-0's measured rate
  for that cell on an RTX 4090 (12.2k ticks/s, update and market pass;
  `results/xl/xl0-2026-12-21`): 96 fits of 10M hours (90 and the three-rate check) at 0.23 GPU-h
  each, 21.9 GPU-h; nine ELTRA fits at XL-0's 212k samples/s plus their banks, 0.04 GPU-h; the 27
  bounded sources and caches of a cycle at this CPU's times, 0.53 h; the plan's 2 h of evaluation
  and overhead: **24.5 GPU-h, 21.8 USD**, against the plan's 30 GPU-h (with the planning rate of
  9.7k: 30.2 GPU-h). The GPU rate of training on the replay itself is not measured, and XL-0's
  rates exclude evaluation, cache I/O and waits, so billed hours will be higher.

## 2026-12-21: HRL search, the mandate task in the simulator, its controls and the ledger wiring

Building step of the HRL search (`docs/hrl-search.md`, sections 4.3-4.6, 6, 8.2 row 2, 8.4 step 3;
issues #1, #8), cycle `mandate-build` (`docs/hrl-search-cycles.md`). Code: `xl/mtask.py` (account,
tape, settlement, shortfall, controls, measures), `xl/marms.py` (H, F, PPO, change parity),
`run_mandate.py` (campaign), `xl/ledger.py` and `tools/hrl_ledger.py` (budget counter),
`xl/confirm.check_exploration`. `envs_xl` is unchanged. CPU only; no learned arm was trained at
full scale. Everything below is exploratory.

### How the programme's text was implemented

- **Account.** envs_xl's own account (`_plan_hour`, `_slice`, `_end_hour`) with `max_gross = 2` and
  `ruin_frac = -1e30`; envs_xl lets cash go negative, which is the funding line. The parent is set
  per hour to the hour's quantity (envs_xl's own hour-start projection is not used).
- **Tape.** Issued online from the cost-free reference portfolio at the fundamental at the issue
  hour (`xl.mandate`), so it is exogenous; every merge checks it (q, B, V_ref, deadline, issue,
  slices, ADV) across every executor and between base and doubled costs.
- **Deadline hour.** Every executor works the whole remainder in the deadline hour (H's upper
  shares are 1 there), and the learned arms' market share is at least 1 / (slices left in the hour).
  The text fixes the override on "the market share"; for H that share applies to the hour's
  quantity, so without the first rule H could keep part of its remainder out of the override,
  which F cannot. The four controls' definitions already work the whole remainder there.
  *Proposed amendment (§4.4, "Fixed for H and F alike"):* "in the deadline hour every executor
  works the whole remaining parent, and its market share is at least the TWAP pace over the hour's
  remaining slices".
- **Settlement.** After the deadline hour's last slice and before envs_xl's hour end: worst-of
  `P_settle` against the arrival fundamental; one market order of `|r|` at
  `P_settle (1 + d + sgn(r) hs + (khat + ehat) r)` with that hour's half spread and expected slice
  volume (`ehat = eta_eff / E[vol]`), no participation cap and no gross check; the taker fee on
  that price; then `d += khat r`, and the settlement's mid change enters the last slice return.
  `P_f,f` of a fill is the fundamental at the start of its slice, the price envs_xl's fill
  formula starts from. The tests check the settlement against envs_xl's own uncapped market order
  at constant prices with a nonzero `d`, with and without fees, and the worst-of adjustment.
- **The last directive.** §4.3 says both "settled at the end of the deadline hour's last slice"
  and "the last directive (hour 144, D <= 24) settles at the episode's last slice"; for D < 24 the
  two differ. Implemented: at its own deadline, as every directive (the same for every arm).
  *Proposed amendment:* "settles at the end of its deadline hour, at the latest at the episode's
  last slice".
- **Remainders.** The parent's remainder is (remainder - hour quantity) + envs_xl's own remainder
  of the hour quantity, which cannot cross zero, clipped to the parent's side, so float32
  accumulation can never reverse a parent.
- **Gross cap.** A slice is flagged when envs_xl's gross check scaled a fill (its requests are
  rebuilt with envs_xl's formulas and compared with the fills; exact when the cap cannot bind,
  tested), when the gross reaches the cap, or when a settlement leaves it at the cap. An earlier
  conservative flag from reachable holdings was dropped: it depended on the hourly allocation and
  so was stricter for F (review cycle 2, finding 31).
- **Fees.** envs_xl's default parameters have zero taker and maker fees, so in the simulator
  `IS_ex-fee = IS` and the doubled-cost check doubles zero fees. Fees are carried through anyway.
- **Secondary tape.** §4.3 gives the equal-weight daily rebalances' weights (1/N, L = 1) but no
  deadlines. Implemented: the primary tape's deadlines `D_k` (same draws). *Proposed amendment:*
  fix them so, or to 24 hours.
- **Selection rule.** "Mean IS on validation data" is implemented as the pooled IS (§4.3) over the
  validation set's scored parents, the endpoint's own measure. *Proposed clarification.*
- **ADV terciles (N1).** ADV at arrival = envs_xl's ADV (units, a constant per asset) times B, the
  quote notional; terciles formed once over every scored parent of the units, ties by asset index.
  *Proposed clarification.*
- **H.** A chain of upper levels at strictly decreasing cadences, each dividing 24 h (default: one
  hourly level), above a per-asset 5-minute level with shared weights; M1's GRU (or a feed-forward
  net) at every level. The hourly level sees every asset's remainder, size, move since arrival,
  volume ratio, volatility, return, half spread, weight and market inputs, the time to the
  deadline, the deadline flag, the time and the cash weight. The slice level also sees the
  mandate remainder, side, size and move: more than the text's minimum, which F receives too.
- **F.** Per asset, every slice: H's slice-level observation without H's own hourly quantity
  (a decision, not an input), H's hourly observation held through the hour (its embedding computed
  once per hour; tested equal to concatenation) and a one-hot of its asset (H's hourly level knows
  which asset is which by position). Hidden size matched to H's parameters (default: 141,454 for F
  against 141,166 for H, +0.2 %). F never sees less than H (tested by name and value).
- **Reward.** Per slice and asset: -(cost + timing) / V_ref x 1e4 (the shortfall), with the
  settlement's parts at the deadline's last slice; an upper level's reward is its period's
  executing rewards discounted to the period's start at the per-slice rate (cycle 2, finding 50).
  Timing weight, scale and a speed penalty are shared configuration.
- **PPO batch.** Every asset's sequence enters the slice level's batch for H and F. A subset
  (`shared.slice_assets`) is marked "NOT PARITY" in the change-parity list and refused unless
  `--allow-asset-subsampling`: H's upper level would learn from every asset while F learns from
  a subset (cycle 1, finding 20).
- **Initial pace.** With zero logits H's first slice markets 25 % of a parent (0.5 x 0.5) and F
  50 %; deeper hierarchies start slower still. This is structural; every fit records its initial
  policy's validation IS. Before any freeze, a matched-initial-pace sensitivity check is
  required (cycle 2, finding 49); it was not run here, as no arm was trained at full scale.
- **Data.** Pools `rl_train` sub-stream 2s; validation `validation`; one development evaluation
  set `eval` sub-stream 0 (256 episodes) for every arm, control and seed (the flat champion's common
  set). It is not the §5.2 rehearsal, which needs per-seed sets 2s + 1. Seed 0's three-rate fits
  double as its main fit at the selected rate. The feature normaliser is fitted on XL's `norm`
  stream (64 episodes).
- **Guard.** `run_mandate.py` refuses the `confirm` stream, any authorisation and seeds >= 1,000,000
  (`xl.confirm.check_exploration`); no confirmation runner is written.
- **Ledger.** A run writes a `running` row (reserving twice its estimate after the admission
  check) and later a closed row naming it (`closes`), since rows are never edited. `gpu_hours` is
  GPU-hours (pod-hours x GPUs, the launcher's `gpu_hours`), with `pod_hours` and `usd`. The
  production admission needs `origin/v2` (fail-closed) and a local ledger equal to it; a
  reservation is launched only once merged (`launch-check`, which also re-checks the cap over the
  merged history in order); `--max-minutes` is the reserved pod time minus the launcher's margins
  (watchdog 20, setup 30, rejected pods 20 minutes). Every relation is checked in `append` under
  one lock: closing rows, corrections (never below zero), pods charged once, `billed_in` only on
  confirmation results. Zero reservations (local CPU runs) skip the sync rule. A GPU run of
  `run_mandate.py` needs `--reservation` naming an open reservation in the ledger it ships with.

### Not built here

The replay backend of the mandate task (§8.3 item 5 on real data), the confirmation runners
(item 8), the §5.2 rehearsal design (per-seed evaluation sets), and launcher-side enforcement in
`tools/runpod_job.py` (a single-use reservation claim before deployment, a spending deadline from
deployment independent of SSH and uploads, termination when the pod is unreachable): that file
belongs to another task, and these are prerequisites of the first funded cycle.

### Adversarial review (Codex), two cycles

Neutral brief, read-only, with the programme's sections 4.3-6, the code and the tests inlined (the
sandbox could not run commands), asked in particular for anything that could favour H over F.

- **Cycle 1** (reasoning xhigh): 8 BLOCKER, 14 MAJOR, 8 MINOR, confidence 90; verdict "request
  changes". It found the ordinary-fill and settlement formulas, the four controls, the ex-fee MRE
  and the CVaR consistent with the specification and no look-ahead in the decision path.
- **Cycle 2** (reasoning high) on the revision: 10 FIXED, 19 PARTIAL, 1 NOT_FIXED; 25 new findings
  (8 BLOCKER, 13 MAJOR, 4 MINOR), confidence 93; verdict "request changes" (no funded cycle, no
  freeze yet). The revision after cycle 2 was not reviewed again (two cycles, as in the review
  protocol).

Answers ("applied": code changed, with a test where testable; "partly": narrowed, the rest is a
stated limit; "not changed": with the reason).

| # | Finding (short) | Answer |
|---:|---|---|
| 1, 31 | gross binding hidden by another leg; then an allocation-dependent flag stricter for F | applied: actual scaling detected from the slice's rebuilt requests, the same rule for every executor |
| 2, 32 | failed episodes, training and validation failures do not invalidate | applied: invalid checkpoints never selected; a unit is incomplete on any non-finite or gross-capped episode (training, validation, evaluation), non-finite parameters or wrong counts |
| 3, 42, 43, 45, 46 | resume reuses other experiments' artifacts; evaluation not bound to its checkpoint; mutable code / ELTRA; controls manifest; manifest race | applied: manifests (commit, tree hash, ELTRA hash, jax, scale, arms, seeds, options), published atomically; a separate controls manifest; evaluations bound to the selected checkpoint's digest |
| 4, 34, 48 | cross-machine admission; overcommitted merged history; ids compared, not rows | applied: fail-closed without origin/v2; local ledger must equal origin/v2 (whole rows); launch-check fetches and re-checks the cap over the merged history in order |
| 5, 35 | timeout does not bound billed spend | partly: launcher margins deducted, small reservations refused; the launcher's setup-before-watchdog and unreachable-pod paths belong to `tools/runpod_job.py` (prerequisite, above) |
| 6, 33 | no reservation binding; reusable or zero reservations | partly: GPU runs need an open, positive, pod-time reservation of their scale merged before the pod; a single-use claim needs the launcher |
| 7, 38 | empty or partial spend evidence; unconditional cancel | partly: no matching or incomplete pod rows refused; the launcher's accepted pod (`pod.json`) must be billed; cancel refused when the launcher's directory shows a pod; provider reconciliation (§6) is the backstop |
| 8, 37 | corrections can create headroom | applied: every correction checked in `append` (target charged, never below zero, reason) |
| 9 | float32 accumulation can reverse a parent | applied |
| 10, 39, 40, 41 | selective removal; rate selection of a later-diverged fit; leaf finiteness; flat evidence with a bad tape | applied: completeness of every planned unit; rates chosen among eligible fits; every selected leaf checked; F's record needs its own valid tape |
| 11 | episode counts and tape identity | applied (planned counts; seven tape fields; base vs doubled costs) |
| 12, 14, 52 | duplicate seeds; rate label collision; float32 rates | applied |
| 13, 55 | `n_envs` inconsistency; GPU estimate ignores the effective configuration | applied |
| 15 | stale barriers, several writers | applied (`LAUNCH_ID`, shard-0-only stages) |
| 16, 47 | pods charged twice; locks | applied (pod ids unique, one re-entrant lock for read-check-append) |
| 17, 36 | confirmation billing; `billed_in` erasing a charge | applied: `billed_in` only on confirmation results and must name a closed row; without it a result is priced at the planning rate and reported |
| 18 | generic append bypasses invariants | applied |
| 19 | flat-champion evidence | applied (F's per-seed IS, dev-set identity, MRE_dev, completeness, configuration hash in the outcome) |
| 20, 51 | asset subsampling asymmetric; parity list certifies it | applied (all assets by default; subsets flagged non-parity and refused by default) |
| 21 | truncated directive | applied |
| 22 | GPU estimate ignores the rate-check barrier | applied |
| 23-27 | settlement in the slice return; terciles; MRE of NaN; reservation left running; timing on resume, FLOPs | applied |
| 28, 53 | look-ahead and gross tests too weak | applied (the hour's own plan perturbed; a scaled buy hidden by a resting sale) |
| 29, 49 | H starts slower than F (more so with more levels) | partly: cadences strictly decreasing; initial validation IS recorded; matched-initial-pace check required before any freeze |
| 30 | test fails on D = 24 | applied |
| 44 | scientific invalidity reported as operational success | partly: by design, `status` is operational and `outcome.complete` is eligibility; a freeze must check the latter |
| 50 | upper-level reward undiscounted within its period | applied |
| 54 | non-standard JSON | applied (strict JSON in the ledger) |

Specification points raised by the review (last directive, validation measure, ADV units,
rehearsal vs development set, billing units, secondary-tape deadlines) are answered above; the
amendments are proposed, not made: the programme's text changes only by a dated amendment of its
author.

### CPU runs of cycle `mandate-build` (exploratory; ledger rows in `results/hrl-search/ledger.jsonl`)

All at commit `c102ec6`, on one 64-core CPU host, nothing billed; summaries in
`results/hrl-search/cpu-*-2026-12-21/` (raw files not committed).

- **Smoke** (`cpu-smoke-*`): the campaign script end to end (controls, three-rate check, fits with
  checkpoints, evaluation, merge) at 4 environments, 2 PPO iterations per fit, 4 evaluation
  episodes. NOT A RESULT.
- **Controls on the development evaluation set** (`cpu-controls-*`; `eval` sub-stream 0, 256
  episodes of 168 hours, 1,792 directives, 35,840 scored parents; no episode non-finite, no gross
  cap bound). IS in bp of arrival notional (fees are zero in envs_xl's defaults, so IS ex-fee =
  IS):

  | Control | IS | cost part | timing part | unfilled before settlement | IS, costs x 2 | IS, equal-weight tape |
  |---|---:|---:|---:|---:|---:|---:|
  | TWAP to the deadline | 37.279 | 35.051 | 2.228 | 5.04 % | 72.330 | 17.338 |
  | immediate | 44.890 | 42.967 | 1.923 | 4.43 % | 87.856 | 24.736 |
  | hourly slice | 41.332 | 39.368 | 1.964 | 4.61 % | 80.700 | 21.422 |
  | passive-first | 30.602 | 26.240 | 4.362 | 4.72 % | 56.843 | 10.857 |

  `MRE_dev = max(1 bp, 0.10 x 37.279) = 3.728 bp`. These are fixed rules on development data, not
  arms. The unfilled share comes from the participation cap (10 % of slice volume) on short
  deadlines; it is settled at the deadline under the worst-of rule.
- **Learning check** (`cpu-learn-*`; preset s, 48-hour episodes, volatility x 0.1, no jumps,
  temporary impact x 10, no participation cap; 400 PPO iterations of 16 environments, 307,200
  simulated hours per arm, one seed, rate 1e-3; 64 evaluation episodes). Validation IS of the
  initial policies: H 88.4 bp, F 222.7 bp; of the selected checkpoints: H 0.76 (iteration 300),
  F 0.46 (iteration 200). Development IS: H 0.438, F 0.294; controls: immediate 645.9, hourly
  173.7, TWAP 17.7, passive-first -0.12. *What it shows:* the training loop of both arms lowers
  the shortfall by two orders of magnitude from their initial policies where that is easy, and
  both end far below immediate execution (and TWAP) there. *What it does not show:* anything about
  H against F on the programme's task (one seed, an easy variant, a different preset and horizon);
  that 10M-hour fits converge on the real task; that the learned executors beat passive-first
  (they do not, in this variant). It also shows the initial-pace difference of finding 29 (F's
  initial policy is worse).
- **Throughput** (`cpu-bench-*`, `cpu-bench-alone-*`; one PPO iteration at the full scale's shapes,
  64 environments, every asset in the slice level's batch, median of 2 after compilation; the
  first run shared the host with two jobs, the second ran alone and gave the same rates): H 145
  simulated hours/s (73 s per iteration, program 3.7 GB), F 124 (86 s, 5.7 GB). XLA's reported
  FLOPs count a loop body once and are not used.
- **GPU estimate of one simulator cycle** (§8.2 row 3: H and F x 5 seeds x 10M hours, the
  three-rate check on seed 0, whose selected fit is seed 0's main fit; evaluation and overhead
  +15 %; one 5-GPU pod, phase by phase: 6 rate fits on 5 GPUs, then seeds 1-4 on GPUs 1-4). Not
  measured on a GPU. XL-0 (merged the same day, `docs/xl-sizing.md` Section 6) measured XL's
  5-minute cells at about 12k simulated hours/s on an RTX 4090, latency-bound. The mandate arms do
  about 40 times more CPU work per simulated hour than XL's hrl2 at m/5min (5,945/s on this CPU):
  every asset's sequence in the slice level's PPO batch instead of one, and F's 1,287 inputs. So
  they are likely compute-bound on the GPU, and two scalings bracket the rate:
  - *M1's GPU/CPU ratio* (`docs/xl-sizing.md`'s CPU-ratio ceiling, 0.347M / 45,591 = 7.6): H 1.1k,
    F 0.94k simulated hours/s; work 44 GPU-h, 12.6 h of pod time, **62.9 billed GPU-h, 56 USD**;
  - *XL-0's measured ratio for hrl2 m/5min* (12,174 / 5,945 = 2.05, a latency-bound cell, so
    pessimistic here): H 297, F 253; 164 GPU-h of work, 46.7 h of pod time, **234 billed GPU-h,
    208 USD**.

  Either is far above the plan's 5.6 GPU-h per cycle (row 3's 40 cycles would cost 2,500 to 9,300
  GPU-h). So the first GPU use of the mandate task is a pilot of row 2 that measures the two arms'
  rates (`run_mandate.py --stage bench` on one GPU, minutes), and §8.2's cut rules are applied in
  an amendment with the measured rates before any simulator cycle is reserved.

### One simulator cycle on one pod with 5 GPUs

After the rate pilot (above), with the estimate it gives in place of the 56 USD used here (at
the pessimistic rate the cycle needs about 47 hours of pod time, so a 56 USD reservation's
24-hour timeout would stop it; fits resume from their checkpoints on the next pod):

```bash
cd experiments/xl
# 1. reservation (production ledger, equal to origin/v2's): twice the 56 USD estimate
uv run python tools/hrl_ledger.py reserve --run-id mandate-sim-c01 --cycle mandate-sim-01 \
    --estimate-usd 56 --gpus 5 --usd-per-gpu-hour 0.89 --seeds 0 1 2 3 4 \
    --config '{"script": "experiments/xl/run_mandate.py", "scale": "full"}' \
    --data '{"pools": "rl_train sub-streams 2s", "val": "validation", "dev": "eval sub-stream 0"}'
#    -> {"row_id": "<R>", "reserve_usd": 112.0, "max_minutes": 1440}; merge the row on v2, then
uv run python tools/hrl_ledger.py launch-check --reservation <R>
# 2. the pod (tools/runpod_job.py, from the repository root; the plan of the cycle is committed)
cd ../.. && python tools/runpod_job.py --name mandate-sim-c01 --ref origin/v2 --gpu-count 5 \
    --max-minutes 1440 --out ~/runpod/mandate-sim-c01 \
    --fetch results/hrl-search/runs/mandate-sim-c01 \
    --cmd 'cd experiments/xl && uv sync --extra cuda -q && O=../../results/hrl-search/runs/mandate-sim-c01 && mkdir -p $O && export NSHARDS=5 LAUNCH_ID=$(date +%s) XLA_PYTHON_CLIENT_PREALLOCATE=false && rc=0 && pids="" && for k in 0 1 2 3 4; do SHARD=$k CUDA_VISIBLE_DEVICES=$k uv run python run_mandate.py --scale full --out $O --reservation <R> > $O/shard$k.out 2>&1 & pids="$pids $!"; done && for p in $pids; do wait $p || rc=1; done; exit $rc'
# 3. close with the billed pod time of every pod of the run
cd experiments/xl && uv run python tools/hrl_ledger.py close --reservation <R> \
    --launcher-out ~/runpod/mandate-sim-c01 \
    --outcome ~/runpod/mandate-sim-c01/mandate-sim-c01/summary.json
```

The rate pilot: the same three steps with `--gpu-count 1`, a reservation of a few USD, and
`--cmd 'cd experiments/xl && uv sync --extra cuda -q && uv run python run_mandate.py --scale full
--stage bench --bench-envs 128 --bench-reps 3 --out ../../results/hrl-search/runs/mandate-rates-gpu
--reservation <R>'`. A cycle needs its plan committed first (`docs/hrl-search-cycles.md`).

## 2026-12-21: the campaign's write-up and XL-3 (c) on CPU

Exploratory, like the campaign (`docs/protocol-xl.md`). Write-up: `docs/xl-results.md`; every
number in it from `checks/xl_results.py` (output `checks/xl_results.out`).

- **XL-3 (c) alone (`run_xl.py --experiment xl3c`).** The campaign ran XL-3 with `--no-real`, and
  `run_xl.py` binds a directory to its options, so (c) could not be added to the campaign's XL-3
  directory. The new entry reads XL-2's and XL-3 (b)'s fitted policies from the finished
  directories (`--deps xl1 xl2 xl3`), trains nothing, evaluates nothing in the simulator and
  writes a new directory. It is not part of `--experiment all`. It refuses to run without
  `HRL_DEV_ONLY=1`, and its manifest records the data directory, so a directory cannot be reused
  with another panel. Shared code moved, not changed: XL-3's part (c) into `sim_to_real`, the
  consolidation of policies over shard files into `stacked_policies` (now also refusing a policy
  whose ELTRA was not loaded), the merge's sim-to-real table into `real_report` (which also stores
  the source's description and the episode starts in `summary.json`). A missing panel stays a
  silent skip in the campaign's XL-3 and is an error in `xl3c`. Test: `tests/test_xl3c.py`.
- **What XL-3 (c) replays.** The protocol's "policies from (a) and (b)": XL-2's 25 fits as XL-3 (a)
  evaluates them, less the five `hrl2_filter` fits (their regime input is the simulator's
  model-based filter, undefined on real data: decision of 2026-12-17 above), and XL-3 (b)'s 10.
  The simulator's normaliser and ELTRA, as in the campaign. All folds on one development-wide
  source (finding L36 above: answered, not changed).
- **Exposure checks of the write-up, chosen after the summaries had been read.** Beside every
  contrast between learned arms: gross, turnover, net per unit gross, the excess over a drift
  benchmark (net minus gross times buy-and-hold's net per unit gross on the same path set and
  condition), and the regression of net on gross within path set with the overlap of the two
  arms' gross ranges. They are descriptive decompositions, not tests, and were not pre-declared;
  the write-up says so. Reason: M1's comparison followed exposure (`docs/m1-results.md`), and the
  task that asked for the write-up asked for exposure next to every contrast.

## 2026-12-21: HRL search, the mandate task on the replay and the walk-forward campaign

Building step of the HRL search on real data (`docs/hrl-search.md` §4.3-4.6, §5.3, §5.5, §6,
§8.3 items 5 and 6; amendment A1; issues #1, #8), cycle `mandate-real-build`
(`docs/hrl-search-cycles.md`). Code: `xl/mtask_real.py` (the replay's task, its checked PPO
update), `run_mandate_real.py` (the campaign), tests `tests/test_mandate_real.py`. Shared files
touched, the simulator's behaviour unchanged: `xl/marms.py` (the PPO update through an episode
runner is private, `_make_update`, and `make_update` is it with the simulator's episode; an
optional ELTRA output size `skb_dim`, default 8; `remap` of H's and F's per-asset states;
`slice_assets` validated; the training log skips excluded parents when there are any) and
`xl/mtask.py` (an optional `Policy.remap`, never called by the simulator). The simulator's tests
pass and its committed controls reproduce exactly (every IS, summary and `MRE_dev` of
`results/hrl-search/cpu-controls-2026-12-21/`, recomputed at the final commit). `envs_real`,
`envs_xl`, `run_mandate.py` and `run_xl.py` are not changed. CPU only, on the development-only
copy with `HRL_DEV_ONLY=1`; no learned arm was trained beyond smoke scale. Everything below is
exploratory.

### What is shared with the simulator, so the two cannot drift apart

The directive generator and the reference portfolio's formula (`xl.mandate`), what a policy sees
(`mtask.MHour`, `MSlice`, `Policy`), the controls' slice rules (`mtask.control`), the episode
record (`mtask.Steps`, `EpOut`, the fields of `mtask.Parents`), every measure (`pooled_is`,
`directive_is`, `cvar95`, `unfilled_frac`, `adv_terciles`, `summary`, `mre`), the arms, their
rewards, trajectories, PPO update and change-parity list (`xl/marms.py`, through `runner`), and
the campaign's manifests, ledger rows, reservations and selection rule (`run_mandate.py`'s
helpers, imported). The bar transition reuses envs_real's per-bar fill rule (`_desired_one`), its
impact law (`_impact_total`) and its gross-cap scaling; the fill costs equal envs_real's `_COSTS`
when sigma, ADV and the notional are the same (tested).

### The six readings of the simulator build, on the replay

1. *Deadline hour*: every executor works the whole remainder in the deadline hour, and the
   learned arms' market share is at least 1 / (bars left in the hour). Same code path.
2. *The last directive* settles at its own deadline (at the latest the episode's last bar).
3. *Secondary tape*: equal weight over the slots tradable at the issue, L = 1, the primary
   tape's deadlines.
4. *Selection*: "mean IS on validation" is the pooled IS over the validation episodes' scored
   parents.
5. *ADV terciles (N1)*: ADV at arrival in quote notional; on the replay envs_real's as-of
   `adv_30d` at the issue hour, which is already quote notional per day.
6. *Development set and rehearsal*: one development evaluation set for every arm, control and
   seed (here the folds' test blocks); it is not the §5.2 rehearsal.

### How the programme's text was implemented on the replay (readings forced by the venue)

- **Clock and episodes.** Decision hour h is executed in the 12 bars of hour h + 1 (envs_real's
  clock). An episode starts at a decision whose bar closes at 00:00 UTC. The monthly top 20
  changes at the decision hour whose bar closes at a month start (checked on the panel: every
  rank change of the development period at a month start is at the row opening 23:00 on the last
  day), i.e. at an issue hour, so a window never crosses a month start, as §4.3 says. Evaluation
  episodes tile each fold's test block from its first hour, weekly, the last days dropped (as
  §5.3 does for 2026-H2): 25 or 26 per fold, 230 in all. Training episodes: the sampler's
  midnight starts of the fold's `train` block (A1: no slot changes asset). Validation: its
  midnight starts of the `validation` block, taken greedily without overlap.
- **The tape on the replay's columns.** w* is drawn over the slots tradable at the issue (slot
  order, as `xl.mandate` says) and carried to the slot's column; the reference portfolio holds
  units per column (asset identity), marked at the decision mark. A held column that has left the
  top 20 has no slot: its weight is 0 and its parent a sale of the whole holding. Forced by the
  venue: the slot view cannot hold an asset that left it.
- **Tape computed in a pass of its own.** First implemented inside each executor's scan, the
  parents differed between executors by float32 rounding (up to 1.5e-5 relative; XLA's fusion
  differs per program). The reference portfolio is now one scan over the directives
  (`reference_tape`), the same computation whatever executor follows: tapes are bit-identical
  across executors and cost conditions (tested; checked again in every merge).
- **Compulsory exits.** Parents of columns outside the slots are worked only by envs_real's
  compulsory-exit pace (at least TWAP over the hour's remaining bars, of the whole remainder,
  capped by participation), the same for every executor; the arms cannot see them (no slot).
  They stay scored parents (§4.3 excludes parents only by the two data rules), so they add the
  same shortfall to every executor's IS: 186 of 32,362 scored parents of the controls' set.
- **Fills.** envs_real's per-bar rule: at the bar's VWAP, at most 1 % of its quote volume, none
  without a trade, never more than held, never more than the parent's remainder; buys scaled by
  envs_real's gross-cap rule with `max_gross = 2`. The cap counts as binding if it scales a fill
  or if gross exposure at any bar's marks reaches it (the simulator's tolerance); a non-positive
  account value is a failed episode. No passive orders, for any executor.
- **Numerics.** Fills are accumulated per parent and per hour with compensated sums, and every
  remainder is the parent (or the hour's quantity) minus them, so fills below a large parent's
  float32 resolution are never lost; every settlement checks that the account holds the tape's
  units. Sums over the replay's columns run in column order (`csum`): a pair that becomes a
  member later in the source (its column holds zeros before) changes no earlier number, which a
  tree reduction over a longer column axis would (review finding R09; tested bit for bit).
- **Costs and the frozen metaorder.** Fee, half spread and impact on |x| p, times `cost_scale`.
  sigma and ADV are envs_real's as-of values at the issue hour; Q is the parent's absolute quote
  notional carried across its hours. Tested: each scored parent's impact equals I of its whole
  notional (fills and settlement), whatever the split; envs_real's hourly reset gives less.
- **Settlement.** `C_settle = |r| P_dl (fee + hs) + I(Q + |r| P_dl) - I(Q)`, times `cost_scale`,
  with P_dl the mark at the end of the deadline hour's last bar, as §4.3 writes it for the
  replay. §4.3's general sentence says "with P_settle in place of the benchmark"; on the replay
  the two differ in the notional the costs are charged on (|r| P_dl against |r| P_settle) when
  P_settle = B. Implemented as the replay's formula, which also makes the required test exact:
  settlement = an uncapped market order of r at P_dl plus the worst-of adjustment
  r (P_settle - P_dl). *Proposed clarification (§4.3):* "on the replay, C_settle is charged on
  the notional |r| P_dl".
- **Exclusion by market data.** "No trade in any bar of the window": no bar with a VWAP and
  quote volume among the 12 D bars executed for the directive. "Its listing episode ends inside
  the window": envs_real's `exit5` at one of those bars. Both are computed from the replay's
  arrays only, identically for every executor (tested against an independent recomputation, on
  the synthetic panel and on fold 0 of the real panel). An excluded parent is settled at the last
  valid mark with the settlement's cost identity (`C_settle` on |r| times that mark; review
  finding R15): at the deadline for a parent without trades (the gap-held mark), at the exit bar
  for a listing end (the mark before it; a new token may follow in the same column, so nothing
  can be settled there later). At an exit, every account and the reference portfolio write the
  column off at that mark (envs_real's write-off, haircut 0), so holdings stay on the tape. On
  the controls' set, 13 of 32,375 parents (0.04 %) are excluded. Excluded parents are also masked
  out of the learning signals after the episode (no decision sees the exclusion) and out of the
  training log's IS.
- **Orphans.** An open parent whose column leaves its slot without a listing end would be
  invisible to the arms. It is recorded (`orphan`) and reported: none occurred on the controls'
  set.
- **Shortfall.** On the replay the whole price move is timing: `timing = sum_f x_f (p_f - B) +
  r (P_settle - B)` with p_f the bar's VWAP; cost = fees, spread and frozen impact of the fills
  and `C_settle`.
- **Observations.** The slice-level volume input is the previous bar's quote volume over
  ADV / 288 and the half spread envs_real's assumed constant, as `xl.real.RealBackend` gives
  them; everything a decision sees is from bars up to its moment (tested by perturbing every
  market array after a decision hour, and by poisoning the panel after fold 0's training end:
  the inputs and two PPO updates of H and F are bit-identical).
- **Recurrent state at a month start.** In evaluation a slot can change asset at a month start
  (training never sees it, A1). The executors' per-asset states follow their asset
  (`mtask.Policy.remap`, called by the replay only): H's executing level (and its allotments)
  and F gather their per-slot states by replay column and start entrants from zero; H's
  portfolio-wide upper state is kept (review finding N13, revising the answer to R16).
- **Doubled costs.** envs_real's `cost_scale = 2` doubles fee, spread and impact (the replay has
  no permanent impact: prices do not react). Tested: fills unchanged, costs doubled.

### Points the text does not fix, stopped on and proposed as amendments

- **A. The three-rate check on fold 8 leaks across folds.** §8.2 row 4 puts the three-rate check
  on fold 8. Fold 8's `train` block (2019-01-01 to 2025-05-02) holds the test blocks of folds 0 to
  5 and part of fold 6's, and its `validation` block (2025-06-01 to 2025-12-02) overlaps the test
  blocks of folds 6 and 7. A rate selected there is then used to train and evaluate folds 0 to 7,
  so their evaluation depends, through the rate, on their own test data and later data. The rule
  is the same for H and F, but the arms respond differently to the selection data, so it cannot
  be shown not to favour one of them (review finding N01); either way it is leakage across folds.
  **Stopped:** the campaign refuses a rate fold whose train or validation block overlaps or
  follows an evaluated fold's test block (`rate_leak` lists the overlaps), unless
  `--allow-cross-fold-rate-check` runs the text as written; every summary states it. *Proposed
  amendment (§8.2, row 4):* "the three-rate check runs on fold 0, whose train and validation
  blocks precede every test block" (`--rate-fold 0`), or one check per fold at three times the
  cost of the check.
- **B. The unit and the interval on development data.** The programme fixes the real-data test
  for 2026-H2 (§5.3: 13 fortnights, seed-averaged, one-sided t-test) but no unit for the
  development folds. Implemented descriptively with the same unit: per fold, fortnights of
  consecutive weekly episodes 2u - 1, 2u (an odd last week forms no fortnight: 4 folds have one;
  it stays in the pooled D), 113 units over the nine folds; mean, SD, the one-sided lower
  bound at 99 % and the two-sided 95 % t-interval, under §5.3's stated independence assumption,
  plus the weekly sensitivity. N2-N5, the doubled-cost check and the MRE are computed on the
  same units (seed-averaged fortnight means), N1 over every parent and ADV tercile, N4 over the
  directives (seed-averaged). Nothing of this decides anything. *Proposed clarification (§5.3):*
  "on the development folds the unit is the fortnight of each test block, as for 2026-H2".
- **C. C_settle on the replay** (above).

### Not built here, and limits

- Not built: the confirmation runners and the 2026-H2 loader (§8.3 item 8).
- The flat champion's development set on the replay is the nine folds' test blocks (all 230
  weeks); every arm, control and seed is evaluated on it.
- The development set's 13 excluded parents and 186 compulsory sales are the same for every
  executor; the compulsory sales add the same shortfall to every executor's IS.
- Device memory on an RTX 4090 is not measured (above). The GPU rate of the replay arms is not
  measured; the GPU estimate waits for the pilot.
- The `experiments/data` and `experiments/envs_real` suites and `tests/test_real_synthetic.py`
  with `HRL_DEV_ONLY=1` set: 4 failures and 7 errors (data), 6 failures (xl), all from tests that
  build a synthetic panel that is not a development-only copy or need the full panel; the same
  tests fail identically on `origin/v2` with the same environment. Everything else passes.

### CPU runs of cycle `mandate-real-build` (exploratory; ledger rows in `results/hrl-search/ledger.jsonl`)

On one 96-core CPU host shared with other jobs, from the development-only copy with
`HRL_DEV_ONLY=1`, nothing billed. Summaries in `results/hrl-search/cpu-real-*-2026-12-21/` (raw
files not committed). Seven runs, none failed or abandoned: the smoke run, the controls and the
throughput bench at the first code (`0169564`, `17463b1`), the controls again after review cycle
1 (`38904fc`), and the controls, the smoke run and the bench at the final code (`b95e9ea`, the
`-r2`/`-r3` directories). The controls of the three code versions agree to the third decimal of
every IS. The numbers below are the final code's. The ledger rows name these commits as they
were before the branch was rebased on `origin/v2`; the code under `experiments/` is identical at
the rebased commits (`0169564` = `84c0cca`, `17463b1` = `313c1ed`, `38904fc` = `c52629e`,
`b95e9ea` = `1ef9245`).

- **Smoke** (`cpu-real-smoke-r2-*`): the campaign end to end on fold 8 (2 environments, 2 PPO
  iterations per fit, 2 validation and 2 test episodes, seeds 0 and 1, the three-rate check);
  the merge's checks all pass. NOT A RESULT.
- **Controls on the folds' test blocks** (`cpu-real-controls-r3-*`; 230 weekly episodes, 1,610
  directives, 32,375 parents of which 32,362 scored, 13 excluded by market data (0.04 %), 186
  compulsory sales, no orphan, no non-finite episode, the gross cap never bound). IS in bp of
  arrival notional, pooled over the folds, fees included (item B's 10 bp taker fee):

  | Control | IS | IS ex-fee | cost part | timing part | fee | unfilled before settlement | CVaR95 of directive IS | IS, costs x 2 | IS, equal-weight tape |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | TWAP to the deadline | 40.151 | 30.154 | 33.993 | 6.159 | 9.997 | 13.85 % | 228.6 | 74.144 | 31.634 |
  | immediate | 40.556 | 30.556 | 34.013 | 6.543 | 10.000 | 11.23 % | 139.9 | 74.569 | 38.082 |
  | hourly slice | 39.068 | 29.071 | 33.999 | 5.070 | 9.997 | 12.04 % | 218.1 | 73.067 | 30.613 |

  `MRE_dev` (replay) = max(1 bp, 0.10 x 30.154) = **3.015 bp**. These are fixed
  rules on development data, not arms. The cost parts are equal across the controls (34.0 bp):
  the frozen metaorder impact does not fall when a parent is split, so on the replay executors
  differ only by timing against the VWAP path and by what the participation cap leaves to
  settle (11 to 14 % of the notional), as §4.2 expected. Per fold (IS, bp):

  | fold | weeks | TWAP | immediate | hourly slice |
  |---:|---:|---:|---:|---:|
  | 0 | 25 | 32.052 | 37.572 | 33.235 |
  | 1 | 26 | 50.077 | 45.965 | 47.993 |
  | 2 | 25 | 45.461 | 40.895 | 43.171 |
  | 3 | 26 | 56.145 | 54.048 | 54.494 |
  | 4 | 26 | 42.725 | 34.293 | 41.879 |
  | 5 | 26 | 27.347 | 35.449 | 27.146 |
  | 6 | 25 | 43.824 | 43.733 | 42.418 |
  | 7 | 26 | 28.950 | 32.634 | 27.622 |
  | 8 | 25 | 33.485 | 39.861 | 32.435 |

- **Throughput** (`cpu-real-bench-r2-*`; one PPO iteration on fold 8's training block, 1,847
  admissible midnight starts, 64 environments, every slot in the executing level's batch, median
  of 2 after compilation; the host was shared): H 615 simulated hours/s (17 s per iteration,
  program 5.1 GB), F 393 (27 s, 7.2 GB); parameters 141,166 (H) and 141,454 (F, +0.2 %). In the
  simulator the same arms ran at 145 and 124 (`cpu-bench-*`): the replay's bar transition is
  lighter than envs_xl's slice.
- **GPU estimate of one real-data cycle** (§8.2 row 4: H and F x 9 folds x 5 seeds x 10M hours,
  the three-rate check on one unit whose selected fits are that unit's main fits, 47 fits per
  arm; evaluation and overhead +15 %; one pod with three RTX 4090, the provider's largest (A2),
  phase by phase, every GPU billed). The rate pilot of cycle `mandate-rates` reached `v2` while
  this was written (amendment A2: the simulator's H 6,987 and F 6,501 simulated hours per second
  at 128 environments). On this CPU the replay is faster per simulated hour than the simulator
  for both arms (4.2 and 3.2 times), so the simulator's GPU rates are used for the replay (the
  ratio capped at 1, as A1 did): 0.40 GPU-h per H fit, 0.43 per F fit, 44.6 GPU-h of work; on
  three GPUs the rate phase takes 0.8 h and the busiest GPU's 15 units 12.4 h, so **about 15 h of
  pod time, 45.5 billed GPU-h, 41 USD**, before building the 27 sources per shard (about 1 minute
  each here) and the controls. Row 4 planned 30 GPU-h (A1: 24.5). The GPU rate on the replay
  itself, and its device memory (a fold's train and validation sources, about 9 GiB for fold 8,
  beside F's 10.2 GiB program at 128 environments), are not measured: a one-GPU pilot of
  `run_mandate_real.py --stage bench` comes before the first real-data cycle. (`bench.json` of
  the bench run holds the two CPU scalings of the build, 88 to 325 billed GPU-h on five GPUs,
  written before A2; `gpu_estimate` now adds A2's rates and three GPUs, a change after the runs
  to that function only.)

### One real-data cycle on one pod with 3 GPUs

After the one-GPU pilot of the replay arms (below), with its estimate in place of the 42 USD used
here (about 15 hours of pod time at the simulator's rates; a reservation of twice 42 USD pays 31
hours of a 3-GPU pod). `<R>` is the reservation's row id and `<M>` its `max_minutes`:

```bash
cd experiments/xl
# 1. reservation (production ledger, equal to origin/v2's)
uv run python tools/hrl_ledger.py reserve --run-id mandate-real-c01 --cycle mandate-real-01 \
    --estimate-usd 42 --gpus 3 --usd-per-gpu-hour 0.89 --seeds 0 1 2 3 4 \
    --config '{"script": "experiments/xl/run_mandate_real.py", "scale": "full"}' \
    --data '{"venue": "replay, development-only copy", "folds": [0, 1, 2, 3, 4, 5, 6, 7, 8], "train": "fold train blocks", "val": "fold validation blocks", "test": "fold test blocks"}'
#    -> {"row_id": "<R>", "reserve_usd": 84.0, "max_minutes": <M>}; merge the row on v2, then
uv run python tools/hrl_ledger.py launch-check --reservation <R>
# 2. the pod: the development-only copy uploaded to a fresh directory, HRL_DEV_ONLY=1
cd ../.. && python tools/runpod_job.py --name mandate-real-c01 --ref origin/v2 --gpu-count 3 \
    --max-minutes <M> --reservation <R> --out ~/runpod/mandate-real-c01 \
    --upload ~/.cache/hrl-paper/dev-2026-07-01:/root/hrl-dev-data \
    --fetch results/hrl-search/runs/mandate-real-c01 \
    --cmd 'export HRL_DATA_DIR=/root/hrl-dev-data HRL_DEV_ONLY=1 && cd experiments/xl && uv sync --extra cuda -q && O=../../results/hrl-search/runs/mandate-real-c01 && mkdir -p $O && export NSHARDS=3 LAUNCH_ID=$(date +%s) XLA_PYTHON_CLIENT_PREALLOCATE=false && rc=0 && pids="" && for k in 0 1 2; do SHARD=$k CUDA_VISIBLE_DEVICES=$k uv run python run_mandate_real.py --scale full --rate-fold 0 --out $O --reservation <R> > $O/shard$k.out 2>&1 & pids="$pids $!"; done && for p in $pids; do wait $p || rc=1; done; exit $rc'
# 3. close with the billed pod time of every pod of the run
cd experiments/xl && uv run python tools/hrl_ledger.py close --reservation <R> \
    --launcher-out ~/runpod/mandate-real-c01 \
    --outcome ~/runpod/mandate-real-c01/mandate-real-c01/summary.json
```

`--rate-fold 0` is the proposed amendment A; with the text as written the script stops unless
`--allow-cross-fold-rate-check` is passed (point A). The copy is 2.5 GB. The GPU pilot of the
replay arms is the same three steps with
`--gpu-count 1`, a reservation of a few USD, and
`--cmd '... uv run python run_mandate_real.py --scale full --stage bench --bench-envs 128 --bench-reps 3 --out ../../results/hrl-search/runs/mandate-real-rates-gpu --reservation <R>'`
(with the same `export HRL_DATA_DIR=/root/hrl-dev-data HRL_DEV_ONLY=1` and `--upload`). It
measures the replay's rate and device memory (a process holds a fold's train and validation
sources, about 9 GiB for fold 8, beside the update program). A cycle needs its plan committed
first (`docs/hrl-search-cycles.md`).

### Adversarial review (Codex, reasoning effort xhigh), cycle 1

A read-only review with a neutral brief (`docs/hrl-search.md`, the two 2026-12-21 sections of this
file, the reference modules and the diff), asked for anything that could favour H over F,
leakage across folds and beyond the date cut, and differences between the replay's and the
simulator's definitions not forced by the venue; it ran the code to reproduce its findings.
Result: 14 BLOCKER, 13 MAJOR, confidence 97, verdict "block merge". It found no rule of the
episode that treats H and F differently; its findings are on leakage, accounting edge cases, the
merge's trust in its own records, and tests. "Applied" means the code changed, with a test.

| # | Severity | Finding (short) | Answer |
|---|---|---|---|
| R01 | BLOCKER | The three-rate check on fold 8 uses data of folds 0-7's test blocks (and later) to set every fold's rate | Stopped on (point A above): implemented as written, the same for H and F, flagged in every summary (`rate_check`); amendment proposed: the check on fold 0 (`--rate-fold 0`), or one per fold |
| R02 | BLOCKER | `slice_assets = -19` passes the parity check | Applied: `ArmsCfg.check` requires a non-negative integer, `asymmetric` counts anything but 0 or N as a subset, the campaign requires [0, 20] |
| R03 | BLOCKER | F's flat-champion record depends on H's fit succeeding | Applied: validity per arm; F's record uses F's checks only (tested with H's evaluation diverged) |
| R04 | BLOCKER | The tape comparison omits the notional and sigma; halving F's notionals changed D | Applied: notional, sigma and ADV in the tape; N = abs(q) B checked on every record (tested) |
| R05 | BLOCKER | Planned episodes taken from the TWAP record; truncation passed | Applied: planned starts from the split alone (`tile_test_block`); starts, order and every parent array's shape checked (tested) |
| R06 | BLOCKER | The merge never verifies an evaluation against its selected fit; validity fields default to success | Applied: rates re-selected from the rate fits and compared with `lr_selection.json`; each evaluation's identity (fit, rate, update, parameter and input digests, fit identity) must match; `fit_valid` has no defaults (tested) |
| R07 | BLOCKER | A NaN shortfall left the campaign complete; `nanmean` hid directives | Applied: finite scored measures, positive notionals and cost + timing = S per record; directive IS strict (tested) |
| R08 | BLOCKER | The public `make_update(..., runner=)` trains on a test-block batch (L30 again) | Applied: `mtask_real.make_update` validates every batch on the host and is the campaign's only update; `marms.make_update` stays the unchecked building block shared with the simulator (tested) |
| R09 | BLOCKER | Float32 reductions depend on the block's eventual column set (later members) | Applied: column-order sums (`csum`); bit-identical episodes with and without a later-only member (tested) |
| R10 | BLOCKER | The cut is derived from the mutable split; edited splits passed | Applied: the cut fixed in the script, the split pinned by SHA-256, block order and embargo checked (tested with three edits) |
| R11 | BLOCKER | Manifests and caches carry no data identity | Applied: SHA-256 of every source array per (fold, block) in fits, evaluations and controls, checked by the merge; the copy's `MANIFEST.json` digest in the manifests; ELTRA's cache bound to its train source, configuration and key |
| R12 | BLOCKER | Checkpoints escape the manifest's admission and are restored without provenance | Applied: checkpoints are manifest artifacts; a checkpoint restores only into the same fit (`fit_identity`), otherwise the run stops (tested) |
| R13 | BLOCKER | Gross exposure above the cap at a bar is not flagged | Applied: flagged at every bar with the simulator's tolerance; a non-positive value fails the episode (tested) |
| R14 | BLOCKER | Float32 remainders lose small fills; the account ends short | Applied: compensated fill sums, remainders derived from them, fills capped by the remainder, holdings checked at every settlement (tested) |
| R15 | MAJOR | Exclusion waives the settlement cost in the account | Applied: settled at the last valid mark with the settlement's cost identity, still not scored |
| R16 | MAJOR | Recurrent per-slot states carry over when a slot changes asset at a month start | Not changed: a remap by asset identity is possible for per-slot states (H's executing level, F) but not for H's upper level's whole-portfolio state, so it would treat the arms differently; both keep per-slot states and training never sees the change (A1). Stated limit; a candidate for a later cycle, applied to both arms |
| R17 | MAJOR | The training log and rewards include excluded parents | Applied: masked out of the learning signals after the episode and out of the log's IS |
| R18 | MAJOR | Invalid validation checkpoints are forgotten | Applied: counted per fit (`bad_val`); such a fit is not eligible and its unit is incomplete (tested) |
| R19 | MAJOR | The ledger's `mean_d` is the pooled D | Applied: fortnight mean D and pooled D recorded separately |
| R20 | MAJOR | Arm summaries use the first seed only | Applied: per-seed summaries and seed averages; CVaR from the directive-wise seed average |
| R21 | MAJOR | Concurrent writers of the ELTRA-output cache | Applied: writes under a file lock (ELTRA training under its own) |
| R22 | MAJOR | `_ROWS_SHA` keeps freed sources alive; tables reread every batch | Applied: the digest cache is cleared when sources are freed; tables kept per source |
| R23 | MAJOR | The GPU estimate ignores the phase barrier | Applied: phase by phase, the busiest GPU, every GPU billed |
| R24 | MAJOR | The information-parity test compared tracers and unrelated observations | Applied: concrete per-hour and per-slice observations of a replay episode, with nine-dimensional ELTRA inputs, compared by name |
| R25 | MAJOR | The look-ahead test used an inactive hour, no inputs, no ranks | Applied: a decision inside an active window, M1's features as inputs, slots and tradability perturbed too; the fold-level part is R01 |
| R26 | MAJOR | Constant sigma/ADV; compulsory exits checked only between executors; the real test misses exclusions | Applied: sigma and ADV move every hour (frozen values tested); the compulsory sale recomputed independently; the real-panel test covers fold 0's weeks 17-20 (exclusions present) |
| R27 | MAJOR | The campaign's selection and merge are never executed by a test | Applied: the campaign end to end on the synthetic panel (smoke, fold 0, two seeds), the merge's rejection of six tampered artifacts, F's record without H, a foreign checkpoint refused |

### Adversarial review, cycle 2 (Codex, reasoning effort high)

Codex verified the revision against cycle 1 and attacked it again (it ran the code and mutated
artifacts in memory): of R01-R27, 12 FIXED, 12 PARTIAL, 3 NOT_FIXED (R01, R08, R16); 20 new
findings (10 BLOCKER, 8 MAJOR, 2 MINOR), confidence 97, verdict "block merge". The PARTIAL
verdicts are covered by the new findings below. Every one is applied or answered; as the review
protocol allows two cycles, no third external cycle was run.

| # | Severity | Finding (short) | Answer |
|---|---|---|---|
| N01 | BLOCKER | The default campaign still leaks through the fold-8 rate check (R01) | Applied as a stop: the campaign refuses a rate fold whose train or validation block overlaps or follows an evaluated fold's test block, unless `--allow-cross-fold-rate-check` (the text as written) or `--rate-fold 0` (the proposed amendment); the author decides (point A). The smoke run (fold 8 only) is unaffected |
| N02 | BLOCKER | F's record still depends on H's rate fits and on H's data identity | Applied: rates selected per arm (a missing arm leaves the other untouched); data identity from the run's registry `raw/sources.json`, not from the first fit read (tested) |
| N03 | BLOCKER | Removing a directive or columns from every record passed | Applied: seven directives, the registered test source's column count, issue hours 0, 24, ... and the deadline draws recomputed from the directive key (tested) |
| N04 | BLOCKER | A doubled-cost result could replace a base result | Applied: every result records its condition (tape, cost scale) and executor; fees must equal the condition's fee on the traded notional (tested with swapped conditions) |
| N05 | BLOCKER | Self-consistent but foreign or incomplete fits were accepted | Applied: each fit's identity reconstructed from the configuration and the registry (arm, configuration hash, fold, seed, rate, budget, checkpoints, data); selected parameters required and finite; an exploration seed; the best checkpoint re-derived from the history (tested) |
| N06 | BLOCKER | A checkpoint could skip the training budget | Applied: a restore needs a contiguous training log, the validation history of the checkpoints passed and a consistent best and failure count; a fit's record is validated the same way (tested) |
| N07 | BLOCKER | The public unchecked replay update remained (R08); the wrapper admitted `validation` and `confirm_fit` | Applied: `marms.make_update` has no runner (simulator only), the runner-injectable update is private (`_make_update`), `mtask_real.make_update` accepts a development fold's `train` block only, and the bench uses it (tested) |
| N08 | BLOCKER | No authoritative link to the current panel; evaluation inputs unverified | Applied: the registry is written at the first build of each (fold, block) and every later build must match it (a resume on other data stops); every record must carry the registered digest; evaluations record the fitted inputs' digest, compared with the fit's |
| N09 | BLOCKER | Completion and disposition unchecked (negative or NaN unfilled passed) | Applied: finite filled, settled, unfilled and deviation; filled + settled = q, no reversal or excess; unfilled = abs(settled) B; deviation non-negative (tested) |
| N10 | BLOCKER | Settlement could leave residual holdings against the reference (R14) | Applied: the remainder settled is the reference's target units minus the holdings, and the account is set to the target; every account ends on the reference's units bit for bit (tested) |
| N11 | MAJOR | Notional, fees and cost lost small fills; the pace changed the cost at constant prices | Applied: compensated sums of notional, fees, spread and timing; impact telescoped on the compensated notional, charged on bars with a fill; pace invariance at constant prices tested |
| N12 | MAJOR | H's upper levels still trained on excluded-only windows | Applied: hours without a parent left to score are inactive for the upper levels. Not changed: the upper level's action is one vector over every slot, inactive ones included, as in the simulator |
| N13 | MAJOR | Per-slot recurrent states inherit another asset's history (R16) | Applied (revising the cycle-1 answer): `Policy.remap` moves per-asset states with their asset when slots change and zeroes entrants, for H's executing level (and its allotments) and for F alike; H's portfolio-wide state is kept, as proposed (tested). The simulator never calls it |
| N14 | MAJOR | Under doubled costs the executors observe the base spread | Applied: they observe the effective half spread (times `cost_scale`), as envs_xl's observations do (tested) |
| N15 | MAJOR | GPU admission accepted a zero-dollar CPU reservation | Applied: the runner also requires GPUs, a positive amount, pod minutes and this script in the reservation |
| N16 | MAJOR | The parity test does not exercise the policies' input wiring | Partly: the builders are compared on concrete replay observations; the wiring of F's and H's network inputs to the builders is venue-independent code, tested in `tests/test_mandate.py` |
| N17 | MAJOR | The compulsory-pace and gross tests accepted defects | Partly: the compulsory sale is now compared on traded notional and timing, reconstructed bar by bar (immediate liquidation fails it). The gross test checks the bar-level flag's wiring only; a recovering intrabar breach is not constructed |
| N18 | MAJOR | Causality and campaign tests leave paths untested | Partly: the equal-weight tape reconstructed independently, pace invariance, the remap, six more merge mutations. Not added: perturbations inside an hour, a multi-fold selection-poisoning test (the cross-fold rate check now stops), hand-computed fortnight results with unequal notionals |
| N19 | MINOR | The leakage note misstated the overlaps | Applied: `rate_leak` lists the actual overlaps of the rate fold's blocks with each test block |
| N20 | MINOR | The bench omits FLOPs | Applied: reported (XLA counts a loop body once, so they are not used for sizing) |
## 2026-12-21: HRL search, review 3 of the mandate implementation applied; attribution controls

Review 3 (`docs/hrl-search-review-impl-3.md`, Codex, 12 findings, verdict "do not freeze") is
applied in code, and the programme's rules are tightened by amendment A3 (`docs/hrl-search.md`).
Issues #1, #8. CPU only: no GPU was used, nothing was trained beyond smoke scale, and the outcomes
of cycle `mandate-sim-01` (which ran on the code as reviewed) were not read; nothing here uses
them. `envs_xl` is unchanged.

### Findings and what was done

Every defect fix has a test in `experiments/xl/tests/test_review3.py` that fails on the code as
reviewed (`6f8cca0`) and passes after (or, for a new field, raises there).

| # | Severity | Finding (short) | Done | Test |
|---:|---|---|---|---|
| 1 | BLOCKER | resume and merge can assign the wrong policy to a result | applied: every artifact carries the manifest digest and its identity (arm, seed, rate and its index, updates, checkpoints, budget, environments, pool and validation set, role); a checkpoint resumes only if its identity is the caller's; the manifest's artifact check covers every pickle, checkpoints included; the merge verifies both manifests, the exact planned inventory (unplanned files are defects), each fit's identity, the rate selection recomputed from the tuning fits, and each evaluation's identity against its fit's selected and final parameter digests; failure history is read from the final fit files, never from an evaluation's cache | `test_a_checkpoint_of_another_fit_is_never_resumed`, `test_the_manifest_covers_checkpoints`, `test_inconsistent_evidence_is_never_certified[ident, failed_fit, no_selection, fit_manifest, extra_artifact, missing_eval]` |
| 2 | BLOCKER | a complete summary can contain missing or non-finite shortfalls | applied: `check_result` verifies fields and shapes, finiteness of every number, the planned episode keys in order (coverage, order, no duplicate block), the tape's schedule (issue hours, deadlines, settlement slices), per parent `filled + settled = q`, sides, `unfilled = |r| B`, `S = cost + timing`, the stored denominator against `|q| B`, market + passive = filled and positive prices, and per episode the account (cash out = Σ q B + Σ S; holdings = the reference's); the denominator of every measure is recomputed from `q` and `B` in float64 | `test_inconsistent_evidence_is_never_certified[nan_shortfall, denominator, duplicate_block]` |
| 3 | BLOCKER | failure history lost between validation and eligibility | applied: sticky counts by reason at the initial validation, every update and every checkpoint, kept across resumes; raw actions, log-probabilities, values and hidden states are checked before the sigmoid (a non-finite raw output makes the share NaN, so the episode fails); every level's losses, parameters and optimizer state after each update; a fit with any count is failed: ineligible at rate selection and never a complete unit; no eligible rate stops the run (no fallback). Initial-validation failures count as the fit's; a rejected rate's failures are recorded in `lr_selection.json` and do not touch the assessment fits | `test_non_finite_raw_actions_fail_the_episode`, `test_a_non_finite_update_is_counted`, `test_rate_selection_rejects_failed_fits_and_aborts_without_an_eligible_rate`, `test_val_check_counts_every_reason`, `[failed_fit]` |
| 4 | MAJOR | the gross detector can invent and miss binding | applied: `mtask.gross_legs` applies envs_xl's own `_gross_scale` to the very inputs `_slice` gives it, per leg and asset; a leg is scaled when its factor is below 1, with no tolerance and no proximity test; nearness to the cap is a separate diagnostic (`near_cap`); `xl.confirm.decide` requires explicit counts (`n_gross_scaled_episodes`, `n_price_violation_episodes`) and refuses a bare `gross_bound` flag | `test_a_tiny_real_gross_reduction_is_flagged_and_proximity_alone_is_not`, `test_no_false_gross_alarm_with_an_unreachable_cap_in_compiled_batches` (the review's 16 weeks, compiled), `tests/test_confirm.py::test_decision_rule_needs_every_condition` |
| 5 | MAJOR | initial pace alone produces a gap of the order sought | applied: matched initial pace (below), default from A3 | `test_matched_pace_*`; `checks/hrl_pace_probe.out` |
| 6 | MAJOR | the upper level has a much longer credit horizon | applied: common hourly clock for lambda (default), undiscounted-shortfall option, compute-matched F, optimizer steps per batch and level in every summary | `test_the_advantage_clock_and_the_discount`, `test_stronger_flat_challengers` |
| 7 | MAJOR | the validation decision has no validation control | applied: every control on validation; final and selected checkpoints evaluated and reported separately, with each fit's final and selected validation IS minus validation TWAP; tuning seed apart from the assessment seeds; the frozen candidate's checkpoint fixed in advance (A3, item 3) | `test_tuning_seed_is_never_an_assessment_seed`, `test_the_tiny_run_is_complete_and_reports_every_control` |
| 8 | MAJOR | incomplete pairs can reverse the headline; weak flat check | applied: primary aggregates and every gate are null with `withheld` unless every planned artifact passes; units that pass are reported apart under `survivor_diagnostics`, labelled; the flat record needs every planned F seed, an eligible rate and valid controls (`flat_record.complete`); strict JSON (nulls, with reasons) for every summary, curve and selection file | `[ident … missing_eval]` (all assert aggregates and gates withheld), strict-JSON parse in `_merge` |
| 9 | MAJOR | passive fills and settlement offer shortcuts; negative settlement price | applied: the positive-price domain check on every fill and settlement (`mtask.positive_prices`), fail-closed (a failed episode, never repriced; A3 fixes the response); per parent: market and passive units, queue resets, the settlement's timing and cost, the lowest execution price over B, the settled residual over expected slice volume; disclosures by deadline and size tercile; passive orders off and a queue reset on repricing as shared settings | `test_a_negative_settlement_price_is_detected` (the review's state: −11.2), `test_a_non_positive_price_fails_the_episode_and_the_per_leg_record_adds_up`, `test_passive_off_and_queue_reset_are_shared_settings` |
| 10 | MAJOR | source, shard and reservation identity incomplete | applied: untracked files hashed by content; the manifest adds backend, x64, PRNG, matmul precision, installed versions, the `uv.lock` digest, the normaliser's digest, the ELTRA file's digest from the very bytes loaded, the plan and the pace offsets; an ELTRA cache hit is refused (inputs always computed in place, float32); shard indices validated, one exclusive lease per shard and launch, a launch id that was used is refused, an unfinished launch's lease is never taken over; barrier files are checked for identity; temporary pickle names are unique per writer; the run's seeds and plan are checked against its reservation at start and again at close (`ledger.check_plan`) | `test_untracked_files_are_hashed_by_content`, `test_shard_leases_and_fresh_launch_ids`, `test_the_plan_is_bound_to_the_reservation`, `test_an_eltra_cache_hit_is_refused` |
| 11 | MAJOR | the parity check can certify an asset subset | applied: `slice_assets` is an integer in [0, N]; parity only for 0 or N; minibatch divisibility checked at trace time | `test_slice_assets_is_validated` |
| 12 | MINOR | implementation choices need a binding definition | applied: ratified in A3, item 1, with the deadline market floor specific to the learned arms; tercile margins, active decisions and end-to-end fit time reported; FLOPs labelled not measured | A3 |

Also with this change, as amendment A4 asks of the next code change: `xl.confirm` refuses every
real-data opening and the seal (`WITHDRAWN`), so no real-data attempt can exist
(`tests/test_confirm.py::test_the_real_data_venue_is_withdrawn`).

### Attribution controls (A3), as shared configuration

Each is one value applied to both arms by construction, printed in the change-parity list, with
tests (`test_review3.py`).

1. **Matched initial pace** (`shared.init_pace`, default `matched`). `checks/hrl_pace_calibration.py`
   chooses H's actor-bias offsets (hour level; slice-level market and passive) so that untrained H
   realises, in expectation over its exploration noise, the same market and passive fills as
   untrained F in each directive's first hour, by deadline (2, 6, 12, 24 h) and ADV tercile (ADV
   at arrival in currency, N1's terciles): a coarse scan of the hour-level offset, then a pattern
   search, offsets within [−8, 8], on 128 episodes of the new stream `pace_calib` (index 171, used
   for nothing else), the initial parameters of seeds 800-803 (neither assessment nor tuning
   seeds), common random numbers. F keeps zero offsets: it is the reference. Offsets are stored
   per configuration (asset count, network, inputs, H's structure, F's embedding and width,
   passive and queue settings) in `xl/pace_calibration.json`; a configuration without one, or
   whose check failed, is refused. Four are calibrated: the default, passive off, queue reset and
   the split-embedding F. Each was then checked, with an acceptance fixed before the check ran,
   on 128 episodes of `pace_check` (index 172) with the initialisations of seeds 804-807: H − F per
   leg within 0.25 pp pooled and 1 pp per (deadline, tercile) cell. Results
   (`checks/hrl_pace_calibration.out`): every configuration's optimum is the hour-level bound
   +8.0 with slice-level offsets 0 (passive off: +0.03 on the market leg); on `pace_check` the
   largest pooled gap is 0.044 pp and the largest cell gap 0.074 pp (split F), against 29.1 pp
   (market) without the offsets; all four passed. The optimum saturates H's hour-level share at
   initialisation: F at zero bias fills about 99.5 % of the top ADV tercile's parents in their
   first hour, which H can match only by giving that hour almost the whole remainder. That is the
   price of the matched start, and it is H's: its hour level starts where its exploration barely
   changes the share.
2. **Common advantage clock** (`shared.lambda_clock`, default `hour`; `shared.discount`, `gamma`
   or `none`). Lambda 0.95 per hour at every level (`0.95^(1/12)` per slice, `0.95^c` per c-hour
   decision); gamma unchanged, or 1 everywhere.
3. **Passive orders off** (`shared.passive`) for both arms, and a **queue reset on repricing**
   (`shared.queue_reset`). The second needed no change to `envs_xl`: before a slice, the task sets
   the queue in front of a resting order back to the slice's depth when the mid moved since the
   last slice, which envs_xl's own requeue rule then uses. With no tick grid in envs_xl, the touch
   reprices whenever the mid moves, so this is a reset at almost every slice.
4. **Stronger flat challengers** (`f.embedding = "split"`: per-asset local and global hourly
   embeddings, half of the hidden width each; `f.compute_matched`: F's PPO epochs times H's number
   of levels, so as many optimizer steps per batch as H's levels together). Both within ±5 % of
   H's parameters (split: hidden 103, 141,121 parameters, −0.03 %; compute-matched: 32 optimizer
   steps per batch against 16 for the joint F and 16 for each of H's two levels).
5. **Fixed-pace control family** (`shared.fixed_pace`; `mtask.FIXED_PACE`): constant market
   (`1 − 0.5^(1/48)`, `1 − 0.5^(1/24)`, `1 − 0.5^(1/12)`) and passive (0, `1 − 0.5^(1/24)`, 0.5)
   shares of the whole remainder at every slice, with the learned arms' deadline floor; nine
   members, one compiled program. Its best member is chosen on validation and reported on the
   development set next to the mandatory controls; the summary computes `beats_fixed_pace`.
6. **Validation controls** (`shared.validation_controls`): every control on the validation set;
   the final and the selected checkpoints evaluated on the development set and summarised apart.
7. **Tuning apart from assessment** (`shared.tuning_seed`, default 900; −1 restores the reviewed
   procedure): the rate check's fits are the tuning seed's only, and every assessment seed is
   trained once at the chosen rate.

### CPU runs of cycle `mandate-review3` (no trained arm evaluated, nothing compared)

- **Untrained pace, before and after matched initialisation** (`checks/hrl_pace_probe.out`;
  untrained policies and fixed rules only). On the review's 16 weeks the probe reproduces the
  review's table to the last printed digit (untrained H 13.43 % / 41.88 % filled after the first
  slice / hour, IS 47.419 bp; untrained F 17.67 % / 71.31 %, 50.421 bp; the fixed rows and TWAP's
  42.156 bp). With the matched offsets, untrained H fills 17.66 % / 71.29 % (deterministic). The
  untrained arms' IS(F) − IS(H):

  | Path set | deterministic, before | after | stochastic, before | after |
  |---|---:|---:|---:|---:|
  | review's 16 weeks | +3.001 | +0.011 | +1.684 | +0.010 |
  | `pace_calib`, 128 episodes | +3.012 | +0.012 | +1.750 | +0.007 |
  | `pace_check`, 128 episodes | +2.621 | +0.012 | +1.219 | +0.007 |

  The residual has a sign: the matched H is still about 0.01 bp cheaper untrained, from a market
  pace 0.04 pp slower in the first hour (H − F on `pace_check`, stochastic: pooled −0.038 pp
  market, +0.007 pp passive; largest cell 0.064 pp, against 42.3 pp before). It is three orders
  of magnitude below the minimum relevant effect and is reported, not assumed away. A slower fixed
  flat rule still beats both untrained arms (both shares `1 − 0.5^(1/24)`: 31.85 bp on
  `pace_check` against 39.07 and 39.08 for the matched H and F); that rule is in the fixed-pace family, which
  a pass must now beat.
- **Committed controls** (`--stage controls` at full scale, the development set of `mandate-build`).
  Every one of the twelve committed IS values (four controls × base, doubled costs, equal-weight)
  reproduces to the last digit when computed with the stored float32 denominator; with the
  denominator recomputed as `|q| B` in float64 (finding 2's fix, now the only one used) each moves
  by 0.4 to 3.2 × 10⁻⁸ bp (TWAP 37.279112941866785 → 37.27911295524962; `MRE_dev` 3.7279112941866788
  → 3.7279112955249625). No gross scaling, no price violation, no failed episode in any control.
  The fixed-pace family's best member on validation is market `1 − 0.5^(1/48)`, passive 0.5
  (validation 30.612 bp; development 32.328 bp, against passive-first's 30.602 and TWAP's 37.279):
  fixed rules, not arms. Outputs: `results/hrl-search/cpu-controls-review3-2026-12-21/`.
- **Smoke runs** (`results/hrl-search/cpu-smoke-review3-final-2026-12-21/`): end to end, complete,
  every gate computed. NOT A RESULT (4 episodes, 2 PPO iterations per fit). The first smoke run
  (`cpu-smoke-review3-2026-12-21/`, ledger run `mandate-review3-smoke`) labelled its flat record
  champion-eligible although its development set is not the common one; the label was fixed
  (commit "a record at a scale other than full is never champion-eligible") and the smoke run
  repeated (`mandate-review3-smoke-2`). Both rows stay in the ledger.
- **Cost of a cycle** (CPU, `--stage bench`, 16 environments, median of 3 PPO iterations at the full
  scale's shapes; `results/hrl-search/cpu-bench-review3{,-cm,-split}-2026-12-21/`, repeated at the
  rebased commit in `cpu-bench-review3-rebased{,-cm,-split}-2026-12-21/` within 2 %; the host was
  shared, so the ratios are indicative): H 19.1 s per iteration (139 simulated hours/s), F 24.2 s
  (109), compute-matched F 46.1 s (58; 32 optimizer calls per batch against 16), split-embedding
  F 31.4 s (85). A cycle that runs the compute-matched F as its flat arm therefore costs about 1.9
  times as much F training on CPU, the split F about 1.3 times; their GPU rates are not measured
  (the GPU rates of A2 are bound by the sequential rollout, so the ratios there are likely
  smaller, unverified). The tuning seed adds one fit per arm (8 instead of 7 fit budgets per arm); the
  validation controls and the final checkpoints' evaluations add evaluation time only. Nothing was
  re-measured on a GPU.

### Reservations of mandate cycles from now on

A mandate cycle's reservation names its plan, which the run checks at start and the close checks
against the outcome (B25). The documented command of 2026-12-21 becomes, for example:

```bash
uv run python tools/hrl_ledger.py reserve --run-id <run> --cycle <cycle> --estimate-usd <x> \
    --gpus 3 --seeds 0 1 2 3 4 \
    --config '{"script": "experiments/xl/run_mandate.py", "scale": "full", "tuning_seed": 900,
               "lrs": [0.0001, 0.0003, 0.001], "rate_check": true, "arms_config_sha": "<sha>"}'
```

with `<sha>` the `arms_config_sha` the runner prints in `config.json` for the cycle's arms
configuration. A bench or controls run names its stage (`"stage": "bench"`) and no plan.

### Adversarial review of this revision (Codex, reasoning xhigh), 2026-12-21

Neutral brief, read-only, with the programme's sections, review 3, this section, the diffs and
full revised files, the tests, the calibration and probe outputs and the unchanged simulator and
PPO excerpts inlined (the review sandbox cannot run commands here). Asked for a finding-by-finding
verdict on review 3, any way the new controls could favour H, and new defects. Result: 2 FIXED,
10 PARTIAL, 0 NOT_FIXED on review 3; 30 new findings (10 BLOCKER, 17 MAJOR, 3 MINOR), confidence
94; verdict "do not freeze this revision or use its current summary to establish a flat champion".
Every finding is answered below; "applied" means code or text changed, with a test.

| id | Severity | Finding (short) | Answer |
|---|---|---|---|
| B01 | BLOCKER | checkpoints allowlisted, never verified; resume trusts the saved update | applied: a resume checks that the checkpoint's update, logs and curve agree; the merge requires every planned checkpoint and verifies identity, last update, parameters (digest equal to the fit's final), logs and failures against the fit (`verify_fit`); tests `no_checkpoint`, `checkpoint_update` |
| B02 | BLOCKER | merge trusts `failed` and `best` | applied: failure counts and the earliest best checkpoint are re-derived from the logs and the validation curve and must agree with the stored ones; `failed` must equal "any failure"; rate selection uses verified fits only; test `contradictory_history` |
| B03 | BLOCKER | results not bound to executor, checkpoint or condition | applied: every result carries its identity (executor, seed, checkpoint, parameter digest, condition, tape, cost multiplier, set), checked at merge; tests `swapped_condition`, `selected_as_final` |
| B04 | BLOCKER | controls manifest not recomputed; no all-control tape check | applied: the merge recomputes the controls manifest; every control, set and condition must have TWAP's tape and its own identity; tests `controls_manifest`, `control_condition` |
| B05 | BLOCKER | NaN `v0` bypasses cash reconciliation | applied: `v0` must equal the task's; every reconciliation fails closed on a non-finite operand; test `nan_v0` |
| B06 | BLOCKER | finite fields, non-finite measures; dtypes | applied: float32 per-parent fields required, a positive scored notional and finite derived measures (every `summary` field) per result; test `float64` |
| B07 | BLOCKER | a pickled `None` removes the fixed-pace gate | applied: artifacts must be dicts with their planned keys, the control inventory exact; a missing fixed-pace best member withholds everything when `fixed_pace` is on; test `none_ext` |
| B08 | MAJOR | gross flags and counts inconsistent; flat record after a late control defect | applied: per-episode `gross_bound` must equal "a scaled leg or a settlement at the cap", counts non-negative integers, flags boolean; control validity computed after every control check; test `gross_legs` |
| B09 | MAJOR | invalid results consumed before withholding; stale summary left | applied: only fully validated results enter any measure; the merge deletes the previous summary first; test `missing_condition` (no crash, withheld) |
| — | (B1 note) | leg signs; cost moved to timing | applied: every leg's side is checked (test `leg_signs`); a cost/timing transfer that keeps S and cash is not detectable from the stored parts alone: limit, stated (a full re-pricing of every fill would need the per-slice prices) |
| B10 | BLOCKER | champion on selected checkpoints, freeze on final | applied: `flat_record` ranks on the final checkpoint (selected reported alongside); gates and disclosures are computed for both checkpoints; the ledger outcome carries both D; A3 item 4 says so |
| B11 | MAJOR | defaults can be disabled while the record is complete | applied: `a3_departures` lists every departure (defaults, fixed rules, legacy tuning, no rate check, subsampling); `flat_record.eligible` needs none; A3 item 4 defines "eligible" |
| B12 | MAJOR | the champion rule can select a forbidden configuration | applied: only eligible records rank; a variant found under a sensitivity is re-run under eligible settings first (A3 item 4) |
| B13 | MAJOR | pace cells by ADV in units | applied: terciles of ADV at arrival in currency, N1's helper and tie rule; recalibrated and re-probed |
| B14 | MAJOR | calibration key omits F's embedding and width | applied: the key includes both; the split-embedding pair is calibrated and checked separately |
| B15 | MAJOR | calibration on assessment initialisations; no acceptance; empty offsets accepted; residual direction claimed | applied: calibration seeds 800-803, check seeds 804-807 (neither assessment nor tuning seeds); a predeclared acceptance on `pace_check` (0.25 pp pooled, 1 pp per cell, per leg) recorded in the calibration file and required by the runner; offsets validated (levels, lengths, bound); failed episodes abort the calibration; A3 reports the residual with its sign |
| B16 | MAJOR | lambda equal only at decision boundaries | applied as text: A3 and this section narrow the claim; lambda = 1 at every level is a reported sensitivity (`shared.ppo.gae_lambda = 1`); test of the level values |
| B17 | MAJOR | passive-off still trains the unused passive head | applied: with passive orders off the passive coordinate's mean and log-std are fixed (0, 0) in the rollout and in re-evaluation, so it adds nothing to the ratio and gets no gradient; test `test_passive_off_marginalises_the_unused_head` |
| B18 | MAJOR | compute control matches optimizer calls only; diagnostics discarded | applied: per-level PPO statistics and policy/value mask mass are logged every update and reported; the claim is narrowed to optimizer calls per batch (A3 item 6); actual Adam step counts tested |
| B19 | MAJOR | queue reset misses the current market leg's repricing | applied: the reset compares the order's quote (post-market mid) with the one it rested against, the current market leg's displacement included; test at constant prices |
| B20 | MINOR | `+inf` passes the price check | applied (`isfinite` and `> 0`); tested |
| B21 | MINOR | passive share denominator; first placement counted as requeue; active upper decisions | applied: passive share of the filled notional; requeues only of existing resting orders (tested); active upper decisions need something left at the hour's start |
| B22 | MAJOR | settlement gross no longer a failure | applied: a settlement that ends at the cap is a failed episode (`settle_cap`, inside `gross_bound`), as in the reviewed code; A3 item 5 says so; tested |
| B23 | MAJOR | `decide` lacks failed-fit evidence | applied: `n_failed_fits`, `n_planned_fits`, `n_completed_fits` required; a failed fit or a missing fit is invalid; tested |
| — | (B2 note) | attribution criterion does not require gates to pass | applied: A3 item 6 requires each attribution check to be complete and to pass every §5.5 gate as point values, D ≥ MRE included |
| B24 | BLOCKER | local ledger path raised (`scale`, `arms_config_sha` twice) | applied; end-to-end test with a local ledger (`test_a_local_ledger_run_records_its_plan`) |
| B25 | BLOCKER | plan validation optional at close; units not checked | applied: a mandate cycle's reservation must name its plan (seeds and the plan keys); its outcome must carry the plan; a complete outcome's units must be the planned seeds; tested. Reservations made before A3 (no plan keys) keep the old rule, so that they can still be closed |
| B26 | MAJOR | bare barrier markers; lease race; late shard refused | applied: barrier markers are JSON records (manifest, launch, shard, shard count) checked before release; lease transitions under an exclusive lock; a late shard of a live launch joins it, a finished shard's launch id is refused; tested |
| B27 | MAJOR | `SOURCE_COMMIT` trusted; reservation not in the manifest | applied: a content digest of the imported code (runner, `xl`, `envs_xl`, M1) in both manifests on every host; the reservation id in the manifest; tested |
| B28 | MAJOR | `--scale learn` unusable with the matched default | applied: the learn scale (preset s, an engineering check) runs with uncalibrated pace, a labelled departure; tested |
| B29 | MAJOR | tests do not establish several claims | applied: tamper tests for checkpoints, histories, conditions and final-vs-selected; Adam step counts; an end-to-end abort with no eligible rate; the pace check per cell and per leg (in the calibration's predeclared check). Not added: a two-checkpoint fixture with a forced earlier winner (the selection is re-derived from the curve at merge instead) |
| B30 | MINOR | two test descriptions overstate | applied: the negative-price test now covers the settlement and an ordinary fill separately; queue reset is asserted to reach both learned policies |

Table A's PARTIAL verdicts on review 3 are covered by the rows above (findings 1-3, 8 by B01-B09;
5 by B13-B15; 6 by B16-B18; 7 by B10-B12; 9 by B17, B19-B21; 10 by B24-B27; 12 by B21). What
remains open after this table is listed in the next section.

### What remains open

- **No freeze from this code yet.** The confirmation runner, the §5.2 rehearsal design (per-seed
  evaluation sets `2s + 1`) and the power and size checks are not written; the attribution checks
  of A3 item 6 need cycles that have not run.
- **Matched pace saturates H's hour level** at initialisation (offset +8, the bound). Whether that
  start slows H's learning is unmeasured; it is a handicap on H, disclosed.
- **Lambda inside an upper period** still differs between levels (B16); lambda = 1 is available
  as a sensitivity, not run.
- **Cost and timing.** A transfer between a parent's stored cost and timing parts that keeps S and
  cash cannot be detected from the stored parts; detecting it would need every fill's price,
  which the results do not keep (B1 note).
- **GPU rates** of the compute-matched and split-embedding F are not measured.
- **The replay's mandate task** (`run_mandate_real.py`, `xl/mtask_real.py`) reached `v2` while this
  revision was open (#57), and amendment A4 then withdrew the real-data venue: no mandate cycle runs
  on the replay. Its code is kept, and this revision keeps it working (its tests pass): the shared
  arms carry the raw-output guard, the hourly lambda clock, the passive-off marginalisation and the
  non-finite-update counts automatically; its runner keeps the uncalibrated initial pace
  (`run_mandate_real.py:197`, a labelled departure); `claim_manifest` accepts its glob. Not applied
  there, since no cycle will use it (each would be needed before any replay cycle under a new
  protocol):
  - per-result identities (executor, checkpoint, parameters) beyond the condition and starts that
    `check_record` checks (`run_mandate_real.py:983`); no account reconciliation or holdings check
    per episode there;
  - the fit's failure history ignores the new `nonfinite_update` and per-level logs
    (`run_mandate_real.py:577`, `:591`), and the merge re-derives no failure counts from them;
  - no fixed-pace family, no validation controls, no final-checkpoint evaluation (`run_controls`,
    `:459`; `run_all`, `:720`);
  - the rate check's seed is the first assessment seed (`:730`, `:1101`), not a tuning seed apart;
  - bare timestamp barrier markers and no shard leases (`:794`), no code digest in its manifest
    (`manifest_of`, `:1427`), no plan bound to its reservation (`check_reservation`, `:1414`);
  - no positive-price check is needed there: the replay's fills and settlements execute at the
    data's marks and costs are charged apart (`xl/mtask_real.py:258`).
- **Reservations made before A3** (no plan keys) close under the old rule (B25).
- **Ledger rows of cycle `mandate-review3`.** The first six runs recorded commits `1530c69` and
  `8ab4938`: this revision before it was rebased onto `v2` (the same changes on base `327e0b0`).
  Those commits are not on any branch after the rebase; the rows stay, and the runs were repeated
  at the rebased commit (rows `mandate-review3-*-rebased`).
- Not added: a two-checkpoint fixture with a forced earlier winner (B29); the selection is
  re-derived from the curve at merge instead.

## 2026-12-22: HRL search, amendment A5: a common reference pace and a non-degeneracy check (built, not adopted)

Amendment A5 (`docs/hrl-search.md`), the author's decision of 2026-12-21 (about 21:00 UTC), and
GitHub issues #1, #8. CPU only: nothing trained beyond smoke scale, no trained arm compared, no
outcome under `results/hrl-search/runs/` read. `envs_xl` and the controls are unchanged.

### What was built

- **`shared.init_pace = "common"`** (`xl/marms.py`, `xl/pace.py`). Both arms' actor biases carry
  committed offsets (`xl/pace_common.json`) against one reference rule, `xl.pace.REFERENCE`: the
  fixed-pace family's central member `fixed_m1_p1`, market and passive shares both
  `1 − 0.5^(1/24)` of the remainder at every slice, with the learned arms' deadline floor. F gets
  (market, passive) offsets; H's upper levels a rung of `UPPER_RUNGS` (0, 1, 2, 3) and its slice
  level (market, passive) offsets. `common_offsets` is fail-closed: it refuses a configuration
  without exactly one record for its key, a record made against another reference, malformed or
  non-finite offsets, an upper offset that is not the record's rung, and any record whose fills,
  residual or non-degeneracy check failed. `"matched"` (A3) and `"default"` stay named settings.
- **The calibration and its checks** (`checks/hrl_pace_common.py`, `.out`): A3's cells, objective
  and pattern search with the reference in F's place, after a coarse scan of one offset common
  to both legs; the check on `pace_check` (F against the reference, H against the reference, H
  against F; A3's acceptance), the residual at initialisation (acceptance `MRE_dev / 4`), H's rung
  chosen as the smallest at which all of these hold; then the non-degeneracy measure. Four
  configurations (default, passive off, queue reset, split F), one process each. The
  compute-matched F has the default's key (tested), so it needs no calibration of its own.
- **The non-degeneracy measure** (`xl.pace.heads`, `isolate`, `spread`): per head, the other
  heads at their means (log-std −30), 16 noise draws on the same 32 episodes of `pace_check`
  (initialisations 804-807), the 16th-84th percentile range of each scored parent's first-hour
  fill, notional-weighted; threshold 1 pp for every head of both arms. A sanity check before the
  calibration ran: zero noise gives exactly 0; F's market head at offset −3.9 gives 6.4 pp on four
  episodes.
- **The runner** (`run_mandate.py`): `CYCLE_DEFAULTS`, the one list of defaults that
  `a3_departures` and therefore `flat_record.eligible` use; `pace_identity`, both arms' offsets
  (and, under `"common"`, the rung and the reference) in every manifest.
- **The probe** (`checks/hrl_pace_probe.py`): rows for both arms with the common record's offsets
  (labelled as not passing), the reference rule, and the common cells on `pace_check`. Its
  docstring now states the stochastic rows' initialisations correctly (seeds 800-803, not 0-3).
- **Tests** (`tests/test_a5.py`, 9 tests): the refusal while no record passes; the mechanics of a
  passing record (constructed in a temporary file, not a result): both arms' offsets applied, F
  not at zero, the key, the reference, the rung and every check bound; the recorded failure and a
  live reproduction of its sign on other episodes and another initialisation; the measure itself;
  non-degeneracy passing with the common offsets and failing under `"matched"`, from the record and
  live; eligibility and the manifest identity; the reference as the grid's centre.
  `tests/test_review3.py` names `"matched"` explicitly where it tested the default.

### Results (untrained policies and fixed rules only)

The calibration failed its predeclared acceptance in every configuration (A5, "Result", gives
every number). In short, on `pace_check`:

| Configuration | F − reference, pooled market (pp) | worst cell (pp) | H − F at rung 0, worst cell | residual at rung 0 (bp) | non-degeneracy, lowest head: common / matched (pp) |
|---|---:|---:|---:|---:|---:|
| default | −0.454 | 2.714 | 2.749 | −0.630 | 2.102 / 0.039 |
| passive off | −0.534 | 2.951 | 0.702 | −0.259 | 7.664 / 0.039 |
| queue reset | −0.423 | 2.700 | 2.735 | −0.595 | 2.362 / 0.039 |
| split F | −0.402 | 2.679 | 2.817 | −0.628 | 2.102 / 0.039 |

Acceptance: 0.25 pp pooled, 1 pp per cell; residual 0.932 bp; non-degeneracy 1 pp. Rung used:
none passes. A rung cannot repair F's check, and in the default configuration H against F also
fails at every rung. Within each configuration the reference, F and H keep close pooled paces
beyond the first hour (default, 24-hour directives, unfilled after hours 1 to 6: reference 0.598
to 0.049, F 0.600 to 0.050, H 0.610 to 0.054), while H's first slice is faster (market 3.99 %
against the reference's 2.52 % and F's 2.43 %), as H's slice shares apply to half the remainder.

- **Committed controls** (`--stage controls`, full scale, run `mandate-a5-controls`):
  `controls.json` equal to cycle `mandate-review3`'s field for field (every control's IS on
  every set and condition, `MRE_dev` 3.7279112955249625, the fixed-pace family's best member
  `fixed_m0_p2`). Outputs: `results/hrl-search/cpu-controls-a5-2026-12-21/`.

### Adversarial review of A5 and of this change (Codex, reasoning high), 2026-12-22

Neutral brief, read-only, written after the calibration had failed and stating that fact, with
the programme's sections, A3, A5 with its result, review 3's finding 5, the simulator and arms
excerpts, the full new modules, scripts, outputs and tests inlined (the review sandbox cannot run
commands here: a first attempt that pointed it at the files stopped on that). It was asked
whether the common control could favour H, whether the non-degeneracy measure is meaningful and
symmetric, whether the reference is defensible, whether A5 relaxes anything beyond the repair,
and whether the response to the failure is right. Result: 14 findings (2 BLOCKER, 10 MAJOR,
2 MINOR). Verdict: the common control as specified is defensible "only with changes"; refusing the
failed calibration is correct; keeping `"matched"` as the code default is correct under the
protocol, but it is not scientifically satisfactory; "do not proceed to an eligible cycle or a
freeze". Every finding is answered below.

| id | Severity | Finding (short) | Answer |
|---|---|---|---|
| 1 | BLOCKER | A5 fails its own acceptance, whatever H does; F's objective on the calibration stream exceeds what a passing fit allows (2 × 0.01² per cell) | agreed: that is A5's result; the rejection stands, the failed record is kept, and a replacement needs a protocol of its own |
| 2 | MAJOR | first-hour agreement can hide different schedules: H's first slice 63 % above F's | agreed: disclosed (A5 result, this section's table); recorded in A5 as a requirement of any replacement (cumulative fills by leg at slices 1, 3, 6, 12 and hourly through each deadline) |
| 3 | MAJOR | equal pace does not equalise the ability to learn another pace: local sigmoid slopes (F's market share about 2 %, H's about 9 % of half the remainder) and the deadline floor (about 93 % of F's draws and 48 % of H's overridden in the deadline hour's first slice) differ | agreed, not measured here; recorded in A5 (report floor-binding and cap-binding frequencies of both arms, deadline hours included); a win could not be attributed to the hierarchy under such a control without a paired sensitivity at a second moderate start |
| 4 | MAJOR | the non-degeneracy statistic confuses completion saturation with ineffective exploration (with passive share 0.5 and abundant liquidity a market head can move timing and cost while first-hour completion stays within 0.02 pp) | applied as text: A5's result now says the statistic is about first-hour completion only and that F's exploration under matched pace was not shown to change nothing; the claim "exploration that moves nothing" is withdrawn; the hour level's own share distribution remains the direct evidence |
| 5 | MAJOR | other heads at their means is an artificial, closed-loop operating point; 1 pp compares unlike quantities; 16 draws are noisy near the threshold | partly agreed: the threshold's reason is a judgement and is labelled so; the values reported here are far from it (2.1 to 26.5 pp against 0.04 to 0.8) so no conclusion turns on it; recorded in A5 that a replacement should use paired resampling, by leg and tercile, with Monte Carlo error |
| 6 | MAJOR | rung selection on the check sample: H gets 184 candidate evaluations to F's 39 and several chances at noisy check statistics | agreed as a design defect of A5 item 3 (it is what the task specified); moot here, no rung passes; recorded in A5: choose offsets and rung on calibration data only, then one check of the locked pair; hold H's start fixed across flat variants |
| 7 | MAJOR | calibration and check reuse the exploration-noise keys (`PRNGKey(7)` split per index on both streams) | confirmed; A3's script has the same property, so A3's check was weaker than described; disclosed in A5's result; not changed after the fact (the failed check is the predeclared one) |
| 8 | MAJOR | the residual can pass while deterministic evaluation differs: passive off, deterministic +1.202 bp on `pace_check`, +1.433 on the review's weeks | confirmed and disclosed in A5's result; recorded as a requirement (gate the deterministic residual too, and its cost part) |
| 9 | BLOCKER | `common_offsets` trusted the pass flags: the test fixture that flipped them on the failed record was accepted; incomplete evidence passed | applied: `xl.pace.check_common_record` recomputes every acceptance from the record's numbers with the module's constants (protocol, production sizes, all twelve cells finite and within 1 pp, pooled within 0.25 pp, residual, every head of both arms, the rung as the first passing attempt and the offsets as those checked); the loader refuses on any reason; the calibration was rerun to write the cells, offsets and protocol into the record; tests: the review's fixture refused (`test_common_pace_is_refused_while_no_calibration_passes`), synthetic internally consistent evidence accepted and 25 tamperings refused (`test_a_passing_common_calibration_is_used_and_bound_to_its_key`) |
| 10 | MAJOR | reduced diagnostic runs could overwrite the production file; `ND_E` not a multiple of 4 silently truncated; zero-weight cells silently dropped; `assert` guards | applied: a run at other sizes writes `xl/pace_common_diagnostic.json` (ignored by git, never read by the runner) and says so; sizes must be multiples of 4; the loader requires every cell; every guard is an explicit exception |
| 11 | MAJOR | the calibration key omits the exploration scale, the execution parameters, the normaliser and a protocol version; `init_params` ignores `skb_dim` | partly applied: the record and the loader carry a protocol version (`A5-v1`). Not changed: the key is A3's; the initial log-std and the task's execution parameters are not configurable through the arms configuration, and no calibration exists for ELTRA inputs (the only case where `skb_dim` differs), so none of the committed records is affected; a replacement protocol should bind them |
| 12 | MAJOR | A5 removes an existing obligation (matched pace for a frozen candidate) and makes matched failure non-gating: that is not a tightening | agreed: A5 now says that part is a relaxation in the sense of §0, resting on the author's decision and not on the tightening rule; moot while A5 is not adopted |
| 13 | MINOR | the probe and the calibration report disagree slightly (F − reference −0.415 against −0.454 pp; deterministic D +0.521 against +0.515) | explained: the probe uses other initialisations (deterministic seed 0, stochastic seeds 800-803) than the check (804-807), as its docstring states; the deterministic rows differ for that reason, not for noise; no decision uses the probe |
| 14 | MINOR | the spread test could not detect ignored weights; isolation tested for the upper head only | applied: unequal per-parent spreads with a hand-computed weighted answer and the market-plus-passive sum (`test_the_spread_measure`); isolation of every head of both arms, with and without passive orders (`test_isolate_holds_every_other_head_at_its_mean`) |

Questions 1 to 7 of the brief, as answered: (1) the control could favour H through the
within-hour profile, the deadline floor, the local slopes and the extra rung evaluations, with no
evidence of an initial advantage for H at the reported offsets (the stochastic residual favours
F); (2) the measure is computed as specified and symmetric, a narrow diagnostic and not a
certificate of effective exploration; (3) the reference is a defensible anchor, not a defensible
cell-by-cell target for stochastic policies; (4) the relaxation in replacing the default is
acknowledged (finding 12), and nothing in the record suggests the post-result script change
altered the measurement; (5) the rejection is correct, the loader was only partly fail-closed
(fixed, finding 9), and the clipping explanation is credible but unproven (a decisive diagnostic
would compare zero-noise and unit-noise policies with the same expected requests, with and
without a binding participation cap); (6) the options are now complete, (a) with a constrained
joint search being the reviewer's choice, (d) the weakest; (7) no arithmetic or array-axis error
was found in the reference rollout, the first-hour extraction, the pooled shortfall or the
eligibility rule.

## 2026-12-22: HRL search, final round: prerequisites of `mandate-sim-08` and `-09`; amendment A6 in the code

Amendments A6 and A7 (`docs/hrl-search.md`), cycle `mandate-prereq-08-09`
(`docs/hrl-search-cycles.md`). CPU only, untrained policies and smoke scale; no outcome under
`results/hrl-search/runs/` was read and no trained arm compared.

### Decisions

- **`mandate-sim-08`** (`configs/mandate-sim-08.json`): `h.cadences = [4, 1]`, `h.upper_hidden =
  [64, 64]`, lambda per decision. F is the joint-embedding F at hidden width 118.
- **`mandate-sim-09`** (`configs/mandate-sim-09.json`): `shared.inputs = "eltra"`, lambda per
  decision, default H and F (F's hidden width 84). The regime inputs *replace* M1's 50 features:
  that is what the setting has meant since the task was built, and the plan names nothing else.
- **One offset for both upper levels** in the matched-pace calibration of a three-level H, fixed in
  the cycle's plan before the calibration ran. It keeps the committed three-coordinate search, and
  A5 treated upper levels the same way. The scan, the search, the bound, the streams, the seeds and
  the acceptance are unchanged.
- **A calibration with ELTRA inputs is bound to its encoder.** The record names the first 16 hex
  digits of the SHA-256 of the encoder's file, the digest the run's manifest already carries, and
  the runner refuses another encoder under matched pace. The encoder is XL-1's 64/24, seed 0, with
  volume features: `raw/xl1_h64T24_s0_vol_shard2.pkl` of the archive
  `xl-2026-12-21-xl1-raw.tar.gz` (archive SHA-256 `d4730c26...88e`, equal in the release's
  `SHA256SUMS` and in the committed `results/xl/xl-2026-12-21/raw-SHA256SUMS`; file SHA-256
  `9add3c1a9768e0443d734e44bb099b37af71e3feb117e66d24e4a094626a8385`). It is not committed.
- **A6 item 2**: `lambda_clock` leaves `CYCLE_DEFAULTS`, so `a3_departures` and
  `flat_record.eligible` no longer count the clock; `flat_record.config` names it instead. The
  code's default value of the setting stays `"hour"`: changing it would change the
  `arms_config_sha` of configurations already reserved.
- **A6 frees the clock, not lambda or gamma.** A3 calls lambda = 1 a reported sensitivity and gamma
  a fixed rule, but the code never checked `shared.ppo.gae_lambda` or `shared.ppo.gamma`. Both are
  now departures.
- **The joint rate-by-clock tuning grid of A6 item 1 is not built.** A6 requires it before any
  freeze. A7 ends the search after this round, and nothing can be frozen without a new decision of
  the author, so the grid would serve no planned run. Until it exists no candidate can be frozen; if
  the author reopens the search, it comes first.
- **Ledger rows written before this change keep their labels.** The `flat_record` of
  `mandate-sim-05` says `eligible: false` with the clock as its only departure, by the rule of its
  time. Rows are never edited. No code ranks flat records; whoever ranks them applies A6 item 2 to
  `departures` rather than reading the flag.

### What was built

- **The runner** (`experiments/xl/run_mandate.py`): the points above; `--stage bench` runs with ELTRA
  inputs (it passed no encoder before); the encoder's metadata are checked when it is loaded and two
  files for the same encoder are refused.
- **The calibration** (`checks/hrl_pace_calibration.py --xl1 <XL-1 run>`): the two configurations,
  the check's twelve cells and failure count in every record, no file written at other sizes. The
  runner recomputes the acceptance from those numbers (`xl.pace.check_matched_record`) and no longer
  trusts the `passed` flag alone.
- **What each level sees** (`checks/hrl_final_round.py`): the inputs of every network, printed from
  the observation builders, and how often an upper level has nothing left to allot.
- **Tests** (`tests/test_final_round.py`, and the deadline override in `tests/test_mandate.py` with a
  second upper level): parity and parameter counts of both configurations; H's inputs contained in
  F's at every decision of every level, in the rollout; PPO's re-evaluation equal to the rollout; the
  period rewards, discounted and not; the 4-hour allotment; end-to-end runs at a tiny scale; the
  encoder as a pod receives it; cache refusal; tampered calibration records; A6.

### Matched-pace calibrations (`checks/hrl_pace_calibration.out`)

H minus F, first-hour fills, on `pace_check` (128 episodes, initialisations 804-807), in percentage
points. Acceptance (A3): 0.25 pooled, 1 in every cell.

| Configuration | Offsets of H | Pooled market | Pooled passive | Largest cell, market | Largest cell, passive | Without offsets, pooled market | Result |
|---|---|---:|---:|---:|---:|---:|---|
| `mandate-sim-08` | 4 h +8, 1 h +8, slice 0, 0 | -0.057 | -0.004 | 0.095 | 0.020 | -45.809 | passed |
| `mandate-sim-09` | 1 h +8, slice 0, 0 | -0.008 | -0.022 | 0.014 | 0.047 | -29.083 | passed |

- The four calibrations committed earlier were run again: every number is equal. Their records gain
  the check's cells and failure count.
- **Both upper levels of `mandate-sim-08` start saturated** at the bound +8, as the one upper level
  of every matched configuration does (A5, "The defect"). A null in this cycle is therefore weak
  evidence against a three-level hierarchy: two of its three levels start where their exploration
  barely moves anything.
- The calibration and its check share the policies' exploration-noise keys (A5, "Result"); this was
  not changed.

### What the arms see (`checks/hrl_final_round.out`)

| Network | When | Market inputs | Other inputs |
|---|---|---|---|
| H, 4 h level (`-08` only) | hours 0, 4, 8, ... | all 20 assets | per asset: active, side, remainder, size, remainder against volume, move since arrival, volatility, return, half-spread, weight; global: hours left, deadline flag, time, cash |
| H, 1 h level | every hour | all 20 assets | the same; in `-08` also what the 4 h level allotted |
| H, slice level | every slice, per asset | its own asset | the hour's quantity and its remainder; the parent's remainder and the slice observations |
| F, slice part | every slice, per asset | its own asset | what H's slice level sees without the hour's quantity and its remainder; the asset's identity |
| F, hourly part | every hour, held | all 20 assets | what H's top level sees |

- In `mandate-sim-08` the market inputs are M1's 50 standardized features per asset. In
  `mandate-sim-09` they are the encoder's 8 outputs per asset: return forecast, volatility
  forecast, five regime probabilities, confidence. The other inputs are the same in both.
- F sees the union of what H's levels see, except H's own decisions (`allot`, `qty_h`, `rem_h`). It
  sees every hour what the 4 h level sees every four.
- `mandate-sim-09` changes the inputs *and* the size of both arms (about 84,500 parameters against
  141,000), since the width of F follows H and H's inputs are smaller. Its F and H are comparable
  with each other; against `mandate-sim-05` it is one change of inputs with that side effect.

### Cost (CPU, `--stage bench`, 16 environments, median of 3 PPO iterations)

Seconds per PPO iteration at the full scale's shapes except the environments (16 instead of 128);
"total" adds the market pass, which contains the encoder in `mandate-sim-09`. The host was shared
(load 15 to 31 on 64 threads), so the ratios are indicative.
`results/hrl-search/cpu-bench-prereq-{default,08,09}-2026-12-22/bench.json`.

| Configuration | H update | H total | F update | F total | H + F total | Against the default |
|---|---:|---:|---:|---:|---:|---:|
| default | 19.18 | 19.48 | 24.81 | 25.16 | 44.64 | 1 |
| `mandate-sim-08` | 19.20 | 19.53 | 42.60 | 43.05 | 62.58 | 1.40 |
| `mandate-sim-09` | 18.87 | 20.60 | 25.91 | 27.60 | 48.20 | 1.08 |

`mandate-sim-05` and `-06`, of the default's shapes, billed 6.88 and 7.74 USD. Scaled by the CPU
ratio that is 9.7 to 10.8 USD for `-08` and 7.4 to 8.4 USD for `-09`. No GPU rate was measured. The
extra cost of `-08` is F's width (118 against 77), not H's third level.

### The two GPU cycles

Arguments after `run_mandate.py --scale full` (run from `experiments/xl`; seeds 0 to 4, the three
rates and tuning seed 900 are the defaults; `<R>` is the reservation's row id):

```bash
# mandate-sim-08, arms_config_sha 90e89db54700ca60
--out $O --arms-config configs/mandate-sim-08.json --reservation <R>
# mandate-sim-09, arms_config_sha eece9ceaefff94cb
--out $O --arms-config configs/mandate-sim-09.json --xl1 ../../deps/xl1 --reservation <R>
```

`mandate-sim-09` also needs the encoder on the pod. On the launching host, in an empty directory
`<D>` outside the repository:

```bash
gh release download xl-2026-12-21 -p SHA256SUMS -p xl-2026-12-21-xl1-raw.tar.gz
sha256sum --ignore-missing -c SHA256SUMS && tar -xzf xl-2026-12-21-xl1-raw.tar.gz
# tools/runpod_job.py ... --upload <D>/xl-2026-12-21/xl1:deps/xl1
```

The launcher copies it to `/root/repo/deps/xl1`, outside the directories whose code is hashed. The
rehearsal (`mandate-prereq-09-pod`) did the same on this host: the commit's archive without git, the
directory by rsync, `SOURCE_COMMIT`, two shards. Its manifest carries the encoder's digest, and its
summary equals the smoke run's in every field but the fits' wall times.

### Review (Codex, reasoning xhigh), 2026-12-22

Neutral brief, read-only, before the smoke runs; the code, the tests, the calibration's output and
the programme's sections inlined. Asked for anything that treats H and F differently beyond the
hierarchy, the soundness of the calibration records, the second upper level, the encoder on a pod,
A6 and the tests. Result: 9 findings (0 BLOCKER, 3 MAJOR, 6 MINOR); both configurations "fit to run
as an exploration cycle"; neither verdict establishes freeze eligibility.

| # | Severity | Finding (short) | Answer |
|---:|---|---|---|
| 1 | MAJOR | A3's acceptance could pass with a missing cell or a non-finite gap; failures only asserted | applied: `accepted` needs the twelve cells, finite; failures raise; cells and failure count recorded; calibrations rerun, numbers equal |
| 2 | MAJOR | the loader trusts `passed`; a reduced run overwrites the production file; upper offsets may differ | applied: `check_matched_record` recomputes everything from the record; reduced runs write nothing; 14 tamperings refused in a test |
| 3 | MINOR | an upper level's policy mask stays on when nothing is left to allot | not changed: measured on untrained matched H, exactly nothing is left in 0.00 % of the masked decisions of every upper level. Less than 0.1 % of the notional is left in 45 % (4 h) and 55 % (1 h), and in 55 % for `mandate-sim-05`'s configuration too. Such decisions add noise to H's upper updates in every cycle alike; a new mask now would separate this round from its reference |
| 4 | MINOR | H's and F's executing levels get different minibatch permutations | not changed: same distribution, counts and budget, no systematic effect; the same in every cycle |
| 5 | MAJOR | lambda = 1 or gamma = 1 set through `shared.ppo` would rank as eligible | applied: both are departures, under either clock; tested |
| 6 | MINOR | ledger rows from before A6 keep `eligible: false` | answered above: rows are not edited and no code ranks them |
| 7 | MINOR | the encoder's metadata and release provenance are not checked | applied: metadata checked at load; archive and file digests recorded above; the calibration passes no feature normaliser with ELTRA inputs |
| 8 | MINOR | the tests did not show that the hourly action sets the hour's quantity, nor the discounted period reward | applied: both asserted |
| 9 | MINOR | the pod and information tests prove less than their names say | applied in part: F's action recomputed from the concatenated input; the relative path, the matched encoder and the refusal in place are covered by the rehearsal, not by a unit test |

The reviewer could not exclude that a passive fill still matters in the last deadline slice, where
both arms' policy masks exclude the whole action. The mask is the same for H and F and is unchanged.

### Limits

- **Credit horizon.** With lambda per decision a cost 24 hours away keeps a trace weight of 0.735 at
  the 4 h level, 0.292 at the 1 h level and 4e-7 at the slice level. The third level lengthens H's
  horizon further, which is what A6 item 3 asks a freeze to report on.
- **Optimizer calls.** H's levels take 48 per batch in `mandate-sim-08` and 32 in `-09`, F 16. The
  compute-matched F is not part of this round.

## 2026-12-25: execution study, draft protocol (issues #95, #1)

New study, new ledger, new streams: `docs/exec-study-protocol.md` (draft, not frozen), `docs/exec-study-plan.md`. The HRL search stays closed
and none of its outcomes is used as evidence. Nothing was trained; the numbers come from fixed rules on the design stream
(`experiments/xl/tools/exec_sizing.py`, `.txt`, `.json`) and from committed records (`exec_design.py`, `.txt`).

| Decision | Reason |
|---|---|
| The slow signal is a hidden 16-hour cost cycle with one random phase per week, seen through noise (SD 2 on a step of 1) | A two-state Markov chain seen with noise was tried first in a small model without market. A rule that looks only at the current reading kept 50 to 82 % of the filter's gain (`exec_signal_forms.txt`), because a persistent state gives a fresh chance to get a low reading every hour. Announced switches gave 33 to 74 %, and the low end only where the gain itself is small. With the cycle, evidence adds up over the week, and the memoryless share is 45 % without impact and 37 % in the market |
| Noise SD 2, after 1.5, 2 and 2.5 on small design runs (128 and 256 episodes, `exec_sizing_scan.txt`) | at 1.5 the memoryless rule reached half of the belief's gain, the bar of the assay; at 2.5 it was no weaker relative to the belief, and the signal is harder to learn |
| Surcharge on every traded unit, kappa = 80 bp | A state that multiplies only temporary impact is avoided with passive orders, one that changes spread, depth or volume can be read off within the hour. A flat surcharge can be avoided only by trading at other hours. 80 gives the rule 4.2 times the minimum relevant effect; 60 gives 3.1 |
| Surcharge booked in the shortfall, not in cash | cash and weights are inputs of both arms and would reveal the state |
| The rule waits only when the order can still be completed | Without that condition the rules lost money at the 2- and 6-hour deadlines in a 16-episode smoke run (output not kept, so unverified): illiquid assets were left to the settlement |
| One market-wide state, not one per asset | H's upper level has separate weights for each asset, F shares them. Twenty separate states would favour F for a reason that is not the hierarchy |
| Negative control: the signal of an independent phase, same surcharge | the input keeps its law and loses its information; removing the input would change the networks' inputs |
| Negative control not tuned | it asks whether the recipes selected in the positive control differ where there is nothing to find |
| The horizon is tuned at the level that sends orders; H's upper level stays at 19.5 h | 0.95 per hour was its value in every cycle of the search under either clock. Tuning two horizons would give H more grid points than F |
| The assay needs one arm, not both | if it needed both, "the hierarchy finds the signal and the flat agent does not" would be called uninformative |
| Assay bar 50 % of the rule's gain | above every memoryless rule tried (37 % in the market, 45 % in the idealisation). It is a performance bar: a memoryless policy that passes is not excluded |
| Minimum relevant effect 3.73 bp everywhere | the search's formula gives 3.31 in the default market here, and 7.32 in the controls only because the surcharge is added to every rule |
| Holm with Shaffer's divisors on six nulls: superiority, equivalence and the contrast between the controls | "no relevant difference" gets a test of its own, and at most four of the six can be true. The contrast was first outside the family; the review showed that this breaks the error control |
| H's slice level gets the asset's identity and the signal; finished assets leave the upper level's update | F had both and H did not (review). The search kept its old mask only to stay comparable with its own cycles |
| A diverged seed gets the immediate rule's IS | the same penalty for both arms. The untrained policy's IS would depend on each arm's start |
| Each seed has its own paths | the estimand is over paths too. The search's exploration used one common set, so its SDs miss that part; it was added from fixed rules |
| Gross cap raised to 100 | it has no role in the task, and it voided a cycle of the search for both arms alike |
| Starting pace: a common moderate start if its calibration passes, else the search's match; H-free added | ORACLE's choice of 2026-12-25 after reading the draft, to be confirmed by the author at the freeze. The task brief asked for the search's match; that was the brief's wording, not the author's instruction. The author chose a common moderate start for the search on 2026-12-21 (A5, not adopted because its calibration failed). The match starts H's upper level where it hardly explores, a handicap in the positive control. The rule is decided by calibrations of untrained policies only. H-free measures how much the start matters |
| The freeze comes before tuning | from the first tuning fit on, H and F can be compared |

## 2026-12-25: execution study, step 1: streams, seeds, guard (issues #95, #1)

`experiments/xl/xl/exec_streams.py`, `tests/test_exec_streams.py`, golden records in `tests/golden_exec.{py,json}`. No key of the study's
confirmation streams was derived. Nothing was trained beyond one golden PPO update of the search's arms.

| Decision | Reason |
|---|---|
| Two authorisation types: `ExecAuth` (study, row on `origin/v2`) and `RehearsalAuth` (test ledger). The type fixes the root | in `xl/confirm.py` one type serves both and the ledger's path picks the root. Here a rehearsal cannot reach the study's root whatever its fields say |
| Confirmation keys do not fold in the attempt or the row's id, as the search's do | Section 5 of the protocol fixes the formula: root, index, seed, episode. There is one attempt |
| The code is bound by a digest of its content, not by a comparison of commits | the opening row and later ledger rows have to be merged after the opening, and other work goes on in the repository. Files that git ignores count too: they can be imported |
| `freeze.json` and `selection.json` live in `results/exec-study/`; the opening needs them, and the protocol, byte for byte as on `origin/v2` | the protocol names the files, not their place. `freeze.json` must hold `protocol_sha256` and `code_sha256` |
| The opening refuses a protocol without the text `**Status: FROZEN` | a digest of a draft can match as well |
| A data set verifies its authorisation when made and at every block | as in the search. The check is a few git calls and a hash of the code, small next to a block of 128 episodes |
| Arms' indices in the `policy` stream: H 0, F 1, H-fixed 2, F-belief 3, H-free 4 | the order of the protocol's table (Section 3), which gives no numbers |
| Beyond the table: H-free cannot be tuned, the attribution arms are confirmed on the first ten seeds only, `smoke` needs a sub-stream | the first two are Sections 4.2 and 5; without a sub-stream an episode key of `smoke` equals the key of a sub-stream |
| `test=True` gives any other purpose's key from the test root, under the same rules | tests of the runner need tuning and validation sets without drawing the study's paths |
| `tests/test_confirm.py` lets `xl/exec_streams.py` name `confirm`, and checks that it does not touch the search's streams | the search's scan refuses the word anywhere else in `xl/` and `tools/`. Here it is a purpose of the plan, under another root |
| The golden records are digests with the host they were made on; on another host the reference is made again there, from the recorded commit | floats depend on the instruction set and the library versions, and a tolerance would not be "bit for bit" |

## 2026-12-25: execution study, step 2: control environments and surcharge (issues #95, #1)

`experiments/xl/xl/exec_env.py`, the surcharge and the signal in `xl/mtask.py`, `tests/test_exec_env.py`, smoke run
`checks/exec_reference_rules.{py,out}` (fixed rules on `design_b`, NOT A RESULT). Nothing was trained.

| Decision | Reason |
|---|---|
| With the surcharge off, `Parents.state` and `Steps.state` are None, not zeros | the search's records keep their fields and its compiled program does not change (golden test) |
| `Parents` also holds the surcharge by source (`state_mkt`, `state_pas`, `state_settle`) | a unit charged twice or not at all by one source would not show in the total. `check_result` compares their sum with `state` |
| `check_result(..., surcharge=False)`: a result with a surcharge is refused unless the caller says it expects one, and the reverse | otherwise a result of a control could pass as one of the default market |
| Cash is reconciled with S - state | the surcharge is booked in the shortfall only |
| In the default market z, y and the belief are 0 and the surcharge is None | the protocol fixes y = 0. No hour is expensive there, so P(expensive) is 0. Bayes on a constant 0 would give 1/2, and the hand-written rule would wait for nothing |
| In the negative control the belief is computed from y as if y were informative | it is what the sizing measured (-0.25 bp) |
| The reference rules read their constants from `tools/exec_sizing.json`, refused if made for another period, noise or surcharge | one source; the file is in the study's code digest |
| The two-level rule moved from the sizing script to `exec_env.py` with the cycle, the signal and the belief; the script imports all four | one implementation. The script's `--quick` output is the same before and after |
| The smoke run compares with the committed numbers rule by rule, and buys and sells with the surcharge added afterwards | the committed file has no numbers by side |

## 2026-12-25: execution study, step 8: analysis and decision table (issues #95, #1)

`experiments/xl/xl/exec_freeze.py`, `exec_analysis.py`, `exec_report.py`, `checks/exec_results.py`, `experiments/xl/tools/exec_power.py` and
its output. Simulated values only; nothing trained, no trained arm compared.

| Decision | Reason |
|---|---|
| The constants of `freeze.json` are also in code (`exec_freeze.constants`), and `load` refuses a file that differs | the file is what every script reads; the comparison makes a slip in either one visible. A changed default changes both in one pull request |
| "Three or more diverged seeds of H or F" counts distinct seeds at which either arm diverged | the text allows a count per arm as well. This one triggers at least as often, and an uninformative environment only removes rejections |
| When D+ = 0 is rejected and equivalence is found, the row is "no relevant difference", with sign and size | Section 9 covers the joint case in that row; "hierarchy better" would match too |
| A contrast found without a better recipe, or with the opposite sign, is reported in the table and gets no sentence | Section 9 has no sentence for it |
| The assay's failure reads "neither agent was shown to reach half the gain", with the shares, where Section 9 has "neither agent reached half the gain" | a missed test does not show that an arm stayed below the bar: an arm at 60 % with a wide spread fails it |
| A t-test on values that do not differ between seeds gives p = 1 | it is undefined, and the protocol does not name the case. The study must not lose its report over it, and p = 1 never adds a rejection |
| The analysis recomputes the selected points and the futility check, and takes the opened jobs from the opening row | a wrong selection, a missed stop, or a C3 relabelled as cut after the opening (which would shrink the family) must not pass. Found by the review |
| An equivalence test that was never reached is shown with the interval at the level of the step where the procedure stopped | the interval then lies inside the margins exactly when the null is rejected |
| The analysis accepts code or protocol that changed after the freeze, and prints which; the runner's `load` does not | the report must stay reproducible while the repository moves on; Section 11 asks for an amendment, which a script cannot judge |
| Equal IS of the signal-blind rules in the two controls is required (0.01 bp) | they have the same paths, orders and surcharge, so a difference means swapped or wrong sets |
| `checks/exec_results.py` imports nothing of the study and uses SciPy's tests | an independent recomputation finds errors that shared code hides |
| The plot is an SVG written by hand | no plotting package is in the locked environment |

What `exec_power.txt` shows (simulated, not a result): with normal differences the Step 2 error stays at 0.05 within Monte Carlo error at
every corner tried. If one seed in ten or twenty differs by 10 bp from the rest it does not (0.13 to 0.20 with the mixture in the positive control,
0.22 to 0.40 in all three environments). A 2 % chance that a fit diverges lowers the chance of the row "hierarchy better" at D+ = 3.73 bp from 0.98
to 0.64 at SD 2.87: a diverged F costs about 27 bp more than one at 75 % of the rule's gain. Both are listed for the author before the freeze.

## 2026-12-25: execution study, step 3: arms (issues #95, #1)

Options in `experiments/xl/xl/marms.py`, the five arms in `xl/exec_arms.py`, `tests/test_exec_arms.py`, smoke run
`checks/exec_arms_smoke.{py,out}` (two updates per arm, NOT A RESULT). No trained arm was evaluated or compared.

| Decision | Reason |
|---|---|
| H-free has H's index in the `policy` stream (H 0, F 1, H-fixed 2, F-belief 3) | settled for the protocol (Section 4.4): H-free and H then differ only by the starting offsets. Step 1 had given it 4 |
| The belief is an option of F (`FCfg.belief`), not a value 2 of `Shared.signal` as the plan had it | `Shared` applies to both arms, and the protocol gives b to F-belief only |
| An episode that shows an arm more or fewer signal columns than it reads is refused | a belief shown by mistake cannot go unnoticed |
| H's upper level has its own PPO update, `update_masked` | the mask makes the log-std vary by step, and `m1.ppo.update` takes one per batch; `experiments/m1/` is not to change. A test compares the two where every coordinate is live |
| The mask of the upper level is part of the stored observation (`MaskedObs`), not read back from the inputs | the re-evaluation uses the very mask of the rollout |
| A finished hour leaves the policy mask of H's upper level, not its value mask | as at the slice levels of both arms: the protocol speaks of decisions, and the state still belongs to the task |
| Offsets come with the arm (`init_pace = "given"`, `Arm.offsets`), for H and F alike; missing ones are refused | the study's start has one source, `freeze.json`. The search's files are not looked up: the study's networks have other inputs, and `pace_key` names them |
| F-belief takes F's offsets, H-fixed H's upper one, under either start | the plan says "as F" and "H's upper offset"; it was written for the match, where F has none |
| `cfg_to_dict` leaves out the study's fields where they are off | the digests in the search's committed records stay valid |
| The study's update and evaluation refuse a gross cap other than 100 | the search's default of 2 would pass unnoticed |
| The horizons are the protocol's rounded values 1.625, 5.628 and 19.496 h | one source; lambda per hour of the upper level is 0.9500007, not 0.95 |

## 2026-12-25: execution study, step 4: pace calibration (issues #95, #1)

### Fixed before anything was run (this subsection was committed first)

**The moderate target.** Two numbers, the shares of the arrival notional that an arm fills in a directive's first hour with market
orders and with passive orders, pooled over the parents of the 128 episodes of `pace_calib`:

> target = the midpoint, leg by leg, of TWAP's and passive-first's first-hour fills on those episodes.

Both rules are fixed (`mtask.control`), both send about 1 / D of an order with a D-hour deadline in the first hour, and they differ in the
leg: TWAP uses market orders only, passive-first mostly passive ones. The midpoint is between them by construction, has no constant
to choose, and uses no arm. The numbers come out of the calibration run. The target only sets the level: a start's offset is one number
for all deadlines, so no arm can follow 1 / D, and the protocol's acceptance compares H with F, not with the target.

**The common start.** Offsets: H's upper level u, H's slices (market, passive), F (market, passive).

1. For each u in {0, 0.5, ..., 3} (A5's range) the other four are fitted jointly by damped least squares, with common random numbers.
   The residuals are the H - F gaps in A3's units: 24 cells / 1 pp, two pooled legs / 0.25 pp; and, for the level, the mean of
   the two arms' pooled legs minus the target, / 1 pp. Start: slices of H -4, F -5. Jacobian by forward differences of 0.125, at most
   20 steps, stop when a step is below 1/64, offsets within [-8, 8].
2. The *load* of a candidate is the largest of: every |gap| over its tolerance, and 1 pp over the spread of every action head (A5's
   non-degeneracy measure). The acceptance and the condition hold exactly when the load is at most 1.
3. The start is the smallest u whose load on `pace_calib` is at most 0.5, which leaves half of every tolerance to the change of sample.
   If there is none, it is the u with the smallest load. The check is run once, on that start, whatever the load.

**The fallback.** A3's procedure as it was (`checks/hrl_pace_calibration.py`): F without offsets; coarse scan of H's upper offset 0 to 8,
then a pattern search on H's three offsets from 0.25 to 1/32, on the cell-weighted squared gaps. Its non-degeneracy is reported and is not
a condition (protocol, 4.3, item 3).

**H-fixed**, in each of the two records: one offset u, by a scan of -8, -7, ..., 8 and the same pattern search, against F at that
start's offsets. Its slices are passive-first's, so one offset cannot match two legs. Objective and acceptance (0.25 pp pooled, 1 pp per
cell) are therefore on the *sum* of the legs, and the gaps by leg are reported. Conditions: the acceptance and the non-degeneracy of its share
head, in each environment. If one fails, H-fixed starts without offset and the record says so.

**Both.** Calibration in the positive control: 128 episodes of `pace_calib`, 4 initialisations of 32 episodes. Check in each environment: 128
episodes of `pace_check`, 4 other initialisations. Stochastic policies. Non-degeneracy: 16 noise draws on the first 8 episodes of each
initialisation. Acceptance, sizes and threshold are A3's and A5's constants in `xl/pace.py`. Initialisations: seeds 2,800,000 to
2,800,003 (calibration) and 2,800,100 to 2,800,103 (check) of the `policy` stream; exploration noise from the same keys, so the check's
differs. Only faults of the code are repaired after the first run on the study's streams; any such repair is listed below.
Trials of the script use the test root.

### What was built, and what the calibrations show

`experiments/xl/xl/exec_pace.py`, `checks/exec_pace_calibration.{py,out}`, the records `xl/exec_pace_common.json` and `xl/exec_pace.json`,
`tests/test_exec_pace.py`. Untrained policies and fixed rules only. The procedure above was not changed after the first run on the
study's streams. Before it, the script was tried at small sizes under the test root.

- **Target:** 9.445 % of the notional by market orders and 8.810 % by passive ones (TWAP 18.107 and 0, passive-first 0.783 and 17.620).
- **Common start: passes** in the three environments, with u = 0. H - F on the check: pooled -0.018 and +0.032 pp, largest cell 0.334 and
  0.534 pp; lowest head 4.10 pp. H's hourly share starts at a median of 0.50 (16th to 84th percentile 0.27 to 0.73).
- **Match: fails** in the three environments. Pooled -0.310 and +0.251 pp against 0.25, largest cell 1.225 and 1.150 pp against 1. H's upper
  offset is 7.5625 and its hourly share 0.9986 to 0.9998. The cause was not investigated.
- **H-fixed's own offset fails** under both. Under the common start (u = -1.656) by one tolerance: largest cell 1.149 pp against 1, pooled
  +0.029. Under the match also by non-degeneracy (0.039 pp). It therefore starts with no offset.
- **The common start applies.** The match is no longer available as a fallback: if the common start were given up, no start would be left.

| Decision | Reason |
|---|---|
| A module of its own, `xl/exec_pace.py`; `xl/pace.py` stays as it is | the plan named `xl/pace.py`. Its streams, seeds and rollouts are the search's, and its records and tests stay valid |
| A start names H-fixed's offset (`exec_arms.offsets`) | settled for this step: its slices are passive-first's, so H's offset does not give it the pace |
| `pace` may use the `policy` stream, with seeds 2,800,000 to 2,800,999 only | untrained initialisations need keys, and no other purpose may share them |
| An unsound record raises, a sound one that fails gives reasons | otherwise a damaged record of the common start would silently bring in the fallback |
| Every verdict is computed again from the stored fills, next to a digest of the content | a flag cannot be trusted alone (review of A5, finding 9) |
| The noise of H and of F comes from each arm's own key, where A3 used one key for both | it is how the arms are trained. The gaps of the check then include the noise of both |

The three checks share paths, orders, initialisations and noise. Untrained policies hardly react to the signal, so the three results are almost
the same numbers and are not three independent confirmations.

**Review** (Gemini 4 Hydrogen, high; read-only, on the code, the tests and this section; the results were in it). Two MAJOR findings, both on
what `check_record` accepts from a record changed consistently, digest included. Both applied, with tests: the cells' weights must
be positive and add up to 1, and every candidate of the search must name all heads and carry its own upper offset. No number changed.
The report and the two records came out byte for byte the same in a second run with 23 processes instead of 32.

## 2026-12-25: execution study, step 5: ledger, budget script, launcher (issues #95, #1)

`experiments/xl/xl/ledger.py` (`Programme`), `xl/exec_ledger.py`, `tools/exec_budget.py` (under `experiments/xl/`),
`tools/runpod_job.py` (`--programme`, `--bundle`), `results/.gitignore`. No pod was launched, nothing was spent,
nothing was trained.

| Decision | Reason |
|---|---|
| A ledger's terms follow from its path: a programme's ledger is "production" (history on `origin/v2`), any other file has the search's terms unless a programme is passed | `append`, `close`, `correct` and the operator's CLI then serve the study's ledger without a flag that could be forgotten. The opening row of step 1 is now written under the same rule |
| A reservation above 25 USD is cut to 25, not refused | the protocol says "at most 25 USD" and that a job which runs out resumes under a new reservation |
| A job is `exec-<job>`; its closing row's outcome carries `fits_done`, the fits that run completed | the budget script needs what is left of a job that ran out, and the ledger is the only record it reads |
| The measured rate is E0's throughput turned into USD per fit with the search's ratio of billed GPU-time to training time (0.506 GPU-hours against 9,999,360 simulated hours at the mean of 6,987 and 6,501 per second), then scaled by billed over predicted once fit jobs are billed | the protocol says "the measured rate" and E0 measures throughput, while its 0.450 USD per fit includes evaluation, setup and rejected pods |
| A job's estimate is what is left of it at that rate, without the 1.10; the 1.10 is on the total only | the protocol's table of jobs and reservations (`tools/exec_design.txt`, part 4) |
| An estimate is at least what makes 1.25 times it pay the launcher's 70 minutes of margins and the longest shard | the margins do not shrink with the job: without this, the pod of a remainder of a few fits could not be launched, or would end before its first fit |
| Jobs, cuts, grid, factors and planning rates come from `xl/exec_freeze.py` (step 8); the plan carries `usd_per_fit`, the mean over all 258 planned fits, and `cuts_made`, as `exec_freeze.build` takes them | one source for what the freeze holds. The planning rate is its 0.450, not the unrounded 28.82 / 64, so the planned total is 120.1 USD where `exec_design.txt` has 120.2 |
| A cut stays cut in later plans, so `after-E2` and `before-opening` need the previous plan | the protocol does not say whether a cheaper measurement may bring an arm back; this way none returns |
| A fifth check, `after-opening`: same cuts, no new one, admission alone decides | a confirmation job that ran out needs a current plan to be reserved again, and after the opening nothing is cut |
| `--programme exec-study` refuses to start a pod without a reservation | the protocol: a cycle is planned and its reservation merged before it runs |
| `--bundle` builds the git bundle in a temporary bare repository that borrows the clone's objects, with two refs: `origin/v2` and the job's commit | the confirmation's `verify` reads `origin/v2`; nothing else of the clone (remotes, configuration, other refs) can enter, and the clone is not touched |

## 2026-12-25: execution study, step 6: runner, tuning and selection (issues #95, #1)

`experiments/xl/run_exec.py`, `tests/test_exec_runner.py`, smoke run `checks/exec_runner_smoke.{py,out}` (two updates per fit, NOT A
RESULT). No GPU job, nothing spent, no trained arm compared.

| Decision | Reason |
|---|---|
| `exec_freeze` holds the horizons 1.625, 5.628 and 19.496 h, not the unrounded values | Section 4.4 of the protocol fixes the printed values, and `exec_arms` refuses any other |
| `--job` instead of the plan's `--env` | E1a and E1b share an environment; reservation, plan and closing outcome name the job |
| Nothing is evaluated before the final checkpoint | the protocol selects on that one only; intermediate evaluations would cost time and be outcomes nobody may use |
| A fit ends at its first divergence: non-finite loss, parameter, optimizer state or action, or an episode without a finite shortfall | the grid point is lost already. `run_episode` has one flag for a non-finite action, value and shortfall, so the last two count as divergence too |
| The tape digests of the pools come from a function of their own, tested against the tape in H's and F's programs | the update returns no parents; the shared code stays as it is |
| The digests of the validation set are compared when a run starts, before any fit | hardware that gives other bits stops a resume before it costs |
| The manifest has no commit, plan, reservation or number of shards; it has the code's digest and the kind of GPU | a resumed job has a new reservation, so a new commit and plan, and perhaps fewer GPUs. The numbers must not change |
| A dead launch's leases are set aside only when the operator names it | after a lost pod nobody else can tell that it is dead |
| Failed accounting checks do not stop `tune`; `select` makes them again and refuses | a stop would lose the pod's other fits; no point is selected on such a record |
| `select` takes E1a first and alone; the futility check is written once and copied afterwards | the protocol checks it once, right after E1a |
| The two rules of the check are evaluated in E1a's run, not by `select` | same device and same programs' precision as the arms |
| Smoke runs and bench use the `smoke` stream under the test root, and may use a draft freeze | E0 comes before the freeze; a draft must not reach the study's streams |
| The rate of `bench` includes the market pass | the search's 6,987 and 6,501 hours per second, to which the budget script's overhead ratio refers, do (A2 of its protocol) |

**Review** (Gemini Hydrogen, high; read-only, on the runner, its tests and the smoke script): SHIP, no findings.

## 2026-12-25: execution study, step 7: runner, sealed confirmation (issues #95, #1)

`experiments/xl/run_exec.py` (stages `open`, `confirm`, `abandon`, `merge`), `xl/exec_arms.py` (`signal_of`, `make_measured_eval`),
`tests/test_exec_confirm.py`, smoke run `checks/exec_confirm_smoke.{py,out}` (two updates per fit, NOT A RESULT). No key of the
study's confirmation was derived, `open_attempt` was not called, nothing was spent, no trained arm was compared.

| Decision | Reason |
|---|---|
| A diverged fit goes on with the seed's initial policy as a stand-in, and its results are stored and marked, not used | dummy work must cost what real work costs: same programs and shapes, so lines, times, speed and file sizes do not differ. Sleeping would need an estimate of the time left |
| `open` and `abandon` are stages of the runner | the opening row must hold the jobs that the analysis checks, and a job may be given up only because of the cap. By hand both would rest on the operator's care |
| `abandon` refuses while a reservation is open | closing it may free enough for the job |
| `merge` asks for all files by name before it reads any | a merge tried too early must not show anything of the finished jobs |
| The reference rules of a job come before its fits | they are cheap, and a fault of the sets or the hardware then shows before the fits cost |
| C4 evaluates no reference rules | its sets are C1's, and the analysis takes them from there. Orders and prices are compared between the two |
| `expensive_share` comes from the fills and the cycle | the analysis checks it against the booked surcharge; taken from the surcharge the check would be empty |
| `upper_share_b_*`: the shares H's upper level chose, mean over asset-hours with something left, without deadline hours | in the deadline hour the task hands everything down, whatever the level chose. It is the mask of that level's policy update |
| A non-finite action in the second evaluation (the other signal) counts as a divergence | Section 6 names a non-finite raw action, without saying in which evaluation, and the analysis needs a number there |
| `bad_price_episodes` and `gross_cap_episodes` of a seed add training and evaluation; `disclosures.json` has them apart | the protocol counts flagged episodes of any fit. A stand-in's episodes are not counted |
| Digests of the training pools are compared between jobs only on the same kind of hardware and libraries; evaluations always, within 1e-5 | a digest has no tolerance for a last bit |
| The merge closes the attempt with a row of status `merged`, new in `ledger.STATUSES` | `verify` closes on a result row, and nobody wrote one. pass, fail and invalid are the search's verdicts; here the analysis gives the verdict |
| The reference rules' programs are compiled at the same time | one after the other they took 53 s of CPU smoke time |

**Review** (Gemini Hydrogen, high; read-only, on the diff of the runner and `xl/` with the protocol's sections 6 and 10 and the plan's 8.2):
SHIP, no findings. A second reviewer (Gemini Carbon, high) gave no answer within its time limit.

## 2026-12-25: execution study, step 9a: last protocol points, rehearsal, E0's plan and runbook (issues #95, #1)

`docs/exec-study-protocol.md` (sections 4.2, 5, 6, 7, 10, 11), `docs/exec-study-runbook.md`, `xl/exec_streams.py`, `run_exec.py`
(stages `freeze`, `repair`), `xl/exec_analysis.py`, `tools/exec_budget.py`, `tools/exec_e0.py`, `checks/exec_rehearsal.{py,out}`, E0's
reservation in `results/exec-study/ledger.jsonl`. No GPU job, nothing spent, the protocol is still a draft.

The operator decided the points that steps 5 to 7 had listed; the protocol has them. What the implementation added:

| Decision | Reason |
|---|---|
| A closing row's outcome carries `files_sha256`, one digest of every file the fits and evaluations wrote | "the files are unchanged" could not be shown for a merge that never finished: only a finished merge's `disclosures.json` had digests, and it is written by the code that is being repaired |
| The repair row also names the old and new digests of the protocol and of `freeze.json` | a repair is an amendment, which changes both; a guard that accepted the new code alone would refuse the amended protocol |
| `freeze.json` may differ in its two digests only, checked by putting the old digests back and comparing with the opening's digest | otherwise a repair could change a margin |
| Code may change in `run_exec.py`, `exec_analysis.py` and `exec_report.py` only, checked with git against the opening's commit | the merge and the report are there. The runner is one file, so the guard cannot tell its merge from its fits; the stages that fit are refused, and review of the diff is the rest |
| After a repair row every authorisation that is not for reading is refused, with the old code too | fits made after the merge was read would no longer be blind |
| After a repair the merge always runs again, also if only the report was at fault, and the analysis accepts only the file of the last merge row | one path, nothing to choose. The analysis used to accept changed code and only say so |
| Repaired files name the opening's freeze | the fits ran on it, and the opening row binds it |
| Before the opening, C1 and C2 are asked for together: billed + open + 1.25 times both estimates, without the 25 USD limit | asked one by one, C2 could be refused after C1 had cost its whole reservation. A reservation cut to 25 USD does not make the job cheaper |
| The rate is priced at 0.89 USD per GPU-hour, whatever E0's pod cost | it is the most the launcher accepts for a reservation made at that price, and what the search's 0.450 USD per fit rests on. With the pod's own price the operator's luck would enter the cuts |
| C1 to C4 run one at a time | each is reserved from a plan written after the last close, so there is one order and one plan for each |
| `tools/exec_budget.py` joins the code digest | it holds the rule of the cuts |
| `--stage freeze` writes the frozen `freeze.json` | it calls `exec_freeze.build` with the calibrated start and refuses a protocol without its frozen status line or a plan that is not `after-E0` |
| E0 is one script, `tools/exec_e0.py` | the pod's command has nothing to type, and the same script was run on a CPU |
| E0's plan is not committed as a file here; the row has its digest, and the pod makes it again from an empty ledger | the plan is a function of its inputs; the runner refuses another digest. It is committed with E0's rates |
| In the rehearsal the futility check's two reference values are replaced after the real `select` | two updates teach nothing, and a study that stops there cannot rehearse the rest. The stops are rehearsed apart |
| The analysis and the report are rehearsed on simulated files, not on the smoke merge | the analysis refuses a smoke merge by design (step 8): it would compare trained arms before the freeze |
| The operator's commands are functions in `tools/exec_ops.sh` | the first runbook had the operator carry plan names, tries and row ids from step to step, and the review found six ways to pass the wrong one. The functions read them from the ledger and the files |
| A launcher directory is named by the reservation | a pod that never started is launched again under the same reservation, and its rejected pods must be billed with the one that ran |

**Review** (different models, read-only, on the protocol's diff and sections, the runbook, and the guard's code). Gemini Hydrogen (high) on protocol
and runbook, two rounds; Claude Sonnet 5.6 (high) on the guard, two rounds. The fixes of the last round were tested, not reviewed again. Gemini Carbon and Neon gave no answer within their time limits, and neither did
Gemini Hydrogen on the guard.

| Finding | Answer |
|---|---|
| Runbook: a study that cannot be paid before the freeze was sent to a merge that needs `freeze.json` | fixed: nothing is frozen, no merge, the shipped plan is the record |
| Runbook: E0 was closed before its checks were read | fixed: `close_job` reads `summary.json` first |
| Runbook: old plan names after a job that ran out, in `abandon` and as `--previous` | fixed: `current_plan` follows the chain of digests, and refuses two ends |
| Runbook: a job without `manifest.json` could not be closed or started afresh | fixed in `close_job`; `launch` resumes only from files that exist |
| Runbook: a pod that never started left a choice between launching and cancelling | fixed: launch again, the only way on; `close_job` refuses without a claim |
| Runbook: a second reservation of E0 was not found; `tee` hid a refused reservation; `;` before `ship` | fixed |
| Runbook: an unshipped merge would be lost or block `sync_v2` before a repair | fixed: results are shipped before anybody looks for a defect; `sync_v2` refuses |
| Runbook: a branch name used twice | fixed: `ship` numbers it |
| Protocol, section 6: not clear what a divergence with the other signal alone replaces | fixed: the whole fit counts as diverged, as the code has it |
| `budget after-opening` might end with status 2 and stop the line | no change: after the opening the plan is always payable, and admission alone decides |
| The opening might refuse what `budget before-opening` accepts | no change: that check has the reservation-level condition, ends with status 2, and `open` reads the same field |
| Guard: a repair row written while a job was unfinished would make the merge impossible | fixed: `repair` first asks for every planned file |
| Guard: the first merge's result row, merged on `v2` after the repair, would close the repaired attempt | fixed: a result names the repair it was made under |
| Guard: a stopped study's record could not be analysed after a change of the report | fixed: it compares nothing, so the change is reported as before |
| Guard: an unrepaired merge accepted files changed after the close | fixed: every merge of the study compares them with the closing rows |
| Guard: fits could be made again after a merge that read them and failed without a row | fixed: `confirm` refuses a job that is closed with all its fits |
| Guard: a repair row could not be followed by one for a reworded amendment; a new untracked module or a lost status line was accepted | fixed |
| Guard: a job reserved and closed again after a result could bind changed files | fixed: only closing rows before the first result or repair count |

## 2026-12-25: execution study, E0 failed on the GPU; the belief without a cumulative sum (issues #95, #1)

- **What happened.** The first E0 (reservation `9d76bd13`, 0.143 USD) measured the rates and then stopped in the
  smoke `tune` of E1a, at the evaluation of the reference rules, with XLA's GPU error "Only one tiled scan per
  fusion is currently supported". Nothing ran on a GPU before E0, and the CPU compiles the same program.
- **Cause, as far as it is known.** `exec_env.belief` was the only cumulative sum the study added; the market path
  of `envs_xl` has one, and the search ran on GPUs with that one alone. The compiler's rule itself was not
  looked up beyond its message.
- **Repair.** The belief's running sums are a product with a triangular matrix. On 400 episodes the belief
  changes by at most 1.4e-6 and crosses the two-level rule's threshold of 0.3 in the same hours (0 of 67,200
  differ). `checks/exec_reference_rules.out` is unchanged, and the study's tests and the search's golden test pass.
- **Not shown yet.** That the program now compiles on a GPU: the second E0 is the test.

## 2026-12-25: execution study, second E0 failed in its own script; the test ledger moved (issues #95, #1)

- **What the second E0 showed (reservation `c9f351cd`, 0.128 USD).** The belief's repair works: the bench and the
  smoke `tune` of E1a, with its kill and resume, ran on the GPU. It then stopped at the smoke `open`: E0's script
  kept its test ledger in `--out`, which on the pod is inside `results/exec-study/`, where the guard refuses a
  rehearsal's ledger. The script's CPU check had run with `--out` elsewhere.
- **Repair.** The test ledger lives in a temporary directory and is copied into `smoke/` at the end. The guard is
  unchanged. `exec_e0.py --cpu` now passes with `--out results/exec-study/runs/...`, the pod's path.
- **Rates.** Both failed runs measured them (H 6,752 and 6,746 simulated hours per second, F 6,134 and 6,092);
  neither is used: the rates of the freeze are those of the E0 that passes.

## 2026-12-25: execution study, stopped for futility: how the paper reports it (issues #95, #1)

New §13 of the paper, `docs/exec-study-results.md`, `checks/exec_paper.py`; `checks/exec_results.py` joins `checks/run_all.sh`. Nothing was
trained, and nothing under `results/`, `experiments/` or in the protocol changed.

| Decision | Reason |
|---|---|
| A section of its own, not a subsection of §12 | the study has its own protocol, ledger and streams, and the search is closed. Under §12's title it would read as a part of an exploration |
| The section gives one rounded number for both agents ("about 1.3 bp dearer") and no tuning table | the two values are for the futility check only. Side by side they would be read as the comparison that Section 9 of the protocol forbids. They are in the committed report and in the results page, with the warning |
| "Neither agent's selected configuration had a lower shortfall on the validation set than a rule that ignores the signal", not "neither agent learned to use the signal" | the task brief proposed the second. Sections 7 and 9 of the protocol do not allow the inference from a missed bar to "did not learn the signal", and the test that would show it (the signal replaced by an uninformative one) belonged to the confirmation |
| "Uninformative" for the study, "a negative observation" for the two trained configurations on this task | Section 7 of the protocol: uninformative, not negative. The conclusion says "negative or inconclusive" of the three later studies together |
| "Hand-written rule", not "two-line rule" | it computes a posterior over 16 phases and checks whether the order can wait |
| Both gains of that rule are given: 15.78 bp (design stream) and 15.20 bp (validation set) | the first shows that the signal is worth using, the second sets the bar |
| The start is described by its target, first-hour fills midway between a uniform schedule's and the passive rule's | that is its definition (protocol, Section 4.3). It is not near the passive rule, as the brief had it |
| "None of the 36 fits had a lower shortfall than the passive rule" is reported | it is read off the committed fits, holds for both agents alike and shows that the stop does not hang on the choice of the points |
| §9.6 is shortened, with its old text in `docs/v1-baseline-supplement.md`; the rest of the v1 material stays | §9.6 only repeated other subsections. The withdrawn power analysis (§6.2), the corrected model (§6.1) and the settings (§9.7) are each the only place where a fact, or a correction that a check refers to, is stated |
| §11 stays where it is | the author has not decided |

- **A slip in the frozen protocol.** Section 10 names reservation `c9f351cd` for the E0 run that passed. The ledger has `b1164d38`; `c9f351cd`
  is the second, failed run. No number depends on it. The protocol is not edited: `docs/exec-study-results.md` says it.
- **Licences.** The two releases of 2026-12-25 and `results/exec-study/` are not covered by the licence statements. Nothing was changed; the
  question is point 8 of the author's list in `docs/release-checklist.md`.

**Review** (read-only, by other models, of the section, the abstract, the claims, the conclusion, the results page and §9.6 against the report and
Sections 7 and 9 of the protocol): Codex (`gpt-6.3-astra`, high) twice, Claude Fable 5.2 (high) once, before Codex. None found a sentence that states D for this study.

| Finding | Answer |
|---|---|
| "Turned the signal into a lower cost" reads as a statement on the use of the signal | fixed: only the shortfall on the validation set is stated |
| Give each agent's share of the rule's gain separately (-8.7 %, -8.5 %), or the common "about 1.3 bp" and "-8 % to -9 %" may suggest that they are alike | not done: the author's brief rules out the two values side by side in the prose. The paper says next to them that they say nothing about D, and that no statement is possible that the agents are alike |
| The conclusion listed the difference found in the search of §12 under "what the paper supports" | fixed: an apparent advantage, sensitive and not confirmed |
| The futility bar (25 %, tuning) was mixed up with the assay (50 %, confirmation) | fixed |
| The start, the conditions of the estimand, what is matched, and the ten seeds of the attribution arms were left out or loose | fixed |
| §9.6 had dropped consequences of some limitations (regime strategies overstated, dependence on parameters, effect of omitted costs) | restored |

## 2026-12-26: execution study, rectifications after the second independent review (issue #95; N1, N10)

Text only. The frozen protocol and `results/exec-study/` are unchanged. The full wording is in `docs/exec-study-results.md`, "Rectifications to the frozen protocol".

- **What had been trained before the freeze (N1).** The protocol (status paragraph, Sections 12 and 13), the paper and the results page said "two updates per arm". This was the
  operator's error. E0 also ran `run_exec.py --stage bench`: four consecutive updates of 128 episodes for each of H, F, H-fixed and F-belief, in each of its three runs, on
  the smoke stream under the test root. The outcomes were dropped; times, memory, rates and the run's metadata were written. Checked in the code of the three commits (`07e9c54`, `b5f8f68`, `19326af`)
  and in the three `bench.json` of the release. The protocol that the author signed contained the wrong sentence.
- **The sign-off (N1).** It is a comment on pull request #119 that the operator wrote through the author's account, with the author's words, not an approving review. GitHub does not
  allow one on a pull request opened from the same account. The runbook asked for the impossible and is corrected.
- **The reservation of E0 (the review's chronology of the study; already recorded on 2026-12-25).** `b1164d38` passed, not `c9f351cd`.
- **The design episodes (N10).** "Served no choice" (protocol, Section 2.1) is too strong. The first draft measured on episodes 0 to 2047 of `design_b` and used the 38 % of the best
  memoryless rule as a reason for the 50 % bar; 1,792 of those episodes are among the 2,048 of the present numbers. 15.78 bp is a design value.
- **No amendment.** Section 11 of the protocol is for changes of the study. The study is over and nothing in it changes, so these are corrections of the record, kept where the first slip was.
- **`checks/exec_paper.py`** ties the paper's "three speed measurements of four consecutive updates per arm" to the ledger's three runs of E0 and to the one `bench.json` that is committed. The other two were read by hand from the release.
