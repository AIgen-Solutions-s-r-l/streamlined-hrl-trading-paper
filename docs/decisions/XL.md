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
