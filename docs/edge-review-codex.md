# Edge search: independent opinion (Codex GPT Astra 6.3 high)

Independent opinion for
[issue #1](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/issues/1) · 17
December 2026 · tree `2d8fd0b`

**First spend CPU time on a weekly ranking rule.** Ask whether information at the weekly decision
selects coins that beat an equally exposed basket *after* paying for the switches. If it does, ask
whether the same exposure could have been obtained more cheaply. The first question concerns return
prediction, the second execution. Either could produce a useful negative result. Neither requires
training another policy to find out.

This is a proposal under the [revision rules](review/2026-12-17-revision-plan-v2.md). I reviewed the
merged [pilot PR #27](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/pull/27)
locally at `52d0bb8` and its [run record](../results/m1/pilot-val-2026-12-17/README.md). I checked the
arithmetic below without running a strategy on market data or opening either test. All prospective
thresholds, budgets and scenarios below are recommendations.

## 1. What the validation pilot tells us

The [pilot output, sections 1–4](../checks/m1_power.out) shows 75 finite fits, five seeds, and
selection and evaluation on the same 1,280 validation episodes. The four selected hierarchies averaged
1.5–9.1% invested. **Flat averaged 20%**, with one nearly fully invested seed
([pilot notes](decisions/M1.md)). Selected means ran from −0.0246 to +0.0084 percentage points per 30
days. Buy-and-hold made −0.1054 pp overall but +1.7009 pp in base alone. The four active technical
rules lost 3.55–23.55 pp and random lost 0.61 pp. These numbers include the
[rules' cash-based sizing](../experiments/m1/m1/baselines.py), which can force a sale on a repeated
buy signal. They say little about an efficiently implemented momentum portfolio.

**Compare like horizons.** In [config.py](../experiments/m1/m1/config.py) and
[simulator.py](../experiments/m1/m1/simulator.py), the largest positive scenario addition is 2% × 720
/ (252 × 24) = **23.8 bp in 30 days** before compounding. The other additions are −17.9, +1.2 and +6.0
bp. The transform adds these amounts to scaled simple returns. The friction floor is about 15 bp each
way. At 1M the [cost calculation](../experiments/m1/tools/round_trip_cost.txt) gives 34.9–48.1 bp
round trip split over 24 hours per leg, 54.0–118.9 bp immediate. Buy-and-hold buys once and marks the
terminal position. Charging it a fictitious exit would misdiagnose the pilot.

The latent process uses a different clock. In a bull state the log drift contributes 0.15 / 8,760 ≈
0.17 bp per hour against diffusion noise of 0.4 / √8,760 ≈ 43 bp. Even a known bull spell averages
just 1 / (1 − 0.85) ≈ 6.7 hours. The drift alone buys roughly 1 bp before the state changes. Jumps are
uncompensated, the log level mean-reverts and converting to simple returns adds convexity. A state
label can predict variance far better than tradeable direction.

**What PPO learns cheaply.** The [portfolio reward](../experiments/m1/m1/execution.py) subtracts (0.1
× trailing hourly loss CVaR + 0.01 × drawdown) / 24 every hour. At 1% CVaR and 5% drawdown that is 15
bp per day if sustained, before considering the trade decision's future effect on the penalties.
Selection uses terminal net return. Starting in cash, long-only, suppressing exposure and repeated
trading helps both objectives immediately. The [flat sigmoid target](../experiments/m1/m1/arms.py) has
no explicit hold action. Changing a noisy hourly target costs money. SPA acts daily, the optional
tactical level every four hours, and EOA learns fractions of remaining quantity with shortfall, fee
and delay penalties and forced completion. A win over flat could simply price the difference in
trading frequency.

About 20M hourly steps per fit means 217 PPO updates and 30 daily decisions per path per rollout. The
flat stochastic training loss improved from 37.7 pp to about 0.28 pp at its selected rate. That is
evidence of learning cost avoidance. Convergence to the optimal policy remains untested. The
[50 synthetic features](../experiments/m1/m1/features.py) mostly re-express one short price and volume
history. ELTRA compresses a 24-hour window into forecasts, regime probabilities and confidence. Its
24-hour target outlasts most individual states. More seeds refine a comparison of these policies. More
updates cannot improve the data-generating process.

### Is there any constructed edge? A small counterexample

Yes, for expected terminal arithmetic return in the idealized M1 model. The following diagnostic uses
**only** the generator and accounting equations. It does not show a positive risk-adjusted reward, a
profitable round trip, or an edge in crypto.

In every transformed scenario high and low are symmetric about close. In base they come from separate
continuous draws with open constraints. Thus in exact arithmetic a past asymmetric bar identifies base
almost surely. A rule with access to the observed bars could invest 1% of capital there at hour 96,
hold the units until the mark at 816, and otherwise stay in cash. This uses a simulator fingerprint.
Never train or select on it. In float32 a symmetry check would need a tolerance and a
misclassification audit.

Here is a reproducible lower bound using the five-state parameters and transition matrix in
`v1_sim_params()`. Use `d = 1/8760`, `a = 1 − kappa × d`, `b = 1 − exp(−lambda × d)` and jump means
`m`. Start the row distribution `p` in sideways and row vectors `z,v` at zero. For steps 1 through
816, in order, use elementwise products outside the matrix multiplications.

```text
p = p P
z = a * (z P) + p * (mu*d + a*b*m)
v = a² * (v P) + 1[t > 96] * p * sigma²*d
save Z[t] = sum(z)
```

Here `z` tracks the probability-weighted mean log displacement and `v` the weighted conditional
variance contributed by post-entry Gaussian diffusion. Conditional on the regime path, jumps and
initial log level at entry, the subsequent Gaussian terms are independent with the stated propagation.
Integrate them out, then apply Jensen to the remaining exponential. The expected simple return is at
least

$$
\exp\{Z[816]-Z[96]+\tfrac12\textstyle\sum_i v_i[816]\}-1
=\exp(-0.00766643+0.02064827/2)-1 \approx 26.61\text{ bp}.
$$

For the entry cost, the largest regime RMS bound on one innovation is below 0.009 from
`abs(mu)*d + sqrt(sigma²*d + b*(m² + jump_std²))`. By the triangle inequality and `a ≤ 1`, log
displacement through warm-up has RMS at most 96 × 0.009. Thus expected trailing sample SD is at most
`sqrt(24/23) × 0.009 × (1 + 96 × 0.3d)` (the numerical SD floor adds at most 0.000001). Next volume is
at least `1.2M × exp(0.5 N)` for independent standard normal N. Multiply the SD bound by
`sqrt(10,000/1,200,000) × exp(1/32)` for expected impact below 8.7 bp. Including fee on the execution
price gives under 23.8 bp total per invested dollar. That leaves over 2.8 bp on
**1% of NAV in one scenario out of five**, a lower bound of only 0.0056 bp of mean NAV. The exit fee
alone exceeds that guaranteed cushion. This example explains why ruling out *all* positive policies is
too strong and why proving one exists would be scientifically uninteresting.

## 2. Where a real edge might survive

The [data decisions](decisions/DATA.md) and [feature registry](../experiments/data/FEATURES.md) imply
at most **20** eligible names each month, drawn from the 165 historical members including delistings.
The full-period top 60 and a static 165-name ranking both leak. Spot plus idle USDT, gross at most
one, offers no free short leg. A bull market can deliver a high absolute Sharpe with negative
selection skill. Report absolute performance, net active returns versus the same exposure in eligible
equal weights, and sensitivity to BTC and market beta separately.

### Cost and Sharpe ranges for deciding what to test

The [native replay](../experiments/envs_real/README.md) assumes 10 bp taker, 2 bp BTC/ETH or 10 bp
other half spread, plus daily volatility times √(parent notional / ADV). The
[Binance regular spot schedule](https://www.binance.com/en/fee/trading) supports 10 bp as a reference.
Historical tiers, promotions, spreads and impact still need dated evidence. At 5% daily volatility and
0.01% of ADV, impact is 5 bp, giving **17–25 bp one way**. At 0.1% it is 15.8 bp before fees and
spread, if the order can even fill. With uniform volume the 1% participation limit allows only 0.01 /
24 ≈ 0.042% of ADV per hour. A 20% position in a 1M book requires about 480M daily volume to establish
in one such hour, rising to about 524M with one of twelve slices lost to delay. Use observed slices
for the actual test.

No cited study estimates next year's net Sharpe for this universe and fill rule. Giving fitted-looking
ranges would be misleading. The table gives **conditional planning ranges**. I use zero gross as the
null, half the requested Sharpe (0.75) for a weak positive case, the full target (1.5) for a strong
case and 2 as a stretch for a combination. These are deliberately round sensitivity inputs. They carry
no probability interpretation. Negative gross is possible. My confidence concerns the proposed
mechanism surviving costs. I would put little weight on the upper endpoints.

Let T be annual traded notional / NAV, counting purchases and sales. At assumed annual portfolio
volatility 50%, holding volatility fixed, subtract `T × [0.0017, 0.0025] / 0.50` from gross Sharpe.
Net ranges pair the worst cost with zero gross and the best with the optimistic case. At half that
volatility the drag doubles. T is a proposed activity range, never a measured turnover. For example,
replacing 10–50% daily gives 73–365, and 5–10% hourly gives 876–1,752.

| Candidate and clock | Gross → net annual Sharpe scenario | T per year | Capacity, likely decay and confidence |
|---|---|---:|---|
| Weekly cross-sectional momentum | 0–1.5 → −0.52 to 1.38 | 36–104 | Medium, constrained by the fifth winner. Public and easy to copy. Medium confidence in ranking, low in 1.5 net. |
| Daily loser reversal | 0–0.75 → −3.65 to −0.49 | 365–730 | Low, especially after jumps. Stale prices and spread bounce disappear at execution. Very low. |
| Slow low-volatility tilt | 0–0.75 → −0.26 to 0.63 | 36–52 | Higher in majors. Risk reduction may persist as a return premium fades. Medium for risk control, low for excess return. |
| Slow illiquidity tilt within top 20 | 0–0.75 → −0.26 to 0.63 | 36–52 | Low. Exit costs can exceed this bracket. Limits to arbitrage may preserve gross returns. Low. |
| BTC/ETH lead to lagging alts, hourly | 0–1.5 → −8.76 to −1.48 | 876–1,752 | Very low at the needed speed. Expect competition to erase delays first. Very low. |
| Daily taker-flow tilt | 0–0.75 → −1.83 to 0.50 | 73–365 | Medium for a slow filter, low on bursts. Public flow is rapidly incorporated. Low. |
| Weekly ranks plus a market trend gate | 0–2 → −0.52 to 1.88 | 36–104 | Medium. Common exits can bind simultaneously. Whipsaw and changing cycles threaten timing. Best spot chance, still low for 1.5. |

A weekly book needs **1.62–2.02 gross** just to leave 1.5 net across those turnover and cost
endpoints. The hourly example needs 4.48–10.26. This is why I would trade less often even with hourly
forecasts. The figures omit any additional adverse price drift during execution. Actual net returns
and volatility must come from replay.

### Evidence and reasons to discount it

- [Liu, Tsyvinski and Wu](https://www.nber.org/papers/w25882) find a crypto momentum factor alongside
  size and market exposure. Their long-short evidence motivates testing winner ranks, with no
  assumption that the long leg retains the spread.
  [Zaremba et al.](https://www.sciencedirect.com/science/article/pii/S1057521921002349) link daily
  reversal to illiquid coins and find continuation in the most tradeable names. This is a reason to
  include reversal as a falsifier and to check prices after a delay.
- [Pyo and Jang](https://www.sciencedirect.com/science/article/pii/S1544612326003818) report a
  low-volatility effect on Binance with a sample overlapping ours.
  [Evidence on idiosyncratic volatility](https://www.sciencedirect.com/science/article/pii/S0275531920301926)
  points the other way for a different risk measure.
  [Liquidity and market efficiency in cryptocurrencies](https://www.sciencedirect.com/science/article/pii/S0165176518301320)
  finds no clear illiquidity premium. Treat volatility as a sizing input and liquidity as a constraint
  first. Spot bars cannot harvest an options variance risk premium.
- [Albers et al.](https://arxiv.org/abs/2108.09750) study subsecond cross-market BTC price discovery
  and fee sensitivity. Extrapolating to hour-old moves between coins is a large leap.
  [Doan and Vo](https://www.sciencedirect.com/science/article/pii/S0890838925001520) find information
  in interactions across markets. Our `taker_imb_24h` is buyer-initiated quote share minus 0.5. It
  misses cancellations, queue depth and derivatives flow. Require incremental prediction beyond past
  return and volume after publication and fill lag.
- [Liu and Tsyvinski](https://www.nber.org/papers/w24877) document time-series momentum in an earlier,
  narrower market. A BTC trend gate could avoid some common drawdowns. Test the identical gate on the
  equal-weight control. If both improve equally, credit timing and withdraw the coin-selection story.
- **Carry requires new data.**
  [BIS, Crypto carry](https://www.bis.org/publications/working-paper-1087-crypto-carry) documents
  large, variable BTC/ETH futures basis and crash exposure. A deliberately favorable example at 10%
  annual gross carry and 5% annual hedged volatility gives gross Sharpe 2. Beating 1.5 net requires
  total drag below 2.5 pp. At 1–4 pp assumed drag, net is 1.2–1.8. For one matched unit per capital
  unit, quarterly round trips on both legs trade 16 units annually, with the spot leg alone costing
  1.36–2.00 pp at the example rates. Continuous rolls differ. Capacity depends on the thinner leg and
  collateral. Crowding can compress basis. Confidence in transferable net performance is very low.
  Obtain synchronized futures quotes, expiry rolls or actual funding settlements and as-of rates,
  margin, liquidation, haircuts, financing, outages and fees before modeling. A perpetual's next
  funding payment is uncertain. Exclude both strategies here.
- **Execution savings have no standalone portfolio Sharpe.** For identical orders with T = 52, zero to
  5 bp saved per traded dollar would add 0–2.6 pp a year, roughly 0–0.052 Sharpe at 50% volatility.
  For example a 1.5 gross book paying 25 bp falls to 1.24 net, or 1.29 at 20 bp. More size raises both
  opportunity and non-fill risk. A mechanical saving from crossing less may last, a public timing
  signal may decay quickly. Medium confidence in reducing avoidable turnover, low in predicting
  five-minute fills.

No defensible percentage decay since publication is available for these implementations. Record the
first public date of each hypothesis, show pre/post results where possible, and tabulate 2022–23
versus 2024–June 2026 without changing weights. Dates overlapping a paper's estimation sample cannot
supply independent replication. Show the post-publication sample length even when it is zero.

## 3. What hierarchy would have to earn

My prior favors supervised ranking plus a constrained optimizer. Every eligible coin supplies a
forward label even if the policy never buys it. A simple benchmark maximizes forecast return less a
covariance risk penalty, linear cost on absolute trades and impact proportional to trade size to the
power 1.5, subject to cash, position and participation constraints. This gives a reason to hold
through a small forecast change. Freeze any risk aversion and covariance estimator on training data
before evaluating such a benchmark.

Hierarchy is most plausible when the slow decision specifies **how much and by when**, and the fast
decision responds to remaining inventory, realized volume surprises, tracking risk and scarce cash
shared across simultaneous orders. Test three separable effects.

1. Hold allocation and deadlines fixed. Compare immediate capped trading, TWAP, a causal
   forecast-volume schedule and EOA on the same arrival states. Use signed implementation shortfall
   including fees and opportunity cost of residual quantity. Require comparable completion, tracking
   error and tail loss. Also replay end to end since counterfactual fills change later inventory.
2. Hold TWAP fixed. Compare rule, supervised optimizer and SPA with identical data and constraints.
   Give flat the same slow trading opportunities, hold action, market inputs and access to portfolio
   state. Match tuning, seeds and environment steps, report parameter counts, wall time and FLOPs.
   Compare the joint HRL policy with a flat policy also allowed to act at the finest cadence.
3. Attribute gains to lower turnover, better ranking or execution using the crossed comparisons. An
   execution-only win supports a cost-control claim. If a static schedule or simple gate accounts for
   it, publish that finding. No inference about removing the tactical layer follows from a two-arm
   contest.

In [real replay](../experiments/envs_real/env.py), impact telescopes within each hourly parent. Merely
slicing cannot save that charge at fixed total notional. Across hours it resets. Reprice linked orders
as one metaorder to expose artificial gains. Bars cannot identify passive queue priority. Use
[XL](../experiments/envs_xl/README.md) to break policies under crash, drought, correlation and
volatility shifts, with explicit fees. Its simulated queues, factor structure and flow are
assumptions. [Protocol XL](protocol-xl.md) forbids using those results to support v2.

## 4. A bounded development study

**Lock before viewing any new outcome.** This is a separate exploratory signal study. The
[item B proposal](b-evaluation-plan.md) names HRL2 minus flat daily Sharpe as primary. Keep its
hierarchy family, paired seeds and power analysis separate. The absolute target cannot replace that
endpoint after seeing results.

### One batch of eight candidates

Use [splits.json](../experiments/data/splits.json) literally. 2018 supplies history only. Each fold
fits from 2019 to its stated training end, leaves 30 days, uses its six-month validation segment for
plumbing and diagnostics only, leaves 30 days again and scores the following half-year. Run all nine
folds by locked script without human intervention between them. Later training may use matured past
blocks. Concatenate each candidate's nine nonoverlapping test blocks from January 2022 through June
2026 once. They are **development** data, already potentially familiar to the researchers. Never
sample 2026 H2 or train on its labels.

- Use monthly `pit20_union` with `eligibility="pit20"`, mandatory exits and listing-episode masks. At
  each decision require a present bar and finite required features before zero-filling. Test
  truncation at decision time, future-data perturbation, and a reused ticker. Fit all preprocessing
  and labels strictly inside training. No survival filter on the next week.
- Four scores, descending, in fixed tie order, are `ret_168h`, `-ret_24h`, `-sigma_1d_30d`, and one
  ridge forecast. For ridge use these three inputs plus `taker_imb_24h` and log ADV, each converted to
  within-date percentile rank centered at zero. Fit on daily UTC snapshots to the next seven-day
  simple return less the eligible mean, including write-offs and forced exits, then cash. Minimize
  date-averaged cross-sectional MSE plus 0.01 times squared coefficient norm, no intercept. Drop dates
  whose label would cross the training boundary. No penalty sweep.
- Cross each score with either full exposure or a fixed gate that permits buying only when BTC's
  trailing 90-day return is positive, moving to cash otherwise, including when missing. Reassess
  weekly. Allocate 20% each to the top five, unused slots to cash, ties by symbol. Use identical gates
  on equal-weight benchmarks. Match the benchmark's target gross to the candidate at each decision
  and report realized exposure differences. Include cash, ungated equal weight and BTC and ETH holds
  as context.
  Controls cannot win selection.
- Start each block in cash. Use consecutive 21-day cycles, decisions at 00:00 UTC on days 0, 7 and 14,
  target zero throughout day 20. Truncate the final cycle with the same one-day exit reserve and skip
  entries with less than seven days remaining. Work each rebalance for one hour via TWAP, then hold
  filled units until the next decision except for compulsory sales. Count misses. Charge zero recovery
  on any unsold terminal residual and retire it explicitly in the evaluation ledger. Report that
  conservative loss separately. Carry realized wealth forward within blocks. This deliberately pays
  for periodic exits and bounds planned holding plus liquidation at 21 days. Seven days for labels
  plus 21 for holdings fit the 30-day embargo. Keep each holding, order, training sample and label
  inside its segment. Only the frozen fitted model passes forward.
- Primary sizing is 1M USDT, one five-minute bar delay, next available slices at bar VWAP, zero fills
  without trades, 1% cap, full delisting haircut. Apply the same costs and boundaries to matched
  benchmarks. Calibrate or justify assumptions from training-era fee and quote evidence before freeze.
  Without that evidence describe results as **conditional on modeled costs**. The
  [single-asset adapter](decisions/DATA.md) permits stale-price trading in gaps and is unsuitable for
  this claim.

Log the entire grid in advance. Append every run's hash, data checksums, split, parameters, seeds,
dependencies, attempt, failure, exposure, fills, costs and daily returns, including nulls. Rerun
infrastructure failures identically. A missing strategy series blocks selection until resolved. A
bankrupt strategy keeps its loss and stops in cash. No dropping bad dates, alternative universes,
hidden feature attempts, favorable seeds or refits after inspection. Publish the whole ledger. Count
any additional selectable variant and all prior relevant searches in multiplicity. If prior trials
cannot be reconstructed, label the correction a lower bound on search exposure. Dated amendments state
outcomes already seen.

### Scoring and uncertainty

1. **One market path.** Compute UTC daily simple equity returns over idle USDT at zero yield,
   including cash days. Reconstruct gross P&L on the same fills by adding back explicit costs. Keep
   timing losses and missed fills visible. Report gross and net annualized daily Sharpe
   `S = sqrt(365) × mean / sample SD`, drawdown, loss CVaR, turnover, gross exposure, beta, costs,
   participation and fill ratios by fold and pooled. Zero variance gives undefined Sharpe and cannot
   win. Rank undefined cells last in CSCV and flag degenerate splits. If a candidate series is degenerate,
   report DSR as unavailable and halt promotion. Rank once by pooled base net S, ties by score order
   then ungated first. If the winner fails a gate, stop. Do not promote the runner-up.
2. **Dependence.** Following [Lo](https://alo.mit.edu/research-page/the-statistics-of-sharpe-ratios/),
   also show long-run risk by replacing the daily SD with the square root of the Bartlett HAC long-run
   variance at 21 daily lags. For the primary S, form paired studentized stationary block bootstrap
   intervals on whole daily return vectors across candidates and benchmarks, 10,000 replicates, mean
   block length 21 days, sensitivities 7 and 42. Respect fold boundaries. Studentize with the HAC
   covariance of daily returns and squared returns via the delta method. This keeps serial
   correlation, skew and tails in the calculation. See
   [Ledoit and Wolf](https://www.ledoit.net/jef2008_abstract.htm). Report two-sided 95% intervals,
   one-sided simultaneous lower bounds and paired active mean and Sharpe differences. Resample RL
   seeds within arm pairs separately if applicable. Coins, seeds and overlapping labels do not extend
   market history. Few cycles and nonstationarity can defeat even robust intervals.
3. **Selection diagnostics.** Report
   [Bailey and López de Prado's deflated Sharpe ratio](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf).
   In daily units let s be the winner's Sharpe and s₀ the expected maximum under zero skill, using the
   SD across trial Sharpes times `(1−γ) Φ⁻¹(1−1/N) + γ Φ⁻¹(1−1/(Ne))` with Euler's constant γ. Report
   `Φ((s−s₀) sqrt(n−1) / sqrt(1−skew × s + (kurtosis−1) × s²/4))` with raw kurtosis and n daily
   observations. Show N = 8 and sensitivity to larger historical trial counts. Report the trial
   correlation matrix alongside the nominal count. This approximate independent-trial calculation
   tests against selection noise. Use a paired block bootstrap of centered returns for the null
   maximum across correlated trials. DSR alone cannot establish S > 1.5.
4. **Instability.** For
   [CSCV and probability of backtest overfitting](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf),
   split the aligned development return matrix into 18 calendar quarters. For all 48,620 choices of
   nine quarters pick the highest Sharpe on that half and rank it on the complement, worst = 1. Report
   the fraction below the complementary median, midranks for ties, rank distribution and performance
   degradation. Never retrain on these unordered partitions. Overlapping combinations are dependent.
   This diagnoses selector instability.
5. **Threshold.** Test the composite null S ≤ 1.5, separately from zero skill. A transparent planning
   approximation for independent Gaussian daily returns over Y years is
   `SE(S) ≈ sqrt((1 + 1.5²/(2×365))/Y)` from the variance of the sample mean and SD. One-sided 5%
   Bonferroni across N candidates requires `S > 1.5 + Φ⁻¹(1−0.05/N) × SE`. With 1,642 days (about 4.5
   years) this is **2.68 for eight trials**, versus 2.28 for one and 3.05 for 100. If dependence
   leaves three effective years, eight require about 2.94. A regime change could invalidate this
   planning calculation. Require the actual simultaneous lower bound above 1.5 using the paired
   bootstrap maximum of studentized errors across the full trial family. Use the same procedure
   against zero for a weaker edge hypothesis. Apply Holm over additional declared confirmatory
   contrasts and simulate power before freeze.
6. **Economic vetoes.** Replay all eight at 0.1M, 1M and 10M, crossed with 0.5×, 1× and 2× fee, spread
   and impact, delays 0/1/2 bars and delisting haircuts 0/50/100%. These 81 cells per rule cannot
   select a variant. Show where net active mean turns negative or intended notional completion drops
   below 95%. Report capacity as the largest tested size with positive active mean and at least 95%
   completion under doubled costs, without extrapolation. Measure completion against original decision
   notional, counting retries only once. Check linked impact, worst fold, removal of each quarter and
   concentration by coin. Require positive net and matched active means at 1M even at 2× costs with
   two bars' delay and full haircut, at least 95% completion, positive active means in at least six
   folds at base, DSR ≥ 0.95 and PBO < 0.25. These proposed vetoes have no calibrated significance
   level. Require a positive simultaneous lower bound on active mean for a selection-edge claim. A
   smaller credible edge can be worth reporting even if the 1.5 hurdle fails.

**Only one prospective evaluation.** Before 2027 begins, tag the exact winning rule if eligible, final
training cutoff (through June 2026 with matured labels only), universe construction including newly
qualifying names, weights, seeds, controls, costs, hypotheses, multiplicity, failure policy and
executable report. Predefine any permitted causal feature history across the gap. Keep the download,
build and sampling guards closed until the single authorized run after calendar 2027 is complete. If
the design misses registration, do not claim prospective confirmation. Run all frozen comparisons
together once, release failures too, and never tune on that year. An observed 2027 S > 1.5 is a
one-year observation. Even for a single untouched test the same idealized calculation needs about
**3.15** for a one-sided 95% lower bound above 1.5. Use the robust bound in practice. Before that run,
label all real-market findings in v2 as development evidence.

## 5. Ranked experiments and stop rules

The ranking reflects information value. M1 can proceed independently after human freeze. The roughly
USD 120 ceiling need not be spent. For new work I give workload and **spending caps**, since no timing
exists for this 165-column policy loop. At the [sizing rate](m1-sizing.md) of USD 0.89 per 4090-hour,
reserve at most 2 GPU-hours for M1, 2 for a new pilot and 20 for conditional policy work (24 hours,
USD 21.36 before setup, storage and idle time). Reprice before launch. The separate XL budget stays
separate.

| Rank | Question and implementation | Compute and decision |
|---|---|---|
| 1 | **Can simple selection pay for itself?** Build a chronological runner on `experiments/data/` and `envs_real` using `episode_starts`, `reset_at`, `step_hour` and actual fills. Add the eight scores/gates, matched controls and a ledger reconciling gross return, each cost, missed orders and net NAV. Report cross-sectional rank correlation with the next week's returns alongside realized P&L. | CPU only. 8 × 1,642 × 24 = 315,264 portfolio hours before controls. Budget one CPU host-hour for the base replay after panel loading. Stop on any timing or accounting failure. If even gross active performance fails, publish and close the signal search after the registered diagnostics. |
| 2 | **Is the apparent edge investable?** Run the full stress grid as part of the same batch. Add cross-hour repricing, paired bootstrap, DSR and CSCV. Compare net returns against the gated basket, including delistings. | CPU only. 25,536,384 portfolio hours including base, before controls. At 1,000 hours/s that is 7.1 host-hours, a conditional estimate. Time a training slice first. Allow 12 CPU host-hours including inference, revise the estimate without seeing scores if needed. Stop promotion on any veto. No new screen. |
| 3 | **What did v1 actually test?** Keep the [M1 draft](protocol-m1.md) design as piloted. Resolve §13 explicitly, retain A1's timing-run disclosure and A2's ten paired seeds, freeze by human sign-off and run `experiments/m1/run_campaign.py` once as specified. Keep three rates, 30-day endpoint, H1–H5, margins, Holm and failures. | [Measured phase A plus estimated B](m1-sizing.md) implies 1.50–1.93 GPU-hours, USD 1.34–1.72. Power at 0.5 pp or the 0.25 pp non-inferiority margin says little about tiny effects or market Sharpe. End after that comparison. Report near-cash behavior even if a small difference clears Holm. No reward rescue or replacement by XL. |
| 4 | **How much is execution worth?** Use the fixed ungated weekly momentum parent stream regardless of its rank. Add a matched-order harness around `decide`, `exec_obs`, `execute`, `finish_hour`. Compare capped immediate, TWAP and training-only time-of-week volume profiles. Measure opportunity cost and tail shortfall at fixed completion. | CPU only, three schedules × 39,408 hours per size before stress. Cap at two host-hours for reference runs. If nearly all orders complete and robust differences are below 1 bp per traded dollar, deprioritize RL. At T = 52 that scale is only 0.52 pp per year. No schedule enters the eight-way selection. |
| 5 | **Does hierarchy buy anything beyond the optimizer?** Only if there is execution headroom or a robust signal. Separately register the comparisons in §3. Reuse `m1/ppo.py`, recurrent nets and paired analysis conventions. Build masked multi-asset heads, a real-data rollout and an inventory-aware EOA. Compare at least ten paired seeds per learned arm under item B. Use XL stress only as a diagnostic. | Time one training-only GPU pilot, then project all folds, seeds and fits before committing. Stop if the 20 GPU-hour cap cannot cover the balanced design, or if the paired gain disappears with matched cadence, costs or completion. Report incomplete work as exploratory. No alternate 2027 entrant. |

The [CPU benchmark](envs-real-sizing.md) measured 15,571 hourly steps/s for 60 columns at batch one,
environment only, on a different diagnostic universe. The 1,000/s illustration is a planning
requirement to check against a timed run. Neither that benchmark nor M1 GPU throughput establishes
multi-asset training throughput. No optional study can turn these same development dates into fresh
observations.

## 6. Verdict

A net Sharpe above 1.5 is possible in one crypto year. Sustaining it looks unlikely.<br>
Checking the pilot against the simulator equations supports freezing M1 and reporting near-cash outcomes.<br>
The best next step is a predeclared weekly momentum test against an equally exposed basket in the native Binance replay.<br>
Eight trials imply a development hurdle near 2.68 under ideal assumptions. Check dependence, doubled costs and capacity.<br>
Reserve 2027 for one locked evaluation and credit HRL only for gains over matched simple controls.
