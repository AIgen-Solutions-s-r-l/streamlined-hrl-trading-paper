# Autoresearch review 1 — what survives the cost of capital?

Part of [#8](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/issues/8) · 18 December 2026 · [snapshot b89bc9f](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/tree/b89bc9f5b01964023cb54cfc23dde55b7834ab21)

**Stop after E5. Leave the seven optional trials unused.**
Keep both negative decisions. E4 exposed a real measurement problem, but repairing it mainly removes
volatility. C1's [funding plus basis](e4-results.md#L103-L117) contributed about 3.06% of capital before
costs, already below the [4.08% bill benchmark](../checks/e5_prereg.out#L16-L26). The one lead worth a
data audit is BTC quarterly basis with BTC itself posted as collateral.

This is a static review with the authors' conclusions visible. I checked the three compressed ledger hashes
against their run records. I also checked run keys, statuses, trial IDs, cells, folds and selected targets. I did not
load market panels, run tests or backtests, or calculate strategy returns. Performance figures below are
published numbers. Estimates are arithmetic on quoted inputs. I could not verify the issue text (GitHub
returned 404), private run order, historical quotes or unpublished fills. Line references use the snapshot
above unless a runner commit is linked.

## Findings, most consequential first

### 1. The development gates can admit a false discovery

**Verified.** [E1 statistics, lines 49–67 and 98–111](../checks/e1_stats.py#L49-L111) estimate a 21-lag HAC
standard error for display. The binding threshold uses an iid Gaussian planning error. DSR uses skew and
kurtosis with the full day count and compares against an estimated maximum under the null, a different
question from clearing 1.5. [E4, lines 267–295](../checks/e4_stats.py#L267-L295) pools very different
trials. [E5, lines 235–264](protocol-real-e5.md#L235-L264) even mixes 16 zero-based ratios with one excess
ratio. Moving only one benchmark changes the dispersion penalty. Dependence can move the true uncertainty
either way.

Even granting valid individual tests, the nominal error allocations through E5
sum to
`10 × .05/10 + 6 × .05/16 + .05/17 ≈ .0717` ([batch sizes](autoresearch.md#L53-L56), [thresholds](autoresearch.md#L100-L110)).
That is a union bound for the SR screens, and does not estimate the actual false-positive rate. The first
batch alone allocated .05. Updating the denominator cannot retroactively control the whole search at 5%.
Correlated trials do not invalidate Bonferroni, but adaptive choice on reused observations can invalidate
the individual tests.

**Consequence.** A development pass can only nominate a candidate. Keep the existing gates. For any new
batch also require at least the [K = 24 hurdle of 2.8530](../checks/e5_prereg.out#L3-L14) and a simultaneous
one-sided lower bound above 1.5 allowing serial dependence, with block length and sensitivity fixed in
advance. Even that cannot restore independence. Before opening any author-authorized prospective sample,
freeze one candidate, one horizon, costs, failure treatment and a one-sided dependence-aware test of excess
SR ≤ 1.5. No second choice or interim looks. Even at the optimistic iid planning error, one year and one
test require roughly `1.5 + 1.645 × √(1 + 1.5²/730) ≈ 3.15` observed.

### 2. The contract match uses prices beyond the cutoff

**Verified.** [build_perp.py, lines 139–157](../experiments/data/build_perp.py#L139-L157) checks the median
absolute log price ratio over the **entire** overlap and
[lines 261–275](../experiments/data/build_perp.py#L261-L275) assign the result back to its first hour.
[The cutoffs](../experiments/data/perp.py#L47-L51) are 24 common hours and 0.02. This tests future basis,
precisely the quantity a carry study cares about.
[BTC and ETH metadata](../experiments/data/perp_universe.json#L346-L356) extend through
[November 2026](../experiments/data/perp_universe.json#L658-L668). A truncation test on
[already built arrays](../experiments/edge/tests/test_e4.py#L80-L111) cannot catch this.

Separately, [E1, lines 67–72](../experiments/edge/e1.py#L67-L72) calls a
[full-column loader](../experiments/envs_real/data.py#L109-L141) before slicing. So did
[E4 at f7da96a, lines 85–92](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/blob/f7da96a124ce7325313abf1a4cf5c07c5ff3695d/experiments/edge/e4.py#L85-L92).
Both builds extend beyond June ([spot](../experiments/data/build_report.json#L1-L5),
[perps](../experiments/data/build_report_perp.json#L1-L5)). The
[never-loaded claim](autoresearch.md#L87-L94) is too strong. E5's
[end_hour](../experiments/envs_carry/data.py#L155-L167) fixes the array read, but inherits the join. Also
keep [p_funding_missing, lines 111–127](../experiments/envs_carry/data.py#L111-L127) audit-only. It
backdates information from the *next* event.

**Impact unverified.**
[Zero candidate episodes were rejected](../experiments/data/build_report_perp.json#L18-L33), and both major
medians are far inside tolerance. I found no evidence of a trade selected on H2 returns or any 2027 access.
Freeze contract identities from dated specifications or admit a match only after a trailing check. Verify
prefix equality starting from raw inputs, including membership, before relying on the result.

The signal and training clocks look sound. [E1 training](../experiments/edge/e1.py#L189-L205) ends labels by
the training boundary, [monthly ranks](../experiments/data/build.py#L100-L120) use
[prior volume](../experiments/data/universe.py#L89-L109), and
[E4 funding features](../experiments/data/perp_features.py#L143-L163) exclude settlement at the decision
close. One subtlety for C2–C5 is that
[the specified open left endpoint](../experiments/data/FEATURES.md#L71-L76) also excludes the event exactly
a week earlier. At midnight with regular eight-hour payments, the seven-day window contains 20 events
and the 24-hour window contains two. [Annualizing by 365/7](../experiments/edge/e4.py#L150-L153) thus
maps a constant 1 bp payment to 10.43%, below the [10.95% reference](protocol-real-e4.md#L93-L97). Threshold
crossings and rankings across frequencies may change. C1 uses neither signal.

**Timing assumption to verify.** Although the rate feature lags,
[settled cash enters the wallet immediately](../experiments/envs_carry/env.py#L275-L291).
[The next target reads that wallet and pool](../experiments/edge/e4.py#L375-L405) at the same timestamp.
Even C1 can respond to the payment through sizing or the margin trigger. That is causal if the updated
balance is observable before orders start. The archive does not establish that ordering.
[Delaying payment a whole interval](protocol-real-e4.md#L135-L142) changes who earns it. It does not isolate
a short reporting delay.

### 3. A broken hedge can still reconcile

**Verified.** [Carry fills, lines 208–229](../experiments/envs_carry/env.py#L208-L229) use both markets'
completed next-hour volumes and VWAPs to match the smaller fill fraction, but
**only when both markets trade**. If one cannot trade, the other can fill alone. A liquidation before the
fill also cancels only the perp fill [at lines 239–253](../experiments/envs_carry/env.py#L239-L253).
[E4, lines 398–418](../experiments/edge/e4.py#L398-L418) can then keep a spot holding inside the band with
no short because the low-margin trigger requires a nonzero short. The
[reported one-leg case](e4-results.md#L302-L304) concerned liquidations. Other occurrences are unverified.

[Lines 290–308](../experiments/edge/e4.py#L290-L308) reconcile pool plus spot plus marked wallets, but
measure `abs(sum(delta))`. Offsetting dollar exposures in different tokens can hide large individual breaks.
[Basis P&L](../experiments/edge/e4.py#L451-L467) includes any such directional P&L.
[Top-ups](../experiments/edge/e4.py#L298-L307) count cash allocations only outside trade hours, missing
deposits during trades. [C6, lines 285–315](../experiments/edge/run_e4.py#L285-L315) correctly adds sleeve
NAVs and costs but reports only carry spot P&L, and its residual is the worse sleeve residual. The
[separate sleeve attribution](../checks/e4_stats.py#L180-L196) is the appropriate reconciliation.

**Execution risk.** Neither [E1's 1.25](e1-results.md#L79-L81) nor [E4's 0.84 USDT](e4-results.md#L14-L18)
maximum hourly discrepancy bounds execution bias. Require per-name unhedged units, gross absolute delta,
time to repair, actual wallet flows and independent daily reconciliation including terminal charges. Model
asynchronous fills and failed hedges. Full-hour extrema applied both before and after a fill can also invent
a liquidation if the high preceded entry.

### 4. Stale marks depressed C1’s reported Sharpe against zero

**Verified.** The [legacy carry and trade substitution](../experiments/envs_carry/data.py#L93-L108) explain
how a stale short against live spot creates paired daily jumps. [E4, lines 45–64](e4-results.md#L45-L64)
reports 1.36% → 0.38% volatility and 1.77 → 6.27 SR at the same rounded 11.43% total. The mark also enters
[margin and funding](../experiments/envs_carry/env.py#L260-L288). Equal rounded totals do not prove that
*only* variance changed. Trade highs and lows remain proxies for liquidation marks.
[E5's gap audit](protocol-real-e5.md#L99-L121) still shows a two-hour spot outage for both names.

[E5's published comparison](../checks/e5_prereg.out#L16-L26) is 2.42% net versus 4.08% on **all** capital, a
−1.66 point gap. That informs expectations for D1, whose result is still unknown.
[The D−2 lag and daily accrual](../experiments/data/riskfree.py#L121-L139) are reasonable conventions.
[Treasury](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_bill_rates)
describes secondary-market quotations and a 365- or 366-day basis. A fixed divisor of 365 is an
approximation. Historical publication vintages and an executable rolling bill portfolio are unverified.

### 5. E5 needs deterministic stress accounting before anyone sees outcomes

**Protocol risks, implementation unverified.**
[Grid lines 111–154](../experiments/edge/grid_e5.json#L111-L154) define daily excess but leave “cumulative
excess” ambiguous. Specify relative wealth `Π(1+r)/Π(1+rf) − 1` for the wealth comparison and disclose other
readings if they disagree. Charge the D0 loss against pre-shock wealth, scale short units too and prevent a
fictitious depeg recovery across a cash reset. A loss at exactly the break-even fraction fails the
nonpositive test, so strict `L* < 0.20` misses equality. With size-dependent impact, a haircut of terminal
wealth need not equal a path rerun. Use the actual stress for the veto.

Freeze calendar-date versus ordinal-day mapping after February in leap years and whether stressed funding
changes subsequent fills via wallet cash. The grid says fills stay unchanged. ADL re-entry must override the
missing-short band problem. [The grid's global D0](../experiments/edge/grid_e5.json#L111-L122) takes
precedence over [the own-block test wording](protocol-real-e5.md#L312-L319). Extreme dates are hindsight
scenarios only. Record interpretations before the run without weakening any veto.

**Possible false negative by design.** For a stress with one exactly −20% excess day, the smallest sample SD
at a given other-day mean `a` occurs when all other days equal `a`. It is `(a + .20)/√T` for positive `a`.
Thus even SR ≥ 1 requires `(T−1)a − .20 ≥ √(T/365)(a + .20)`, or about **13.9% annualized** on the other
days at T = 1,642. This illustrative bound assumes the entire day's loss is 20%. It shows why the
[exchange-loss veto](protocol-real-e5.md#L216-L223) can dominate the
[2% usefulness floor](protocol-real-e5.md#L266-L280). A fragile result can still contain a premium.

### 6. Costs and target constraints cut both ways

**Verified.** [E1, lines 293–305](../experiments/edge/e1.py#L293-L305) solves T10 under constraints, then
restores individual old weights inside the band as
[the grid instructs](../experiments/edge/grid_e1.json#L93-L96). In the
[published E1 ledger](../results/edge/e1/ledger.jsonl.gz), filtering T10/base decisions, **15/230** have
`target_gross > 1.00001` and **68/230** have a target above 0.20001. Decompressed JSONL line 515, fold 4 day
56, has gross 1.020385. Line 389, fold 3 day 119, has a 0.218993 weight.
[Execution rescales total gross](../experiments/envs_real/env.py#L210-L225) without reimposing the
individual cap. These are pre-execution targets. A hard final cap would require a feasible band rule and a
new trial.

[E1 sales fund purchases at the same bar VWAP](../experiments/envs_real/env.py#L267-L305). Both engines
reserve up to 15 percentage points for marginal impact alone at base scale
([E4 budget](../experiments/edge/e4.py#L245-L247)), potentially suppressing buys. Doubling costs can also
change fills. Conversely [E4's hourly impact](../experiments/envs_carry/env.py#L231-L237) resets across a
[four-hour order](../experiments/edge/grid_e4.json#L51-L57). With constant inputs below the cap, four equal
pieces cost half as much in square-root impact as one parent, since `4(Q/4)^1.5 = Q^1.5/2`. Actual
persistence, spreads, maker queue losses and slippage are unverified.

**Interpretation.** [E1's 27–73% fills and half-size sensitivity](e1-results.md#L105-L119) weaken the case
for a hidden edge. Neither establishes what full execution would achieve.
[Compulsory cycle exits](protocol-real-e1.md#L39-L50) also tax slow rules.
[The best gross SR of 0.68](e1-results.md#L39-L45) leaves little case for an execution-only rescue.
[E4's 1% maintenance and zero-cost last-mark settlement](protocol-real-e4.md#L118-L128) may flatter carry,
while its [terminal charge](e4-results.md#L123-L132) may penalize recoverable halts.

### 7. A stable ranking and a complete decision table can mislead

[CSCV](../checks/e1_stats.py#L139-L155) ranks the in-sample winner on complementary blocks.
[E4](../checks/e4_stats.py#L303-L318) then
[gives every trial the same veto](../checks/e4_stats.py#L358-L366). C1 wins 94% of splits against a field
including near-duplicates ([results, lines 93–99](e4-results.md#L93-L99)). A weak rule can inherit a strong
winner's stability, or a strong rule can fail with its batch. The 252 overlapping splits are not independent
replications. [E5's block check](protocol-real-e5.md#L246-L263) measures concentration, leaving cross-batch
selection untouched. Counting conditions cannot prove equal stringency. Seven positive blocks can still
share one long funding regime.

[Series validation](../checks/e1_stats.py#L168-L178) checks row presence and status but accepts nulls as
NaN. Only base and doubled-cost SR get explicit finiteness tests in [E1](../checks/e1_stats.py#L434-L442)
and [E4](../checks/e4_stats.py#L358-L366). An undefined ancillary stress can escape the
[undefined-Sharpe rule](protocol-real-e4.md#L182-L192). Missing liquidation counts
[default to zero](../checks/e4_stats.py#L90-L93). Require exact dates, finite mandatory fields and explicit
event counts before scoring. The [index test](../experiments/edge/tests/test_trials_index.py#L70-L85) uses
rounded values and copied DSR/PBO. It cannot certify borderline decisions. I found no reason to reverse
either published negative.

## Is K honest?

**Yes as a count of selectable rules. Incomplete as a measure of how many answers informed the search.** The
[programme, lines 47–70](autoresearch.md#L47-L70) says every variant counts even if unselectable, then
exempts a diagnostic on selectability grounds. [EDGE, lines 44–47](decisions/EDGE.md#L44-L47) and the
[E5 grid](../experiments/edge/grid_e5.json#L10-L18) use the narrower definition.

| Record | What I verified | Budget treatment |
|---|---|---|
| [E1](e1-results.md#L10-L27) | 1,125 successful run rows, 10 trial IDs, nine folds, five cells | 10. The documented [writer retry](e1-results.md#L188-L194) adds no choice. |
| [E4](e4-results.md#L7-L18) | 756 successful run rows, six trial IDs, nine folds, seven cells | +6. Controls, matched portfolios, fixed sleeves and veto stresses cannot win separately. |
| [A1](../checks/e4_stats.out#L197-L212) | 216 successful run rows, **all six trials** in base and doubled costs, DSR and PBO revisited | +0 officially. [The index](../results/edge/trials.json#L263-L284) names only C1. |
| [E5](protocol-real-e5.md#L21-L40) | Registered, no result in this snapshot | +1 when run, hence 17/24 with at most seven left. |

A1 addressed a documented data defect and could not promote a trial. It still showed which corrected book
cleared the old gates. I would log **six additional looks**, making 23 through D1 if each revised result is
charged once and D1 separately for its new endpoint. Counting only the highlighted C1 would give 18. Neither
is an independent-test count. [Published thresholds](../checks/e5_prereg.out#L5-L14) move from 2.8006 to
2.8094 or 2.8466. The bigger loss is fresh evidence. Keep the official ledger intact, disclose all six
alongside it and count future discretionary variants before viewing results. No promotion from a diagnostic.

**Provenance gap.** [A1 reads trade close, high and low](../experiments/edge/e4.py#L104-L113), which are
absent from [the hashed array list](../experiments/edge/run_e4.py#L44-L77). Its
[dirty run record](../results/edge/e4/diag_markfill/run.json#L1-L42) shares the original data ID. I cannot
independently confirm the [README-only explanation](e4-results.md#L272-L277). Hash all inputs actually
consumed within the cutoff. [The recorded test-suite slip](decisions/EDGE.md#L52) merits disclosure but
supplies no evidence of another selected configuration. Git ancestry establishes commit order, not the
absence of earlier private looks. Use the actual E5 merge hash, since
[the old lookup](../experiments/edge/run_e4.py#L53-L54) finds the grid addition.

## Ranked hypotheses and arithmetic before any trial

These ideas would each require preregistration. All percentages are annual points of **total committed NAV**
unless specified. Idle money earns zero. I use [4.08% for bills](../checks/e5_prereg.out#L16-L24) throughout
for comparability, so the 2% floor requires 6.08% after costs. Published periods differ. These screens
cannot estimate daily risk, joint stresses or prospective Sharpe. For the common 1M USDT size, the
[1% participation limit](../experiments/edge/grid_e4.json#L24-L32) requires 100 times the order value in
accessible volume. That is necessary but insufficient for a paired fill. Each idea would need **one** fixed
trial if pursued, with the full programme gates, no parameter variants and no spending to establish data
availability.

### 1. BTC inverse quarterly basis — data audit only

Buy BTC with 90% of NAV, reserve 10%, post the BTC and short the nearest BTCUSD quarterly against it. Enter
at block start and after each expiry, settle and convert back, flatten before block end. For spot quantity
`q` and entry future `F`, short approximately `qF` dollars of face rounded down to whole contracts.
[Binance contract terms](https://www.binance.com/en/support/faq/detail/d33f37e2c7fe4da3b35ffc904e8fbab5) and
[inverse P&L](https://www.binance.com/en/support/faq/detail/3a55a23768cb416fb404f06ffedde4b2) imply that
before fees and rounding, at settlement index `I`, the coin balance is `q + qF(1/I − 1/F) = qF/I`. Real conversion can
miss that index. Daily marks, early exits and collateral risk still matter.

Leveraged longs pay to defer funding spot. Scarce collateral, exchange exposure and margin constraints can
sustain a premium
([BIS, sections 2–3](https://www.bis.org/publications/working-paper-1087-crypto-carry.pdf)). E1 had no
short. E4 had floating funding and separate cash margin. This changes both maturity and collateral.

- **Screen.**
  [BIS Table A.1, panel B](https://www.bis.org/publications/working-paper-1087-crypto-carry.pdf#page=45)
  reports 13.39% mean and 10.73% median Binance three-month BTC basis, 548 observations within March
  2019–January 2022. These constant-maturity quotes approximate the basis. At four paired round trips a year,
  [E4 major proxies](../experiments/edge/grid_e4.json#L24-L32) give `4 × 2 × (10 + 2 + 5 + 2) = 152 bp` on
  notional, **1.37%** on NAV before impact, extra stub trades and conversion. Gross at the old mean is
  **12.05%**, excess **6.60%**. At the median, **9.66%** gross and **4.21%** excess. Even the mean case
  needs volatility below 4.4% for SR above 1.5.
- **Falsifier.** Sustained quoted basis below `6.08/0.90 + 1.52 ≈ 8.28%` fails this screen before extra
  costs.
  [CoinDesk, 4 September 2025](https://www.coindesk.com/markets/2025/09/04/crypto-markets-today-bearish-sentiment-strengthens-ahead-of-u-s-jobs-options-expiry)
  reported 5–6% across venues including Binance. At that snapshot, gross **4.5–5.4%**, excess
  **−0.95 to −0.05%**. One snapshot cannot establish persistence. Reject at those levels. Also reject if
  daily marked risk or the exchange-loss stress defeats the gates.
- **Data and capacity.** [Spot bars exist](../experiments/data/FEATURES.md#L38-L42).
  [Quarterlies are unfetched](autoresearch.md#L118-L125). Need dated contract listings, multipliers,
  synchronized spot, futures and FX quotes, trades, depth, index, mark ranges, expiry settlements, fees,
  collateral tiers and liquidation/ADL history through June 2026. Historical applicability of current terms
  is unverified. At 1M and 1% participation require roughly 90M of matched volume per leg per entry window,
  more for premium face. Capacity unverified. Do not extrapolate perpetual liquidity.

### 2. C1 with spot pledged as margin — reject

Leveraged perp longs still pay funding. Collateral scarcity could reward a book able to reuse its spot. E1
lacked derivatives and [E4's half-margin stress](e4-results.md#L215-L221) still required separate cash.
Assume optimistically that BTC and ETH support their own shorts, raising matched notional from 47.5% to 95%
without borrowing.

- [C1 funding 3.08%, basis −0.02%](e4-results.md#L103-L117) and [total drag 0.64%](e4-results.md#L71-L74)
  scaled twice give **6.12% gross, 1.28% costs, 0.76% excess**. Linear costs ignore increasing impact. Even
  with perfect collateral credit, costs above four basis points of NAV defeat the 2% floor at this gross. A
  persistent gross premium above `(6.08 + 1.28)/0.95 ≈ 7.75%` on notional would be needed to reconsider.
- At 1M the two legs each total 950k, comparable in target size to [C1 at 2M](e4-results.md#L186-L200). That
  is a liquidity reference only.
  [Spot, perp, marks and settled funding](../experiments/data/FEATURES.md#L61-L82) exist. Historical
  portfolio-margin eligibility, haircuts, liability interest, offsets, concentration limits, tier changes
  and liquidation events are missing or unverified. Any haircut can further reduce capacity.

### 3. Stake C1's ETH half via stETH — reject

Keep isolated margin. Replace only the ETH spot sleeve with stETH and hedge its rebasing ETH units. Protocol
issuance and transaction fees compensate validators for securing Ethereum. Operational risks and withdrawal
delays can sustain compensation. Neither E1 nor E4 held a staking claim.

- [Grayscale's CESR figure](https://research.grayscale.com/reports/staking-101-secure-the-blockchain-earn-rewards)
  is 2.98% over the 180 days ending 28 September 2025, annualized. Even granting it throughout on 23.75% of
  NAV, the increment is only **0.71%**. Using the same [C1 inputs](e4-results.md#L103-L117) gives
  **3.77% gross, 0.64% baseline costs, −0.95% excess** before any incremental friction. Staking alone would
  need `(6.08 − 2.42)/0.2375 ≈ 15.4%` net on that sleeve. Reject even at par.
- ETH spot and perp histories exist. Need
  [rebase and fee history, slashing and withdrawal queues](https://docs.lido.fi/guides/steth-integration-guide/),
  synchronized stETH/ETH depth and prices, gas, transfer latency and bridge or custody constraints, absent
  from the described panels. At 1M the 237.5k sleeve requires 23.75M in the conversion window at 1%
  participation. Exit capacity and discount risk are unverified.

**Other zero-trial exclusions.** [C2–C5](e4-results.md#L103-L125) have at most 2.50% annual funding plus
basis on NAV even before trading costs. Changing the trailing threshold on seen folds has no new payer.
[E1's relative low-volatility signal](e1-results.md#L164-L172) is a rank correlation. It supplies no
executable short portfolio. [Matched exposures diverged](e1-results.md#L85-L119). Without short financing,
fill and hedge evidence, assigning that spread to a proposed book would invent a return.

## Prospective judgment and HRL

My subjective probability is **about 1%** that any of these ideas would clear a full development rule and
then demonstrate a **net excess Sharpe above 1.5** with a one-sided 95% lower bound above 1.5 in one frozen
prospective year, conditional on obtaining the data and attempting the research. I have no calibrated model
for that probability. Two fail even generous economics, and the third needs an old premium to survive
competing capital, daily marking and a severe tail veto. They share exchange risk. I would leave all seven
slots unused unless independent contract and liquidity evidence changes that assessment. A full E5 pass
already stops the loop [by rule](autoresearch.md#L74-L83).

**No distinct role for hierarchical RL.** Contract sizing, expiry rolls, collateral limits and rehedging
have explicit cash-flow rules. An agent cannot create the missing premium or reconstruct absent queues and
margin histories. Only separately validated execution data and evidence of a material sequential execution
problem would motivate a new comparison against simple participation and hedge controls. That would be a
different research question.
