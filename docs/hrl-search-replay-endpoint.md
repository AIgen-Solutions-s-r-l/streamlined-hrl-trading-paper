# HRL search on the replay — design review and options

2026-12-21 · Part of #8 · Decision for the author. No amendment has been adopted.

**Recommend (a). Retire replay confirmation from this search and leave 2026-H2 closed.**
On the development mandate tape, even two executors with hindsight and fewer constraints
cannot generate the cost difference required for a pass. The largest possible pooled gap is
bounded by **1.2101 bp**, against **1.5077 bp required**. The result survives equal weighting
of complete fortnights within folds. This diagnoses the endpoint. It says nothing about which
learned policy would win on shortfall.

The distinction matters for the paper. Costs are almost invariant, but the code charges on
dollars traded. There is no universal impossibility theorem for unseen prices. A formal pass
could even reward trading at *lower prices on sells*. That would be poor evidence of skill at
managing impact.

## What changes when the clock changes?

The [programme, §§4.2–4.5 and 5.5](hrl-search.md) anticipated the lack of scheduling levers.
Its review finding C correctly put the whole VWAP move in timing. The problem is requiring
a large *separate* cost saving after doing so.

Follow [reference_tape, fill_costs, settle and the actual bar and deadline paths in run_episode](../experiments/xl/xl/mtask_real.py),
[Config, _desired_one and _impact_total](../experiments/envs_real/env.py) and the
[spread table](../experiments/envs_real/data.py). For a scored parent let A = |q|, s = sign(q),
B be arrival mark, N = AB, xᵢ absolute units filled at VWAP pᵢ, R = A − Σxᵢ and L the deadline
mark. Ignore floating-point roundoff. In unscaled dollars,

    a = 0.001 + half spread                    (2 bp BTCUSDT/ETHUSDT, 10 bp otherwise, plus the fee)
    I(z) = z min(σ₀ √(z/ADV₀), 0.10)          (0.10 z for unknown inputs)
    Q = Σ xᵢ pᵢ
    C_settle = a R L + I(Q + R L) − I(Q)
    Z = Q + R L = A L + Σ xᵢ (pᵢ − L)
    C = a Z + I(Z)
    T = s Σ xᵢ (pᵢ − B) + R max(s(L − B), 0)
    S = C + T

Each impact increment cancels the preceding total, including across hours and into settlement.
The worse of B and L prices the remainder in **timing**. Only L enters its cost base.
There is no extra spread, fee tier or impact restart at settlement. Doubling scales C for a
fixed path. The policies could respond differently to the resulting account states.

A trading bar admits at most 0.01 × quote volume / VWAP units, zero without a valid trade.
Orders cannot reverse or overfill, sells are holdings-limited and buys can be scaled for
gross exposure (a binding gross cap invalidates an attempt). H and F must work the entire
remainder in the last hour with at least the remaining-bars TWAP request each bar. The cap
still applies. Settlement bypasses it. Compulsory exits share a fixed pace. No-trade windows
and listing ends are excluded by market data for all. The module header says excluded orders
settle without cost, but the exit and deadline paths compute charges before masking. The
calculation here uses the scored mask.

For each parent the cost difference is the secant slope of C times Z_F − Z_H. Sum those
differences, divide by common ΣN and multiply by 10⁴ within each unit. Average over seeds
and then units as in §5.3. At equal Z the difference vanishes exactly. Away from the kink,
writing Z = N(1 + ε), the first change in C/N is

    [a + 1.5 σ₀ √(N/ADV₀)] ε       below the impact cap
    [a + 0.10] ε                   on the capped or unknown branch.

This is first order in price deviations at fixed rates, second order only if both rates and
moves count as small. The global slope bound is a + 0.15. Completion fixes units, never
quote notional. With no remainder, ΔC follows signed timing differences on buys and
opposes them on sells. With settlement, Z also includes favourable deadline moves erased
from T. At constant prices even deliberate non-completion saves zero cost.

## Development check

The [final controls JSON](../results/hrl-search/cpu-real-controls-r3-2026-12-21/controls.json)
and [XL decision record, mandate-real-build](decisions/XL.md) cover 230 weeks, 1,610
directives and 32,362 scored parents of 32,375. The table uses the primary mandate, base
costs and one pooled arrival denominator. All values except unfilled are bp. Unfilled is
measured before settlement. C_settle is already inside C.

| Rule | IS | C | C_settle | Filled move | Raw deadline move | Worst-of uplift | Net settlement timing | Total T | Unfilled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TWAP | 40.151 | 33.993 | 7.041 | −1.154 | −1.150 | 8.463 | 7.313 | 6.159 | 13.85% |
| Immediate | 40.556 | 34.013 | 5.776 | 1.102 | −0.247 | 5.688 | 5.441 | 6.543 | 11.23% |
| Hourly slice | 39.068 | 33.999 | 6.195 | −0.948 | −0.917 | 6.935 | 6.017 | 5.070 | 12.04% |

The raw move is U = r(L − B) with signed r. The uplift is max(−U, 0) **per parent**.
Their sum is max(U, 0). Subtract that from recorded timing to recover the filled move.
Immediate reduces settlement timing by 1.872 bp versus TWAP but loses 2.256 bp on fills.
The largest observed cost separation is only 0.02055 bp. Even the fees differ slightly
(9.9968, 10.0001, 9.9973 bp).

### How much could any two schedules separate?

A bound from three rules alone would be unsafe. Instead relax the decision problem separately
for every parent. Give both sides the future, remove hourly, deadline-pace and account
constraints, keep bar capacities, and allow arbitrary settlement at L for the cost calculation.
Keep compulsory sales identical. Since C increases with Z, the following solves **both extrema
of this relaxation**.

1. Start with all A at L. For the minimum, sort valid bars below L cheapest first. Move as many
   remaining units as possible to each up to its cap. Stop at A or exhaustion.
2. For the maximum, use bars above L, dearest first. Evaluate C at each resulting Z.
   Exchanging any dearer unit for an available cheaper one proves the minimum, and conversely.
3. Sum the parent ranges using the endpoint weights. Any causal pair and any seed average
   lies inside this envelope. It is an upper bound on achievable advantage, not a forecast.

Pooled minimum and maximum are 33.40755 and 34.61757 bp. Against TWAP alone the most one
could save is 0.58516 bp (rounded up). Even allowing F the maximum, N5 implies D ≤ 2.4201 bp.
Condition 2 needs 3.01545 bp from TWAP ex-fee IS of 30.15448. N2 separately requires H below
all three rules (below 39.0682 bp pooled). **Conditions 2 and N5 already conflict here,
so adding N2 cannot help.**

For a closer analogue to confirmation, pair consecutive weeks from each fold's start,
discarding the last week in each odd-length fold. Across 113 pairs the equal-weight mean
range is 1.20931 bp. Recomputing TWAP ex-fee IS pooled on those same 226 weeks gives
30.42215 bp, hence 1.52111 bp needed from costs. This is a development diagnostic.
Individual pair bounds reach 5.173 bp. Neither these weights nor the development MRE can
be substituted for the **13 new fortnights and their own pooled MRE**.

In fact the three gates can coexist algebraically. Consider equal arrival dollars of buys
and sells with the same 12 bp linear charge, negligible impact, ample capacity and identical
relative price paths. Suppose the first bar is 10% above B, a later pre-deadline bar trades
at B and all others are above B. F buys and sells immediately, H does both at the low bar.
For each symmetric schedule the two signed moves cancel. H beats every rule that trades
some quantity high, D and its cost part are about 1.2 bp and the ex-fee base gives the
1 bp floor. This stylised example tests the accounting, without asserting that such a tape
will occur or that an agent can predict the low. **No unconditional verdict on H2 is
possible.** A repeat of the development envelope would rule out a pass.

### Reproduction notes

CPU only, `JAX_PLATFORMS=cpu`, `HRL_DEV_ONLY=1`,
`HRL_DATA_DIR=~/.cache/hrl-paper/dev-2026-07-01` (expanded by the shell). No learned
policy or fitting. Using [xl.real](../experiments/xl/xl/real.py), build the 20-slot source
ending at the exclusive fold-8 test boundary, concatenate `tile_test_block(0..8)` in order
and use `make_market` with horizon 168, `Need()` and test validation across folds. This
uses one development source instead of rebuilding each fold. Run [the three controls](../experiments/xl/xl/mtask.py)
through `mtask_real.run_episode` with default task costs. No bad or gross-bound episode.
IS, cost, timing and unfilled reproduce the committed totals to six decimals.

For scored records at directive index k take bars starting at 12(h₀ + 24k + 1), count
12 × `parents.deadline` (duration in hours), L from the last `mark5`. Use `settled`,
`timing`, `c_settle`, `notional`, frozen `sigma` and `adv`, column `half_spread` and bar
`qv5` and `vwap5`. Reprice in float64, using the common compulsory path at both extrema.
As a check, C evaluated at recorded `traded` reproduces hourly pooled cost within 10⁻⁶ bp.
No data from 2026-07-01 onward entered this review.

## What could H learn here?

On a fixed tape the decisions are when to take a price and how much capacity to leave for
later. Waiting helps a buyer through a fall or a seller through a rise if the order actually
fills. Waiting also risks losing usable volume and paying the adverse side of the deadline
move. Immediate already takes every available unit until done, achieving the minimum
remainder absent account constraints. A policy can trade off that insurance against a better
VWAP. It cannot provide liquidity, cause prices to recover, negotiate the spread or lower
impact by smoothing the same dollars.

The [matched flat policy](../experiments/xl/xl/marms.py) has the union of observations and
can request H's intended units as a fraction of the full remainder every five minutes.
A recurrent F could track a plan. Exact representation at the matched parameter count is
unproven. H might learn pacing over 288 bars more easily by assigning hourly budgets, or
hurt itself by locking in a quantity before a surprise. There is no information or feasible
execution advantage. A win here could reflect short-horizon prediction, avoiding one-sided
settlement, or training efficiency. None establishes lower market impact.

## Decisions after seeing controls

[§2.1 and the adoption statement](hrl-search.md) freeze the task, endpoint, controls and
confirmation rule except for tightening. The controls **are outcomes**. The diagnosis is
prompted by them, even though no learned replay comparison is known. The distinction allows
a prospective new question, without making a widened pass set a tightening. For any successor
below, close the old route explicitly, record the chronology and alternatives including these
numbers, obtain an author decision and independent review before any learned replay outcome,
and register one specification, code checks, matched selection, error budget and untouched
evaluation period in advance. Publish the original score and gates alongside the replacement
on the same policies, including failures. Do not select the better verdict, inherit unused α,
or imply that H2 was pristine (see the programme's §1 access caveat). Keep exploration
figures in the design record under §2.1's paper reporting limits.

### (a) Keep the rules and withdraw the venue

This preserves the meaning of a pass, avoids spending the one opening on a poor diagnostic
and leaves the simulator's actual scheduling mechanisms available. It gives up the external
check and reverses the author's §0 commitment to try real-data HRL in this programme.
**Referee objection:** the authors dropped the harder venue after seeing inconvenient
controls and now report a simulator success. Answer with a dated author decision, the
withdrawal and its reason in the paper, no transfer of attempts or α, and simulator-only
claims even on success. This is a scope reduction and tightening of eligible claims.
It is neither a failed attempt nor evidence against H. Preserve the existing XL record.

### (b) Keep the economics and test timing explicitly

For a separate timing study replace replay N5 with **mean D on ordinary fills alone ≥
0.5 × mean D**, where the numerator contrast uses only s Σxᵢ(pᵢ − B), divided by the
*full* common ΣN and averaged as before. Also require positive mean D when rescoring
settlement at L without the worse-of uplift, holding actions fixed, and H's unfilled share
no higher than F's overall and in each original ADV tercile. Retain the other gates,
including N1, N2 and the original MRE. This asks for better realised fill prices with
completion discipline and limits wins from the asymmetric penalty. It is implementable
without inventing liquidity prices.

**Referee objection:** the policy can choose which units to fill and which to settle.
Different filled mixes can change that statistic even without predictive skill, and a
timing win says little about execution costs. Show matched filled fractions by parent as
a diagnostic and limit the claim to this mandate's realised timing. This is a relaxation
of the cost requirement even with the added checks. Moving the previous-mark-to-VWAP
move back into costs would also reverse review finding C.

### (c) Give speed a price

Let zᵢ be absolute executed quote dollars in a five-minute bar, Vᵢ its market quote volume,
ρᵢ = zᵢ/Vᵢ, and σ daily volatility frozen at issue. Add Σzᵢhᵢ to linear charges, with
hᵢ a fractional price concession. Keep I as a separate parent term only if willing to
assume two distinct effects. Replacing I avoids double counting but assumes away persistent
size impact. Neither decomposition is identified here.

| Candidate and evidence | Concrete replay interpretation and scheduling incentive |
|---|---|
| [Almgren and Chriss, Optimal Execution](https://static1.squarespace.com/static/5df018ec4c9d61288094246c/t/5e39db229a16b072d97fce9b/1580849954431/Optimal%2BExecution%2Bof%2BPortfolio%2BTransaction%2B_%2BAlmgren%26Chriss%2B1999.pdf) | Linear temporary rate hᵢ = η zᵢ/(ADV₀/288) gives quadratic dollar cost. Fixed liquidity, equal intervals and no risk favour TWAP. Replacing the denominator with Vᵢ favours constant participation. The volume clock is an adaptation. |
| [Almgren, Thum, Hauptmann and Li (2005), pp. 20–21](https://www.cis.upenn.edu/~mkearns/finread/costestim.pdf) | US equity temporary impact fits a 3/5 rate exponent. Try hᵢ = 0.142 σ ρᵢ^0.6. Their normalised trading rate uses daily volume and duration. Using realised bar participation instead is an assumption. With constant σ it favours volume following, less harshly penalising bursts than a linear rate at matched scale. |
| [Tóth et al. (2011)](https://arxiv.org/abs/1105.1694) and [Donier and Bonart, §4 and Fig. 7](https://arxiv.org/pdf/1412.4503) | Try hᵢ = Y (σ/√288) √ρᵢ. Bitcoin/USD peak metaorder impact had daily-normalised Y near 0.9. Square-root scaling per independent interval, diffusive volatility scaling and using peak as average paid concession are extrapolations. Constant coefficients favour volume following. Higher interval volatility makes those intervals less attractive. |
| [Bouchaud et al., Fluctuations and response](https://arxiv.org/abs/cond-mat/0307332) | A simple transient variant for a one-sided parent charges λ[½Σzᵢ² + Σⱼ<ᵢ exp(−(tᵢ−tⱼ)/τ) zᵢzⱼ]/ADV₀. Nearby trades interact. Rapid decay approaches uniform slicing, very slow decay approaches a parent-only charge. Intermediate decay can favour spacing and heavier endpoints. Volume following needs a liquidity-dependent kernel or a separate local term. The exponential kernel is a candidate, not their fitted estimate. |

For a common coefficient and exponent β > 0, minimising ΣVᵢρᵢ^(1+β) at fixed total
dollars equalises marginal costs and hence participation. These comparisons hold prices
fixed and ignore risk and settlement. Realised Vᵢ may price a fill afterwards. A causal
volume rule must forecast from past bars, never observe that bar before acting. Include
such a rule and a cap-aware deterministic planner as mandatory challengers. Otherwise a
learned policy could get credit for discovering the assumed cost curve.

**Avoid the reset.** Aggregate all children of a parent in the same fixed market bar
before charging, carry parent I and any decay state continuously across hour boundaries,
and use elapsed time through gaps. A change of hour label or splitting messages at one
timestamp must leave cost unchanged. A local law still assumes replenishment between bars.
Check shifted or coarser bins and a persistent kernel. Never reset a square-root parent
meter every hour. Charge settlement as an uncapped addition to the final bar, paying the
increment on combined volume, including any cross term. Predefine finite treatment of
zero liquidity and extreme participation, since forced settlement can dwarf a bar.
For example extend the **total** local cost by its tangent above 1% and use that marginal
rate for all settled dollars in a zero-volume bar. Keep worst-of timing and N1. Stress
the extrapolation separately and update gross-budget bounds before use.

**What can be fixed.** Bars support volume profiles, lagged volume forecasts, VWAPs,
return volatility, gaps and cap feasibility. They cannot isolate the causal response to
our order, effective spread, queue position, depth, resilience or the counterfactual
unimpacted path. I could verify the equity coefficients and Bitcoin peak estimate linked
above. I could not verify a Binance spot five-minute temporary cost coefficient or decay
time for these assets. Regressing returns on aggregate volume would confound news,
direction and endogenous trading.

One prospective model experiment could replace I with the 0.142 law above, freeze its
units, input fallbacks and settlement extension in advance, and require the original
gates under the central law and every combination of half/base/double coefficient and
β = 0.5, 0.6, 1, anchored at equal concession at 1% for each coefficient. Recompute
TWAP and MRE under each law, use the same frozen policies, retain the separate all-costs
doubling test and report the parent-only result. Choose no parameter to produce headroom
or to improve H versus F. At σ = 4%, even 1% participation costs only about 3.6 bp
temporarily under the central law. The saving between two competent schedules may be tiny.

**Referee objection:** this manufactures the friction H is meant to exploit, possibly
charging the same impact twice or letting synthetic settlement set the result. Sensitivity
cannot validate the law. This repairs a missing mechanism for a *model experiment* but
changes the task and can admit formerly failing outcomes. It requires a new protocol
and a claim conditional on assumed friction, even if the gate names stay the same.

### (d) A different service objective

A client could require tracking a constant share of realised market volume through the
window. For each scored parent define fᵢ as cumulative absolute fills before settlement
through bar i divided by A, and vᵢ as cumulative market volume divided by total window
volume. Score the mean over bars of |fᵢ − vᵢ|, then weight parents by N within each
fortnight. Minimise this loss, requiring H to beat F and all controls including causal
volume pacing, with no worse pre-settlement completion than F or TWAP. Total window
volume is for scoring only. The last bar includes the remaining fraction in the loss.
Keep imposed quantities and identical terminal holdings. A slow volume forecast plus fast
correction could help without rewarding cash. Pure completion alone is dominated by
immediate in this setting.

**Referee objection:** the client preference is hypothetical and tracking can improve while
IS worsens. Require an external mandate, independently justified relevance threshold in
tracking units and a predeclared IS guardrail. This replaces the estimand and needs its
own study. It cannot satisfy the old cost claim.

### (e) Keep a descriptive replay check only

If transfer matters, freeze a simulator candidate and its matched F before a single
development-only replay diagnostic, with a predeclared observation mapping, no selection
or feedback, no H2 access and no pass. Report the exercise under the exploration rules.
This retains a check on pacing and settlement under historical volume without changing N5.
**Referee objection:** familiar development paths and a changed action set give weak
external evidence. The scope change is legitimate if disclosed and approved before
comparisons, but risks an informal second endpoint. I would omit it from this search.

## Recommendation and odds

I have high confidence in withdrawing the venue (about 90%) and low confidence in any
forecast of H versus F. Under (a) the chance of a recorded real-data pass is zero by
decision. **Conditional on running one frozen matched pair anyway, my subjective chance
that observed mean D alone reaches the original real-data MRE is about 10%.** This is
a judgement about a fresh 13-fortnight evaluation, including sampling luck, without
requiring N5 or significance. The controls span about 1.49 bp of pooled IS, immediate
already maximises completion, and F has access to the same predictive signals. Those
facts give me little reason to expect a repeatable advantage near 3 bp. They supply
neither a learned-arm variance estimate nor a statistical probability. A joint pass looks
much less likely. Preserve the more informative simulator comparison and defer any
empirical impact claim until there are independent execution data.

## DRAFT, NOT ADOPTED — 2026-12-21 — withdrawal of the replay venue

> Author decision proposed for §§0, 5, 7, 8 and 9. After seeing the development replay
> controls of mandate-real-build and their cost-envelope analysis, before any learned
> replay comparison or confirmation opening, we withdraw the real-data mandate cycles
> and both real-data confirmation opportunities from this programme. The frozen parent
> charge leaves insufficient cost variation on the development tape for conditions 2 and
> N5 together. We make no assertion about unseen prices or learned-arm performance.
>
> This supersedes the commitment to pursue the real-data comparison here, including
> follow-up after a simulator pass. Retain the controls, ledger and XL history. Do not
> register a replay candidate, seal or open 2026-H2 for this search. The unused 0.02
> lapses. Keep the simulator task, controls, gates, budget ceiling and at most three
> attempts at 0.01 each. Stop at the first simulator pass, exhaustion of those attempts,
> the existing spend cap or the author's stop, whichever comes first.
>
> Disclose the original plan, control-informed withdrawal and absence of a learned
> replay test in the paper, respecting §2.1. Report every simulator attempt and any
> stop without a pass. Limit any positive claim to the simulator. No replacement
> endpoint is authorised by this amendment.
