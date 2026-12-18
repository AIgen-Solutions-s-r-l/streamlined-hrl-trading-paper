# Edge E4: results (development folds only)

Batch E4 of the edge search (issues #1, #8). It is run exactly as preregistered in
[`docs/protocol-real-e4.md`](protocol-real-e4.md) and
[`experiments/edge/grid_e4.json`](../experiments/edge/grid_e4.json).

- **Preregistration commit: `823c2dd`.** It precedes every computation on market returns for
  these strategies. The runner commit for all ledger rows is **`f7da96a`**, from a clean tree. The
  results commit is `3019749`. The branch needed no rebase: `origin/v2` had not moved, so the
  hashes are final.
- Data id `598b5e34f65bcb30`. It covers the SHA-256 of every spot dense array, the perp dense
  arrays read, both `meta.json` files, and the universe, manifest and split checksums
  ([`results/edge/e4/run.json`](../results/edge/e4/run.json)).
- Ledger: [`results/edge/e4/ledger.jsonl.gz`](../results/edge/e4/ledger.jsonl.gz), 765 rows:
  - 756 runs: 12 books (6 trials, 4 controls, 2 C6 sleeves) × 9 folds × 7 cells;
  - 9 context rows.
  No run failed, none was retried. The largest hourly accounting residual over all runs is
  0.84 USDT on books of 0.25-2M (float32).
- Statistics: [`checks/e4_stats.py`](../checks/e4_stats.py), output
  [`checks/e4_stats.out`](../checks/e4_stats.out). Every number below comes from that file.
  E1's statistics functions are imported unchanged.
- Compute: CPU only (AMD EPYC 7502P, JAX CPU). 500 s wall for the whole grid, about 4-5 s per
  (fold, cell) for the ten carry books batched, plus the T09 sleeves.

**These are development data.** 2022-01 to 2026-06 is market history the researchers already
know. Every result is **conditional on the modelled costs and margin rules** of `envs_carry`. Fees,
spreads, impact and the 1% maintenance margin are assumptions, not calibrations. The model has no
exchange default, auto-deleveraging, outage, USDT depeg or interest on idle USDT. Every Sharpe
ratio here is measured against **zero**, not against a risk-free or USDT lending rate.

## Verdict

**The batch is negative under the preregistered rule.** No trial meets all five conditions. The
closest is **C1** (BTC and ETH hedged carry, always on):

- net SR **1.77** [HAC 95% CI 0.64, 2.91], against SR* = 2.791 — **fail**;
- DSR(K = 16) 0.909, against 0.95 — **fail**;
- PBO 0.067 — pass;
- net SR at cost ×2 1.25 — pass;
- no liquidation — pass.

The cross-sectional rules C2-C5 have net Sharpe ratios of −0.66 to 0.44, and C6 has 0.49. Each
fails on SR, on DSR and at cost ×2.

**C1's failure is caused by a data defect, so the negative verdict on C1 is weaker than the rule
says.** After the results were read, C1's largest daily moves came in offsetting pairs:

- −1.41% on 2023-02-24, then +1.44% the next day;
- −0.93% and +0.95% around 2022-10-02;
- 2022-07-31 and 2026-06-29 show the same pattern.

On those days the archive has **no mark-price kline** for BTCUSDT (four whole days) or ETHUSDT
(three), although the perp traded. `envs_carry` forward-fills the mark, so the short perp was
valued at a stale price for up to 24 hours. This was found after the results and is recorded as
amendment A1. A post-hoc diagnostic, outside the rule, reran the base and cost ×2 cells with the
trade close in those hours (§8). It gives:

- C1 net SR **6.27** [4.11, 8.43] with the same total return (11.43% over the nine blocks);
- volatility 0.38% a year instead of 1.36%;
- DSR 1.000, PBO 0.000, and SR 3.25 at cost ×2.

Under the protocol this cannot promote C1: the rule was applied to the preregistered run, and a
data fix after seeing results is a new batch. Nor can the defect be ignored. **The correct reading
is "negative by rule; C1 not rejected on the merits".**

## 1. Main table (base cell: 1M USDT, perp taker 5 bps, cost ×1, perp leverage 1)

Net and gross annualized daily Sharpe ratios are computed over 1,642 days. "Cost ×2" is the net
Sharpe at `cost_scale = 2`. Spot/perp is mean exposure as a share of NAV.

| Id | Rule | SR net [95% HAC CI] | SR gross | Return/yr | Vol/yr | Max DD | CVaR95 | Turnover/yr | Cost/yr | Spot / perp | DSR K=16 | SR cost ×2 | Decision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| C1 | BTC+ETH hedged, always on | **1.77** [0.64, 2.91] | 2.31 | 2.42% | 1.36% | 1.41% | 0.09% | 5.6 | 0.64% | 0.47 / 0.47 | 0.909 | 1.25 | not promising (SR, DSR) |
| C2 | cross-sectional, weekly, f7 > 10% | −0.66 [−1.62, 0.31] | 3.29 | −0.63% | 0.96% | 2.99% | 0.14% | 13.2 | 3.08% | 0.12 / 0.12 | 0.000 | −2.52 | not promising |
| C3 | daily, hysteresis 15% / 5% | 0.40 [−0.30, 1.10] | 1.22 | 0.57% | 1.44% | 2.02% | 0.07% | 4.7 | 1.15% | 0.08 / 0.08 | 0.116 | −0.37 | not promising |
| C4 | C3 + basis filter | 0.41 [−0.29, 1.11] | 1.22 | 0.59% | 1.44% | 2.02% | 0.07% | 4.6 | 1.13% | 0.08 / 0.08 | 0.120 | −0.35 | not promising |
| C5 | C3 + 24 h funding exit + ADV limits | 0.44 [−0.45, 1.33] | 1.61 | 0.49% | 1.11% | 1.59% | 0.07% | 5.0 | 1.23% | 0.08 / 0.08 | 0.137 | −0.60 | not promising |
| C6 | 50% C3 + 50% E1 T09 | 0.49 [−0.46, 1.43] | 0.61 | 7.61% | 15.62% | 16.21% | 1.98% | 11.7 | 1.94% | 0.25 / 0.04 | 0.145 | 0.36 | not promising |
| X_cash | control | n/a | n/a | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | – | n/a | not selectable |
| X_spot_ew | control, unhedged EW spot | −0.33 [−1.20, 0.54] | −0.29 | −22.84% | 69.40% | 88.35% | 8.52% | 9.6 | 2.71% | 0.91 / 0 | – | −0.37 | not selectable |
| X_btc | control, BTC spot | 0.38 [−0.55, 1.31] | 0.39 | 18.14% | 47.79% | 65.24% | 5.78% | 3.7 | 0.59% | 0.92 / 0 | – | 0.37 | not selectable |
| X_hedged_ew | control, hedged EW, no filter | −1.11 [−1.91, −0.31] | 0.06 | −2.41% | 2.17% | 10.37% | 0.20% | 11.3 | 2.53% | 0.46 / 0.46 | – | −2.10 | not selectable |

Batch-level quantities:

- **SR\*** at K = 16 is 2.7912 (Bonferroni, fixed before results). For reference, the debiased
  point value 1.5 + E[max₁₆]·SE is 2.35.
- **DSR.** The variance of the sixteen trials' daily SRs (E1's ten + these six) is 8.13e-4,
  which is an annualized SD of 0.54. SR0 is 0.98 annualized. Mean pairwise correlation is 0.385,
  so N_eff ≈ 10.2. C1 and C2 widen the cross-trial dispersion, and this raises SR0 for every
  trial. C1's own kurtosis of 262 comes from the stale-mark days and the entry and exit days of
  the blocks.
- **PBO.** CSCV over nine blocks with the six E4 trials gives 17/252 = **0.067**. Over 18 quarters
  it is 5,217/48,620 = 0.107. C1 is the in-sample best in 94% of splits, and its out-of-sample
  SR stays high (mean 2.25). The low PBO says that the *ranking* is stable: C1 beats the other
  five almost everywhere. It does not say that C1 reaches SR*.
- **C3 and C4 are almost the same book** (correlation 1.00). The basis filter
  0 ≤ `basis_mean_24h` ≤ 1% almost never rejected a name that C3 would enter. C5 is 0.99
  correlated with C3.

## 2. Where the money comes from (base, per year as a share of NAV)

| Id | Funding | Spot P&L | Perp P&L | Basis P&L | Spot costs | Perp costs | Write-off | Terminal residual (sum) | Liquidations | Max \|delta\|/NAV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 | 3.08% | 5.43% | −5.45% | −0.02% | 0.42% | 0.23% | 0 | 0 | 0 | 0.018 |
| C2 | 2.21% | −2.21% | 2.50% | 0.29% | 1.85% | 1.23% | 0 | 0.22% | 0 | 0.049 |
| C3 | 1.87% | −0.27% | 0.33% | 0.06% | 0.69% | 0.46% | 0 | 0.97% | 0 | 0.041 |
| C4 | 1.87% | 0.05% | 0.02% | 0.06% | 0.67% | 0.45% | 0 | 0.97% | 0 | 0.041 |
| C5 | 1.81% | −0.58% | 0.69% | 0.10% | 0.74% | 0.49% | 0 | 0.86% | 0 | 0.031 |
| X_hedged_ew | 0.98% | −9.56% | 9.30% | −0.26% | 1.51% | 1.02% | 0.52% | 0.29% | 5 | 0.050 |

- **The hedge works.** Basis P&L is within ±0.3% a year for every hedged book, and the net delta
  never exceeds 5% of NAV on any day. What a hedged book earns is funding minus costs.
- **Funding is small on capital.** At leverage 1, half the capital is perp margin, so a hedged
  book is sized to 0.475 × NAV of notional per leg at each rebalance (corrected 2026-12-18, see
  the note at the end of this section). C1 received 3.08% a year on NAV, about 6.5% a year
  on notional, against Binance's default rate of 10.95%. The rate was lower in 2022 and early
  2025-26.
- **Selection by trailing funding does not pay.** C2 rebalances weekly into the ten highest
  trailing 7-day funders. Its gross SR is 3.29, but costs take 3.1% a year against 2.2% of
  funding. Why the higher trailing funders do not pay more was not measured here. C3-C5 cut
  costs to about 1.2% a year, but their mean spot exposure is only 8% of NAV. In 2022 and 2025H1
  they hold almost nothing (funding received 0.00-0.01% per block).
- **Terminal residual.** The 0.9-1.0% summed over nine blocks for C3-C5 is the protocol's 10%
  charge on positions that could not be closed on the last day. At the end of 2026H1 this was
  TONUSDT: its perp segment had ended, and the spot pair had no trades in 21 of the last 24 hours.
- **Margin.** With a 5% NAV reserve, margin top-ups happen often (C1: 50,234 name-hours), and
  wallets often sit below their leverage-1 target after the reserve is spent (C1: 44,805
  name-hours). At leverage 1 this costs nothing directly. **No trial was liquidated in any
  base-cell run.** The hedged-EW control was liquidated 5 times in the base cell:
  - LUNA in May 2022, a mark spike of 4.9× within the hour;
  - NEIRO in November 2024 and WIF in May 2025: weeks-long rallies between weekly decisions
    drained those wallets to 5-7% of notional, and a further ~7% mark spike closed the shorts.

> **Correction, 2026-12-18.** This document said that the book holds "at most" 0.475 × NAV of
> notional per leg. 0.475 × NAV is the target set at a rebalance, not a maximum: between the weekly
> decisions, and inside the no-trade band, the weights drift. In the ledger
> (`results/edge/e4/ledger.jsonl.gz`, C1, base cell, 1,642 days) the daily mean exposure per leg
> averages 0.470 × NAV and reaches 0.606 (spot 0.6062, perpetual 0.6060, both on 2025-05-13). The
> spot leg is above 0.4751 on 733 days. The wording is corrected in section 2. No return, Sharpe
> ratio or decision depends on it.

## 3. Per fold and per regime

Net SR per test block (base). The C1 row in italics is the post-hoc diagnostic (§8).

| Id | 22H1 | 22H2 | 23H1 | 23H2 | 24H1 | 24H2 | 25H1 | 25H2 | 26H1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 | 2.27 | −0.03 | 1.04 | 9.74 | 15.43 | 10.82 | 5.28 | 7.07 | −0.11 |
| *C1, diagnostic* | *2.27* | *−0.16* | *9.97* | *9.74* | *15.43* | *10.82* | *5.28* | *7.07* | *−0.86* |
| C2 | −0.18 | −3.21 | −1.38 | −0.70 | 2.13 | −1.86 | −3.02 | −2.36 | −1.33 |
| C3 | n/a | −1.83 | −0.06 | 0.50 | 6.21 | 1.28 | n/a | −2.02 | −1.21 |
| C5 | n/a | −2.16 | −0.29 | 0.57 | 5.69 | 0.79 | n/a | 1.12 | −1.19 |
| C6 | −1.69 | −1.31 | 1.06 | 0.87 | 1.82 | 0.43 | −0.55 | 1.34 | −3.12 |
| X_hedged_ew | −5.27 | −1.93 | −0.24 | −3.30 | 7.32 | −0.53 | −2.49 | −2.28 | −1.56 |

"n/a" means the book held nothing in that block, so the variance is zero. C1's net return per
block is between −0.11% and +3.80%; it was positive in seven of nine blocks.

Regimes are the states at each day's start (causal):

| Id | BTC bull (602 d) | BTC sideways (446) | BTC bear (594) | Aggregate funding > 0 (1030) | ≤ 0 (612) | 2022 (365) | 2023-2026H1 (1277) |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 SR / return/yr | 3.04 / 4.92% | 1.57 / 1.93% | 0.21 / 0.24% | 2.05 / 3.31% | 1.21 / 0.91% | 0.31 / 0.46% | 2.25 / 2.97% |
| C3 | 0.81 / 1.91% | 0.15 / 0.02% | −0.99 / −0.36% | 0.60 / 1.08% | −1.73 / −0.28% | −1.30 / −0.03% | 0.46 / 0.75% |
| C6 | 1.37 / 30.83% | −0.72 / −10.51% | −1.76 / −2.33% | 0.81 / 15.07% | −0.58 / −4.95% | −1.45 / −10.70% | 0.74 / 12.84% |
| X_hedged_ew | 0.08 / 0.23% | −1.60 / −2.75% | −3.93 / −4.83% | 0.16 / 0.36% | −3.50 / −7.07% | −2.67 / −5.11% | −0.73 / −1.64% |

**Carry pays in bull markets with positive funding.** It earns nothing in bear markets and when
aggregate funding is negative. C1's return per year is 4.9% in BTC-bull days and 0.2% in bear days.

## 4. 2021-2022 funding regimes against 2023-2026, and capacity

**2021 is not in any test block.** The first block starts on 2022-01-01. The famous 2021 carry
cannot enter any E4 Sharpe ratio, except through the trailing 7-day windows of the first week of
2022. A descriptive table, computed from the features with no strategy (`e4_stats.out` §10), shows
the mean annualized trailing 7-day funding over carry candidates:

| Half-year | 2020H1 | 2020H2 | 2021H1 | 2021H2 | 2022H1 | 2022H2 | 2023H1 | 2023H2 | 2024H1 | 2024H2 | 2025H1 | 2025H2 | 2026H1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean funding/yr | 18.7% | 21.3% | **60.7%** | 12.7% | −5.3% | −7.0% | 3.0% | −2.7% | 17.9% | 6.2% | −1.6% | 1.6% | −2.1% |
| Names negative | 14% | 12% | 11% | 9% | 50% | 48% | 19% | 20% | 7% | 15% | 33% | 21% | 41% |

What each period contributes, in the base cell:

- **C1:** 2022 contributes 4% of the total net return and 2023-2026H1 contributes 96%. Funding
  received was 1.26% a year in 2022 and 3.59% a year afterwards. SR is 0.31 in 2022 and 2.25 in
  2023-2026H1 (0.98 and 8.40 in the diagnostic).
- **C3-C5:** 2022 contributes −1% to −2% of the total and 2023-2026H1 the rest. These rules hold
  almost nothing in 2022.
- **X_hedged_ew:** carrying every name loses in both periods (funding −2.2% a year in 2022, +1.9%
  afterwards). Most of what E4 earns comes from 2024H1, the only half-year with funding near 2020
  levels; for C3 that is 2.59% of 2.57% total.

**Capacity.** Each cell changes the book size alone (`e4_stats.out` §8). The table gives net SR,
then fee + spread + impact per year.

| Id | 0.5M | 1M | 2M |
|---|---|---|---|
| C1 | 1.80, 0.61% | 1.77, 0.64% | 1.75, 0.67% |
| C3 | 0.51, 1.09% | 0.40, 1.15% | 0.34, 1.21% |
| C5 | 0.75, 1.16% | 0.44, 1.23% | 0.36, 1.29% |

- C1 is insensitive to size up to 2M. BTC and ETH perps trade tens to hundreds of millions of
  USDT an hour, so a 1% participation cap fills the 0.475M of notional per 1M of book within the
  working window.
- The alt books lose about 0.1-0.4 SR per doubling, because impact and partial fills on smaller
  names grow.
- Nothing above 2M was tested, so **no capacity claim beyond 2M is made**.
- The 1.5 target concerns Sharpe, not size. At 2.4% a year on capital, a book of 2M earns about
  48k USDT a year in this model.

## 5. Stress grid (net SR, concatenated)

| Id | base | cost ×2 | perp maker | funding one interval late | margin halved | 0.5M | 2M |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | 1.77 | 1.25 | 1.84 | 1.77 | 1.76 | 1.80 | 1.75 |
| C2 | −0.66 | −2.52 | −0.46 | −0.65 | −0.69 | −0.69 | −0.47 |
| C3 | 0.40 | −0.37 | 0.45 | 0.40 | 0.37 | 0.51 | 0.34 |
| C4 | 0.41 | −0.35 | 0.46 | 0.41 | 0.38 | 0.52 | 0.35 |
| C5 | 0.44 | −0.60 | 0.51 | 0.45 | 0.42 | 0.75 | 0.36 |
| C6 | 0.49 | 0.36 | 0.49 | 0.49 | 0.49 | 0.43 | 0.54 |

- **Funding one interval late changes nothing.** Positions are held for days to months, so the
  timing of a single payment hardly matters.
- **Maker fees help slightly**, by +0.05 to +0.2.
- **Margin halved** (leverage 2) raises returns per NAV, because more notional fits on the same
  capital (C1: 3.19% a year against 2.42%). It does not raise Sharpe. It also brings
  liquidations: C2 2, and the hedged-EW control 42. C2 was also liquidated twice at 0.5M, by the
  NEIRO squeeze of November 2024.
- **Liquidations by trial and cell:** none in the base, cost ×2, maker, funding-delay and 2M
  cells.

## 6. Decision per trial (rule fixed before results)

| Trial | SR ≥ 2.791 | DSR ≥ 0.95 | PBO < 0.2 | SR at cost ×2 ≥ 1.0 | No liquidation (base) | Decision |
|---|---|---|---|---|---|---|
| C1 | 1.77 FAIL | 0.909 FAIL | 0.067 pass | 1.25 pass | 0 pass | **not promising** |
| C2 | −0.66 FAIL | 0.000 FAIL | pass | −2.52 FAIL | pass | **not promising** |
| C3 | 0.40 FAIL | 0.116 FAIL | pass | −0.37 FAIL | pass | **not promising** |
| C4 | 0.41 FAIL | 0.120 FAIL | pass | −0.35 FAIL | pass | **not promising** |
| C5 | 0.44 FAIL | 0.137 FAIL | pass | −0.60 FAIL | pass | **not promising** |
| C6 | 0.49 FAIL | 0.145 FAIL | pass | 0.36 FAIL | pass | **not promising** |

**Batch result: negative.** The cumulative trial count of the edge search is now **K = 16**.
Nothing in the grid, the rule, the costs or the data was changed after results.

## 7. What this implies for the 1.5 target

1. **Cross-sectional funding selection is not a candidate.** C2-C5 and their combination with
   trend (C6) are far below 1.5 net, and they do not survive doubled costs. Gross returns exist
   (C2 gross SR 3.3), but turnover against alt-pair costs consumes them. Most of the profit comes
   from one half-year (2024H1).
2. **Always-on BTC/ETH carry (C1) is the only E4 rule with a development Sharpe near or above
   1.5.** The preregistered run gives 1.77 [0.64, 2.91]. Corrected marks give 6.27 [4.11, 8.43]
   (post-hoc). Neither number qualifies under this batch's rule: the first fails it, and the
   second was obtained after seeing the results.
3. **A high carry Sharpe is not evidence of an edge in the sense of the paper.** C1 earns 2.4% a
   year on capital at 0.4-1.4% volatility, and the Sharpe is measured against zero. Idle USDT
   earns nothing in this model. If an alternative safe yield on the capital exceeded about 2.4% a
   year, C1's excess return would be negative; the model has no such rate series, so this is
   conditional, not measured. The risks that make carry pay are also absent from the backtest:
   exchange default, auto-deleveraging, USDT depeg, outages. The development Sharpe of a hedged
   carry book therefore measures the smoothness of funding income, not a risk-adjusted excess
   return. It cannot by itself make a claim of 1.5 credible.
4. **Next step, if pursued.** Fix the mark gaps in the data layer
   (`experiments/data/build_perp.py` or `envs_carry`; not done here). Then preregister a new batch
   at K ≥ 17. That batch should report Sharpe against a stated safe yield and test C1 prospectively
   on 2027 (frozen), since these development blocks can no longer be fresh evidence. The two
   reviews' stop rules apply as follows:
   - Codex's (do not promote a runner-up) applies to every trial.
   - Gemini's E4 rule says drop the 1.5 goal if net SR < 1.50, or < 2.10 when debiased, or
     < 0.75 at doubled costs. It is triggered by C2-C6 on every clause. For C1 it is triggered
     only by the debiased clause: 1.77 is above 1.50 and 1.25 at cost ×2 is above 0.75, but 1.77
     is below 2.10. This batch's own rule drops C1 at SR* = 2.79.
5. **The paper and the M1 comparison are unaffected.** E4 tests an absolute-performance question,
   not the HRL-versus-flat endpoint of item B.

## 8. Post-hoc diagnostic: missing perp marks (amendment A1, outside the rule)

`run_e4.py --diag-mark-fill` (runner commit `0d3ff76`) reruns the base and cost ×2 cells. For each
of the 17,458 hours in which a joined perp traded but the archive has no mark-price kline, it uses
the hour's trade close as the mark, and the trade high and low for the liquidation path. The
results are in `results/edge/e4/diag_markfill/` and `e4_stats.out` §11. The run recorded
`runner_dirty = True`. The only uncommitted file in the checked paths was
`experiments/edge/README.md` (documentation, committed afterwards).

| Id | SR base (prereg) | SR diagnostic [95% HAC CI] | Kurtosis prereg → diag | SR cost ×2 prereg → diag |
|---|---:|---|---|---|
| C1 | 1.77 | **6.27** [4.11, 8.43] | 262 → 21 | 1.25 → 3.25 |
| C2 | −0.66 | −0.83 [−2.08, 0.42] | 130 → 31 | −2.52 → −2.75 |
| C3 | 0.40 | 1.03 [−0.59, 2.64] | 604 → 314 | −0.37 → −0.77 |
| C4 | 0.41 | 1.05 [−0.57, 2.67] | 604 → 315 | −0.35 → −0.72 |
| C5 | 0.44 | 0.91 [−0.79, 2.61] | 502 → 328 | −0.60 → −0.99 |
| C6 | 0.49 | 0.49 [−0.46, 1.44] | 14 → 14 | 0.36 → 0.36 |
| X_hedged_ew | −1.11 | −1.78 [−2.80, −0.77] | 266 → 720 | −2.10 → −3.08 |

- With the diagnostic series, DSR(K = 16) is C1 1.000 and every other trial ≤ 0.003. PBO is 0/252.
- C1's total return is unchanged (11.43% over nine blocks); only its variance falls. Five of its six
  worst remaining days are block entry or exit days (worst −0.18% on 2022-07-01).
- C1 would pass all five conditions on these series. **This is reported, not acted on.**

## 9. Limitations and deviations, stated in full

- **Data defect found after results:** missing mark-price klines (0.27% of live perp hours in
  2022-2026H1, including four whole days for BTC). See the verdict and §8. The preregistered run
  is the result.
- **The `hold` flag** was added to `envs_carry.step` after the preregistration and before any
  backtest, as the protocol states. It is off by default, and the existing tests and a new one
  pass (71 tests in `envs_carry` and `edge`).
- **A hedge left on one leg.** After a liquidation, a hedged name keeps its spot leg until a
  decision re-targets it. The protocol does not say otherwise. This happened only in control and
  stress books.
- **No safe yield.** Idle USDT earns nothing, and Sharpe ratios are against zero (as in E1).
- **Assumed costs and margin.** Fees, spreads and impact are assumed. Maintenance margin is one
  1% tier. The settlement price of a delisted perp is its last mark. These are `envs_carry`
  assumptions (`docs/decisions/DATA.md`).
- **The basis filter of C4 was almost inactive.** The thresholds were fixed before results and
  were not tuned.
- **K = 16 is a lower bound on search exposure.** Informal prior knowledge of crypto carry
  returns cannot be counted.
- **The preregistration commit was made locally** before the first strategy computation and is
  pushed with the branch. The git history shows its precedence: `823c2dd` comes before
  `f7da96a` (runner), `3019749` (results) and `0d3ff76` (amendment A1).
