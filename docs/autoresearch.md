# Autoresearch: the research programme of the edge search (issues #1, #8)

Status: **adopted 2026-12-18** with the E5 preregistration. **Closed 2026-12-18** under stop rule 3
(section 3), with **K = 17 of 24**: see the last amendment. Changes are dated amendments at the end
of this file. An amendment may tighten a rule, but it may never relax one after a result has been
seen.

The author asked for an autonomous research loop. Its aim is a real edge, with a target of a
credible net Sharpe ratio above 1.5, found without fooling ourselves. This file states how the loop
works, what it may and may not do, and when it stops. The batch protocols
(`docs/protocol-real-e1.md`, `-e4.md`, `-e5.md`) apply it batch by batch.

## 1. The loop

Each iteration runs these steps in this order. Each step is a separate pull request on `v2`, or a
separate task.

1. **Hypothesis with an economic reason.** Each hypothesis names who pays the return and why that
   payment should persist after costs. A hypothesis whose only support is a backtest, a parameter
   sweep or "it worked on the folds" does not qualify. The reason is written before any return of
   the rule is computed.
2. **Preregistration merged on `v2`.** A protocol (`docs/protocol-real-eN.md`) and a frozen grid
   (`experiments/edge/grid_eN.json`) fix every rule, parameter, cost, data rule, statistic, stress
   and decision threshold. The pull request computes no strategy return, not even as a check. Its
   merge commit on `v2` is the preregistration commit. The run task then records that hash in
   every ledger row. Because the merge happens on GitHub, it proves the order.
3. **Run in a separate task.** The run starts only after the merge. It uses the merged grid
   unchanged and writes a ledger (`results/edge/eN/`) with the preregistration and runner commits.
   Infrastructure failures are rerun identically and recorded as attempts.
4. **Results with negatives.** `docs/eN-results.md` applies the rule as written and reports every
   trial, control, stress and failed condition. A negative is a result, and a runner-up is not
   promoted. A defect found after the results are seen is reported as an amendment. Any diagnostic
   run for it is labelled post hoc and cannot change the decision.
5. **Independent adversarial review.** A reviewer receives the code, data and claims but not the
   author's conclusions (Codex or an independent agent, as in E1 and E4). The reviewer looks for
   look-ahead, accounting errors, data defects, and claims stronger than the evidence. Confirmed
   findings are fixed, or listed as open.
6. **Next hypothesis.** It is chosen from the review and the results, with an economic reason
   (step 1). It counts against the cap (section 3).

The loop may not do any of the following:

- relax a rule, a threshold, a cost, a data rule or a stress after seeing results;
- re-run a rule with new parameters without counting it as a new trial;
- report a diagnostic as a test;
- claim significance, equivalence or superiority from absence of evidence (`CLAUDE.md`).

## 2. Trials so far (K = 17)

Every variant whose return is computed on the development folds counts as one trial in K, whether
or not it is selectable in its batch's rule. Controls and benchmarks are not counted, because no
rule can select them. K only grows.

| Batch | Trials | Preregistration commit | Best net SR (against zero) | Decision |
|---|---|---|---|---|
| E1, long-only spot rules | 10 (T01-T10) | `1133bb2` (ledger: `d686c81`, before a rebase) | 0.56 (T06, T09) | negative: no trial promising |
| E4, funding/basis carry | 6 (C1-C6) | `823c2dd` | 1.77 (C1) | negative: no trial promising |
| E5, C1 on corrected marks, in excess of T-bills | 1 (D1) | `b89bc9f` (merge commit) | excess −4.42 (6.27 against zero) | negative: D1 fails conditions 1-4, 6, 7 (`docs/e5-results.md`) |

The machine-readable index is [`results/edge/trials.json`](../results/edge/trials.json). It lists
batch, trial, preregistration commit, net Sharpe, net Sharpe at doubled costs, DSR, PBO and
decision for each of the 17 trials. E5's entry gives the excess Sharpe, its block-consistency
replacement for PBO, the mean excess return and the fragile stress cells.
[`experiments/edge/tests/test_trials_index.py`](../experiments/edge/tests/test_trials_index.py)
checks it against the ledgers: it checks the trial sets, the commits, and the Sharpe ratios
recomputed from the ledgers' daily series to two decimals. It also checks that each decision
follows its batch's rule.

**Disclosed next to them: the post-hoc C1 diagnostic.** In E4, amendment A1, C1 was rerun after the
results were seen, with missing perp marks replaced by the trade close. That run gave net SR 6.27
against zero (`docs/e4-results.md` §8). It is the same rule on the same folds, so it adds no
selectable variant and is not counted in K. It cannot promote or demote C1. It does mean that the
corrected C1 has already been seen, and E5 says so (section 6).

**Disclosed next to them: the BTC quarterly basis audit (`docs/basis-audit.md`).** It read the
quoted basis, contract facts and volumes of the Binance BTCUSD quarterlies at the 27 entry points
of a proposed rule, on development data (2022-01-01 to 2026-07-01). It simulated no rule: no path,
fills, margin or Sharpe ratio. Its excess figure is the review's screen arithmetic on quotes,
fixed before any price was downloaded. So it is not counted in K. A reader who counts that
arithmetic as a computed return would count one further look (K = 18). It is a look at development data: any later trial on BTC
quarterly basis would not be independent of it. It is listed in `results/edge/trials.json` under
`diagnostics_not_counted`.

## 3. Budget and stopping

- **Hard cap: K = 24 in total.** After E5, K = 17 and at most seven trials remain. A batch that
  would take K above 24 is not preregistered.
- The loop **stops** at the first of the following:
  1. K reaches 24;
  2. a trial passes its full preregistered rule. The rule is then frozen unchanged for one
     prospective evaluation, and the loop does not search further around it;
  3. no remaining hypothesis has a stated economic reason (section 1, step 1).
- **Reaching the cap without a pass is a result**, and it is published as such (with
  `results/edge/trials.json` and every ledger). It is evidence that this search, under these
  costs and data, found no credible 1.5. It is not evidence that no edge exists.

## 4. Data

- The loop uses **the nine development folds only** (`experiments/data/splits.json`; test blocks
  2022-01-01 to 2026-07-01). Training and validation segments may be used only as a protocol
  states.
- **2026-H2 (`unused`) and 2027 (`final_test`) are never loaded by the loop.** Loaders read rows
  only before 2026-07-01 00:00 UTC (`envs_carry.data.load_host(end_hour=...)`, and the cut in the
  E1/E4 runners). The risk-free series is downloaded only for months up to 2026-06. Opening either
  period is **the author's decision alone**. A frozen prospective evaluation of a rule that passed
  would be such a decision.
- Data defects are fixed in the shared data or environment layer by a causal rule, flagged per
  row, with tests. Published results stay reproducible: the legacy behaviour stays selectable, and
  E1/E4 code paths use it. A data fix found after the results are seen is a new batch, never a
  re-scoring of an old one.

## 5. Statistics carried across batches

- **Threshold.** A trial needs SR* = 1.5 + Φ⁻¹(1 − 0.05/K) · √((1 + 1.5²/730) / (T/365)), with K
  cumulative (E1's formula). This is 2.7912 at K = 16, 2.8006 at K = 17 and 2.8530 at K = 24
  (`checks/e5_prereg.out`).
- The other conditions are the DSR at the cumulative K, an overfitting check (PBO, or a stated
  replacement when PBO is undefined), the net Sharpe at doubled costs ≥ 1.0, and no liquidation.
  From E5 on, a trial must also meet a stated **economic relevance** and pass its **stresses**.
- **From E5 on, the primary Sharpe is in excess of the 3-month US Treasury bill**, as known on each
  day (`experiments/data/riskfree.py`). It is computed on all committed capital. The Sharpe against
  zero is reported as well. E1 and E4 used zero; their published numbers are not re-scored.

## 6. Hypothesis queue (not preregistered; each would cost trials)

The current queue, with the economic reason for each item. It is a list of candidates, not a
commitment. Each item needs its own preregistration, and it may be dropped if its reason does not
survive review.

| Id | Hypothesis | Economic reason | Status |
|---|---|---|---|
| D1 | E4's C1 (BTC/ETH hedged carry, always on), corrected marks, Sharpe in excess of T-bills | Longs pay a premium for leveraged exposure, and the hedged short collects it. | **E5, run: fails** (`docs/e5-results.md`). The excess SR is −4.42; the return is 2.41% a year against the bill's 4.08%. It was not independent evidence (section 2). |
| — | Capital-efficient carry: the spot leg used as collateral for the perp short (portfolio or cross margin) | C1 holds only 0.475 × NAV of notional, because half the capital sits as perp margin. A better use of the capital raises the return per unit of capital. It does not raise the Sharpe per unit of notional. | Needs a margin model of Binance's portfolio margin (not in the archive). Not ready. |
| — | Dated-futures (quarterly) basis instead of perpetual funding | The basis is locked at entry and converges at expiry, so no funding path risk. | **Audited, rejected without a trial** (`docs/basis-audit.md`). The BTC inverse quarterly basis averaged 7.52% a year at the rule's entry points, below the review's falsifier of 8.28%; 6.29% in 2025H1-2026H1; capacity at 1M failed in 35 of 36 windows. |

E4 showed that cross-sectional funding selection lost to costs (C2-C5). It is **not** in the queue:
re-trying it with other thresholds would be a parameter search on seen results.

## Amendments

**2026-12-18, record only (no rule changed): E5 run.** D1 failed its rule (`docs/e5-results.md`).
K = 17, so at most seven trials remain under the cap. Sections 2 and 6 are updated with the
result. The adversarial review (`docs/autoresearch-review-1.md`) recommends stopping after E5.
Whether to stop is not decided here.

**2026-12-18, record and closure (no rule changed): BTC quarterly basis audit; the loop stops.**

- *The audit.* The review's only lead, BTC inverse quarterly basis with BTC posted as collateral,
  was audited without a trial. The protocol (`docs/basis-audit-protocol.md`) was committed before
  any price was downloaded. The audit simulated no rule and computed no P&L or Sharpe ratio. Result
  (`docs/basis-audit.md`): **REJECT**.
  - The holding-weighted quoted basis at the rule's 27 entry points was 7.52% a year, against the
    falsifier of 8.28%. The median entry was 5.14%.
  - Only 3 of 9 blocks reached 8.28%, all in 2024-2025H1.
  - The recent period (2025H1-2026H1) gave 6.29%. Two of the last block's three entry quotes
    (2.33% and 2.50%) were below the bill.
  - Excess over the bill after the review's costs, as arithmetic on quotes: 0.79% a year on NAV
    over the full period, −0.43% recently. The floor is 2.0%.
  - At 1M USDT, the futures volume reached 100 × the order in 1 of 36 trading windows.
  - This was a look at development data and is disclosed in section 2.
- *Final status.* **Closed under stop rule 3** (section 3): no remaining hypothesis has a stated
  economic reason that survives review.
  - Every batch run was negative: E1, E4 and E5.
  - The three shortlisted hypotheses of `docs/autoresearch-review-1.md` are all rejected. Hypothesis
    1 is rejected by this audit. Hypotheses 2 (C1 with spot pledged as margin) and 3 (stETH sleeve)
    were rejected by the review's own arithmetic: at most 0.76% and −0.95% a year in excess of the
    bill, below the 2.0% floor before any extra friction.
  - The queue in section 6 holds nothing else. Cross-sectional funding selection is excluded by
    E4, and re-trying it would be a parameter search on seen results.
- *Budget.* **17 of 24 trials used** (E1 10, E4 6, E5 1); `results/edge/trials.json` is final at
  K = 17.
- *Why the remaining seven stay unused.*
  1. Spending a trial needs a hypothesis with an economic reason (section 1, step 1). None is
     left: those that have a reason fail it on their own quoted inputs and the review's cost
     proxies, before impact and the other frictions not charged.
  2. A trial run only because budget remains would be a search, not a test. Each extra trial also
     raises the bar for every other: SR* goes from 2.8006 at K = 17 to 2.8530 at K = 24.
  3. The review estimates about 1% that any shortlisted idea would clear a development rule and
     then a prospective year. It recommends leaving the seven slots unused unless independent
     contract and liquidity evidence changes that. This audit supplies the contract and liquidity
     evidence for hypothesis 1, and it points the other way.
- *What this result is.* As section 3 says, ending without a pass is a result. It is evidence that
  this search, under these costs and data, found no credible net excess Sharpe of 1.5. It is not
  evidence that no edge exists.
- *Reopening.* The loop may be reopened only by the author, with a new hypothesis that has a stated
  economic reason, and with K continuing from 17 under the same cap. 2026-H2 and 2027 remain
  unopened (section 4).

**2026-12-21, pointer only (no rule changed): the HRL search is a different programme.** On the
author's decisions of 2026-12-21, a separate programme looks for a confirmed advantage of the
hierarchical agent over the flat agent on an execution task (`docs/hrl-search.md`). It is not an
edge search. It computes no Sharpe ratio as an endpoint, uses none of this loop's trial budget,
and does not reopen this loop, which stays **closed at K = 17 of 24**. It uses 2026-H2 (`unused`)
once, opened by the author, for at most two frozen candidates. 2027 (`final_test`) stays
unopened by it. An opening of 2026-H2 under that programme is an author's decision in the sense of
section 4. Any later edge search would have to treat 2026-H2 as seen.
