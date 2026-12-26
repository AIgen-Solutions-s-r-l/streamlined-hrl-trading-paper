# HRL search: the record as it ended (2026-12-22)

Part of issues #1, #8 and #13. The programme is `docs/hrl-search.md` with its amendments A1 to A8 (A1 to A7 during
the search; A8 is a correction to A4 and the closure). The
plans and as-run records of the cycles are in `docs/hrl-search-cycles.md`.

**Outcome.** The search ended on 2026-12-22 without a candidate and without a confirmation attempt.
It found no confirmed advantage of the hierarchy over the flat agent on this task, under this budget.
That is not evidence that a hierarchy cannot help (Section 5).

**Status of the numbers.** Everything below is exploratory, on development data: labelled descriptions
of what was run, never findings or effect sizes (`docs/hrl-search.md`, sections 2.1 and 7). A spread
is the standard deviation over training seeds on one common evaluation set. It is not a standard
error for new market paths. Numbers come from `checks/hrl_search_results.py` (output
`checks/hrl_search_results.out`), which recomputes them from the committed summaries and the ledger.
Where a number comes from another record, the text names it.

## 1. The question and the endpoint

**Question.** After the two negative studies (the controlled comparison M1 and the edge search), the
author decided on 2026-12-21 not to close the paper on them, and to look for a positive result,
defined in advance as *the hierarchical agent beats the flat agent on a measure fixed in advance*. It
is not a claim about an edge or a Sharpe ratio. Iterating until something passes departs from the review
plan's rule "do not optimize for positive results". The programme says so and was built to contain it.

**Endpoint.** In M1 the paired differences between H and F followed the differences in exposure. The endpoint had to be one that no arm can improve by trading less or by holding cash.

- *Task.* Every arm executes the same tape of parent orders: weekly episodes, 20 assets, a new
  directive every day with a deadline of 2, 6, 12 or 24 hours, and settlement of whatever is left at the
  deadline at the worse of two prices.
- *Measure.* Implementation shortfall against the arrival price (IS, bp of arrival notional, lower is
  better), and D = IS(F) − IS(H), positive when the hierarchy H is cheaper than the flat agent F.
- *Minimum relevant effect (MRE).* The larger of 1 bp and a tenth of TWAP's shortfall before fees:
  3.73 bp on the development set.

**The confirmation rule that was never used.** A frozen pair (H, F) would have had one attempt per venue,
on reserved seeds and paths, with a one-sided paired t-test at α = 0.01. A pass needed D at or above the
MRE, H below every fixed rule, a competent flat agent, no hidden tail risk, at least half of the gain from costs,
and D positive at doubled costs. At most five attempts could be made (three in the simulator, two on
real data). None was opened. The reserved stream and seeds were not used, and the ledger holds no
confirmation row.

## 2. Chronology and amendments

**The rules changed during the search.** The original protocol was fixed before any outcome, and it allowed
only tightenings once an outcome had been seen. **A6 departs from that**: by its own text it is not a
pure tightening. A5, had it been adopted, would have been in part a relaxation. Both were the author's
decisions on proposals of the operator (the AI agent that launched the cycles and recorded them), and **the
operator had seen exploration outcomes when proposing both**.

| | Date | What it changed | Who decided | What had been seen | Kind |
|---|---|---|---|---|---|
| A1 | 12-21 | Real-data training code; loaders stop reading at 2026-07-01 | the task that built it; no rule changed | no outcome | infrastructure |
| A2 | 12-21 | Nothing in the design: measured GPU rates; a cycle keeps its size | the operator; no rule changed | throughput only | sizing |
| A3 | 12-21 | After adversarial review 3: matched initial pace, **one hourly advantage clock for every level**, tuning seed apart, controls on validation, a fixed-pace family of rules to beat, stricter flat champion and attribution rules | adopted with the review's fixes (pull request #62); no separate author decision is recorded | cycle 01 had run; its outcome was not read | tightening |
| A4 | 12-21 | **Real-data venue withdrawn**; its two attempts and their α lapse | the author, among three options | the fixed rules on the replay and a bound on their costs; two smoke runs with both arms existed, no full-scale one | withdrawal |
| A5 | 12-21 | A common moderate starting pace for both arms, instead of matched pace, which would no longer have been compulsory | the author, on the operator's proposal | the operator: cycle 01's diagnostics. A3's author: none | repair, **failed its own predeclared acceptance, not adopted** |
| A6 | 12-22 | The advantage clock is to be tuned for each arm, with **no freeze before that grid exists**; the flat champion ranks flat agents under either clock | the author, on the operator's proposal | every cycle up to 06 | symmetric change **adopted after outcomes**, not a pure tightening; motivated by the smaller D under the per-decision clock |
| A7 | 12-22 | Four more cycles, then stop, whatever the result; replaces the stops at the spending cap and at five attempts. A cycle that reached the MRE below every rule would have gone back to the author, and nothing could be frozen without a new decision | the author, among three options | every cycle up to 06, and the operator's view that a pass was very unlikely | early stop |
| A8 | 12-22 | No rule. Corrects A4's sentence on the smoke runs on the replay, and records the closure that A7 had decided | no decision of the author is recorded in it | every cycle | correction and closure |

- **A3** was a tightening in intent and in form. The result of cycle 02 is sensitive to one of its defaults (Section 4).
- **A4.** On the historical replay a parent's cost is charged on the dollars traded, so every rule that
  completes pays almost the same: cost parts of 33.99, 34.01 and 34.00 bp for the three controls. The
  design review (`docs/hrl-search-replay-endpoint.md`) bounded the cost difference between any two
  schedules at 1.2101 bp on the development tape, where a pass needed 1.5077 bp from costs. This holds for that
  tape and that cost model. The review gives no impossibility result for other prices, and the period
  reserved for the test was never evaluated. It says nothing about which agent would do better. The
  attempts were cut from five to three.
- **A5** tried to remove a side effect of matched pace (H's upper level starts where it cannot explore).
  The flat agent could not be matched to the reference rule within the tolerance fixed in advance, in any
  of four configurations. A first calibration run was stopped once it had shown the failure, and the script
  was changed to report failures in full. The acceptance did not change. A5 then left the pace control to a new
  decision of the author. The next plan (cycles 02 and 03) kept matched pace, with unmatched pace beside it. No
  separate author decision on that is on record.
- **A6** gives both arms the same extra choice. For the flat comparator it is stricter. For H it is one more
  option. **The grid was never built.** The last four cycles fixed one clock, per decision, for both arms, so
  under the rules in force at the end no candidate could have been frozen.
- **A7** says "ten seeds of ten" of the small difference in cycles 05 and 06. They are the same five
  training seeds under two settings, on the same evaluation set, not ten independent seeds.

**Real data.** No full-scale comparison of a hierarchical and a flat agent was made on real data. What did run
there:

- Two smoke tests of the replay code trained both arms for two updates and computed the shortfall of both on
  two development episodes (`mandate-real-build-smoke` and `-smoke-r2`, labelled "NOT A RESULT"). A4 says that
  such runs "computed no comparison". The ledger shows that they did, at a scale that means nothing.
- The exploratory campaign XL replayed policies trained in the simulator on development data (XL-3 (c)),
  without a flat agent.
- This programme evaluated nothing on 2026-H2. Before A1, loaders had read the rows available (through
  November) into memory and then cut them, and `experiments/data/splits.json` says that scripts outside this
  repository may have seen the period. It cannot be called pristine.

## 3. Every cycle

### Counts

- **17 cycles, 46 runs**: 45 closed as ok, 1 failed, 0 abandoned; 14 on rented GPUs, 32 on local CPU. Two tests
  of the pod launcher are outside any cycle and are billed to the programme.
- **Ten cycles compare H and F** on the mandate task at full scale, with 158 fits and 1900M simulated hours.
  Six others built or checked code or measured rates. 11 of their runs also computed the shortfall of both
  arms, at smoke scale or on a deliberately easy variant, to check the code. The remaining cycle is XL.
- **0 candidates frozen, 0 confirmation attempts.** The ledger has a row kind for attempts and none for
  freezes; that none was frozen is from the cycles' record.
- "Closed as ok" is operational. Cycle 04's second run is ok in the ledger and scientifically
  **incomplete**.
- A run can hold many fits. XL's campaign is one run with 147 fitted policy seeds and 18 encoder fits
  (`docs/xl-results.md`, Section 8).

### The exploratory campaign XL

XL (`docs/xl-results.md`) is the first part of the exploration: net-return tasks on a multi-asset
simulator. It showed M1's pattern again. Differences between arms went, for the most part, with
exposure. The contrast with the flat agent was not declared in advance. No raw difference in net return had
a determined sign. A positive excess of the hierarchy remained after a linear correction for exposure in all
six cells, in five of which the two arms' exposures did not overlap. The data support neither "the
hierarchy beats the flat agent" nor "it is only exposure". No claim rests on XL.

### The ten cycles on the mandate task (exploratory descriptions)

Development IS in bp, mean over five training seeds. D is given with its standard deviation over
seeds. H and F are at the final checkpoints. Cycle 01's code evaluated only the validation-selected
ones, which for H's seeds 2 and 4 are earlier than the last.

| Cycle | Advantage clock | Initial pace | Also varied | Seeds | H | F | D (SD), final | D (SD), selected |
|---|---|---|---|---|---:|---:|---:|---:|
| `mandate-sim-01` | per decision | unmatched | - | 0-4 | 31.92 | 31.91 | not evaluated | -0.01 (0.31) |
| `mandate-sim-02` | hourly | matched | - | 0-4 | 32.41 | 36.33 | +3.92 (0.39) | +3.92 (0.39) |
| `mandate-sim-03` | hourly | unmatched | - | 0-4 | 32.29 | 34.88 | +2.59 (1.73) | +2.59 (1.73) |
| `mandate-sim-04` (survivors, n = 4) | hourly | matched | - | 5-9 | 32.55 | 37.10 | +4.55 (0.22) | +4.55 (0.22) |
| `mandate-sim-05` | per decision | matched | - | 0-4 | 31.86 | 32.25 | +0.38 (0.23) | +0.38 (0.23) |
| `mandate-sim-06` | per decision | unmatched | - | 0-4 | 31.78 | 32.27 | +0.50 (0.16) | +0.50 (0.16) |
| `mandate-sim-07` | per decision | matched | 30M hours per fit | 0-4 | 31.80 | 32.18 | +0.38 (0.60) | +0.08 (0.15) |
| `mandate-sim-08` | per decision | matched | three levels | 0-4 | 31.87 | 31.93 | +0.06 (0.09) | +0.06 (0.09) |
| `mandate-sim-09` | per decision | matched | regime inputs | 0-4 | 31.94 | 32.01 | +0.06 (0.34) | +0.06 (0.34) |
| `mandate-sim-10` | per decision | matched | passive orders off | 0-4 | 37.40 | 38.02 | +0.62 (0.42) | +0.66 (0.39) |

Fixed rules on the same set: passive-first 30.60 (the best), TWAP 37.28, hourly slice 41.33, immediate
44.89; the best fixed-pace rule chosen on validation 32.33. MRE 3.73.

- **01** ran on code that review 3 then found defective. It counts, and its numbers are diagnostics only.
- **02** reached the MRE, so its plan required a replication before anything else. That was cycle 04,
  planned together with 05 and 06. Those two ran beside it, before it was complete.
- **03** varied the starting pace: neither arm was given an offset.
- **04, the replication, is incomplete.** Its first launch found no usable pod (five rejected by the
  network check) and is the failed run. In its second, two training episodes of seed 8's pool hit the
  gross-exposure cap, for H and F alike. A3 makes that a failed fit, so the aggregate is withheld. The
  row shows the four surviving seeds as diagnostics.
- **05 and 06** repeat 02 and 03 with one change, the advantage clock (Section 4).
- **07** trained three times as long. The validation means were 33.28 bp for F and 30.44 for H at 6M hours,
  30.12 and 30.05 at 15M. At the final checkpoints D comes mostly from timing, not costs. At the
  selected checkpoints it is smaller.
- **08** added a level to H. F is widened to match H's parameters, and that wider F is the flat
  champion under A6 (31.93 bp, the lowest among eligible final checkpoints).
- **09** replaced the 50 market features by the encoder's eight outputs, which also shrinks both
  networks. D is negative at doubled costs.
- **10** removed passive orders for the agents but not for the rules, so its comparison with
  passive-first and with the fixed-pace rules is not informative. Neither arm is below TWAP.
- **Launches that trained nothing.** Besides the failed run, the first launches of 04's second run and of
  06 found no usable pod, and those of 07 and 09 found no pod on offer. They have no ledger row of their
  own. What they billed is in their run's row.

**The conditions of a pass, as point values** (`docs/hrl-search.md`, section 5.5 and A3). They decided
nothing, because nothing was frozen. N1 completion; N2 below every mandatory rule; N3 competent flat
agent; N4 tail; N5 gain from costs, not timing; 2x doubled costs; MRE reached; FP below the best
fixed-pace rule (added by A3, not in cycle 01).

| Cycle | N1 | N2 | N3 | N4 | N5 | 2x | MRE | FP |
|---|---|---|---|---|---|---|---|---|
| `mandate-sim-01` | yes | no | yes | yes | no | no | no | n/a |
| `mandate-sim-02` | yes | no | yes | yes | yes | yes | yes | no |
| `mandate-sim-03` | yes | no | yes | yes | yes | yes | no | yes |
| `mandate-sim-04` | withheld | withheld | withheld | withheld | withheld | withheld | withheld | withheld |
| `mandate-sim-05` | yes | no | yes | yes | yes | yes | no | yes |
| `mandate-sim-06` | yes | no | yes | yes | yes | yes | no | yes |
| `mandate-sim-07` | yes | no | yes | yes | no | yes | no | yes |
| `mandate-sim-08` | yes | no | yes | yes | yes | yes | no | yes |
| `mandate-sim-09` | yes | no | yes | yes | yes | no | no | yes |
| `mandate-sim-10` | yes | no | yes | yes | yes | yes | no | no |

Cycle 01's row is at its selected checkpoints. At the selected checkpoints of 07, N5 holds. Nothing
else changes in any cycle.

## 4. A difference that is sensitive to the time scale of the advantage estimator

This is an exploratory comparison, on development data. The replication of cycle 02 is incomplete, and no
confirmation was attempted. What it supports is that the difference of cycle 02 is sensitive to the time scale of the advantage
estimator. It does not establish why. (Wording changed on 2026-12-24 after the external review, R5: this section used to
say that the shared setting had slowed the comparator, and called the difference an artefact.)

**What happened.**

1. *A fair concern.* Review 3 noted that generalized advantage estimation used λ = 0.95 *per decision*.
   Leaving the common discount γ aside, a cost six hours away then has a trace weight of 0.735 at H's
   hourly level and 0.0249 at a 5-minute level. That could favour H for a reason other than the hierarchy.
2. *A symmetric fix.* A3 put both arms on one clock: 0.95 per *hour*, hence 0.9957 per 5-minute slice.
   The same value was applied to both arms and printed in the change-parity list as such.
3. *An asymmetric effect.* H keeps an hourly level where 0.95 per hour is what it had before. Every
   decision of F is a 5-minute decision, so the change touches all of F, and only the lower of H's two
   levels. At the training budget used, F's shortfall ended higher under the hourly clock: 34.4-35.2 bp on
   validation at 10M hours, against 30.3-30.7.
4. *A difference above the MRE.* In cycle 02 the mean D was +3.92 bp against an MRE of 3.73, positive in all five
   seeds and at or above the MRE in three. The replication is incomplete. Its four surviving seeds show a D
   of the same size (+4.55).

**How it was found.** By looking at the *levels*, not at the difference. H was no better than in cycle 01, and F
was worse by more than 4 bp with the same architecture. This reading was formed after the outcomes. It
leans on cycle 01, whose numbers A3 bars from any design choice. The operator used them to form the
hypothesis, and the choice of cycles 05 and 06 followed from it. The records do not reconcile that with A3.

The next plan stated its criterion before the runs: if F improved by at least the MRE with λ per decision, the
hourly clock handicaps the comparator (the plan's words). Then two pairs of cycles changed one protocol setting, the clock (same code digest,
environment, evaluation set, starting pace and seeds, checked on their manifests):

| Clock changed from hourly to per decision | F | H | D |
|---|---|---|---|
| matched pace, cycle 02 to 05 | 36.33 to 32.25 (−4.08) | 32.41 to 31.86 (−0.55) | +3.92 to +0.38 |
| unmatched pace, cycle 03 to 06 | 34.88 to 32.27 (−2.61) | 32.29 to 31.78 (−0.52) | +2.59 to +0.50 |

- **The plan did not say which pair decides.** Only the matched pair meets the criterion. In the unmatched pair F
  improves by 2.61 bp, below the minimum relevant effect of 3.73 bp. The operator used
  the matched pair in proposing A6, because it is the setting in which D had reached the MRE.
- In the matched pair both arms' selected learning rates are the same. In the unmatched pair F's selected
  rate also changed.
- Why F does worse under the hourly clock in these runs was not studied, nor whether F would catch up with more training under it.

**What the rules as they stood would have allowed.** Under A3, before A6:

- *The flat champion rule would have kept the flat agent trained on the hourly clock.* It ranked only flat agents trained with A3's
  defaults. The only one that ranked was cycle 02's, at 36.33 bp. A flat agent 4 bp better was
  excluded because it did not have that setting.
- *The other safeguards did not flag it.* Change parity passed, because both arms had the setting. The
  competence gate N3 passed, because F was still better than TWAP (36.33 against a limit of 41.01). None of
  the three attribution checks varied the clock. The λ = 1 sensitivity was to be reported and decided
  nothing.
- *What stood in the way was a different condition.* Cycle 02 failed only N2 and FP: H was not below the
  best fixed rules. The rules did not forbid freezing such a pair, though with those values it would not have
  passed. **The rules would have let a candidate be frozen against a comparator 4 bp worse than one already trained**, once the other
  prerequisites of a freeze existed (Section 6; they were never built). An H improved enough to beat the
  rules could then have passed against it.
- *Fresh seeds would have kept the setting.* Confirmation protects against chance on the exploration data. It
  would have trained the same recipe again. Whether the difference would have persisted is unknown.

**Precautions this suggests to anyone comparing two learning agents.**

1. *The same setting for both arms is not the same treatment.* Parity of configuration is not parity of
   tuning. A shared setting that interacts with what differs between the arms (here, how often they
   decide) belongs in each arm's own tuning grid.
2. *Track the comparator's level, not only the difference.* When a gap opens, ask which arm moved. Keep the
   comparator's best level ever reached on a common set, whatever settings produced it.
3. *A champion rule should not exclude strong comparators for departing from the house defaults.*
4. *A competence gate set against a weak rule is weak.* TWAP plus one MRE let cycle 02's flat agent through.
5. *Replication, fresh seeds and a small α guard against chance, not against a recipe that suits one arm better.*
6. *A fix for a possible bias can create one.* Try the fix on the comparator alone before making it a rule.

## 5. What the search shows, and what it does not

**It is evidence that this search, under this budget, found no confirmed advantage of the hierarchy on
this task. It is not evidence that a hierarchy cannot help.** It is not evidence of equivalence either:
no margin was tested.

As a description of the exploration: none of the six complete cycles run later without the hourly clock (05 to
10) reached the MRE. In the complete cycles whose agents may use passive orders, both arms had a higher mean
shortfall than passive-first.

Limits that bear on that sentence:

- **H's upper levels start close to saturation under matched pace** (seven of the ten cycles; 01, 03 and 06 are
  the others). With unit exploration noise, the share of the remaining order handed down at the start has
  2.5% and 97.5% points of 0.9976 and 0.99995, so that level can hardly explore at first. H did learn from
  that start, but this is not a full test of a hierarchy. In 08 it holds for two of three levels. By A5's
  measure of first-hour fills every action head of both arms was below the threshold, F's included. The
  calibration and its check also shared their exploration-noise keys.
- **One simulator, with illustrative, uncalibrated parameters.** Nothing here is about real markets.
- **A simple fixed rule did better than both arms.** Passive-first had a lower shortfall in every complete cycle
  whose agents could rest passive orders. It is not bound by the market floor that the learned arms have in
  the deadline hour, so the comparison is not exact. F met the programme's own competence gate in every complete cycle, but
  neither agent is a strong executor here, and the comparison does not say what stronger ones would do.
- **Development data only, reused.** All ten cycles use one evaluation set, and nine of them the same five
  training seeds. The cycles are not independent evidence, and a small positive D that recurs across
  them is not a finding.
- **A short list of configurations**: two clocks, two starting paces, two training budgets, one deeper
  hierarchy, one change of inputs, one change of order types. Many reasonable hierarchies were not tried.
- **The clock was fixed per cycle, not tuned per arm**, because the joint grid was not built.

## 6. Open defects a future programme would have to settle

1. **The control of the starting pace.** Matched pace saturates H's upper levels. The common reference pace
   (A5) failed its acceptance. A5's result lists what a replacement must do.
2. **The joint grid of learning rate by clock.** A6 forbids any freeze before it exists. It was not built.
3. **Gross-scaled training episodes.** A3 makes a fit with one a failed fit, and a failed fit voids a
   confirmation attempt. One training pool in eleven had such episodes, for both arms, so an attempt
   with 20 to 60 seeds could often be void for a reason tied to neither arm.
4. **The replay endpoint.** With the specified cost model, schedules on the development tape cannot differ enough
   in cost to meet the conditions of a pass. A real-data test needs another cost model or another question, under a new protocol.

Also not built: the confirmation runner and the rehearsal on per-seed sets. The attribution checks against the
compute-matched and the split-embedding F were implemented and never run at full scale. Cycle 10 is only an
exploratory analogue of the third, passive orders off.

## 7. Cost and compute

**98.33 USD of a cap of 1,000 USD, 110.48 GPU-hours** (RTX 4090), launcher tests and rejected pods included.
No reservation is open. The total equals the ledger's own budget counter. Every charged run equals the pods
listed in its ledger row, and 12 of the 16 also equal, pod by pod, a separately committed spend record of the
launcher. The launcher's network check rejected 18 of the 36 pods.

| Cycle | Runs | Failed | Pods | GPU-hours | USD |
|---|---:|---:|---:|---:|---:|
| `mandate-build` | 5 | 0 | 0 | 0.00 | 0.00 |
| `xl` | 3 | 0 | 4 | 12.69 | 11.30 |
| `mandate-rates` | 1 | 0 | 1 | 0.15 | 0.13 |
| `mandate-real-build` | 7 | 0 | 0 | 0.00 | 0.00 |
| `mandate-sim-01` | 1 | 0 | 1 | 8.15 | 7.26 |
| `mandate-review3` | 11 | 0 | 0 | 0.00 | 0.00 |
| `mandate-a5` | 2 | 0 | 0 | 0.00 | 0.00 |
| `mandate-sim-02` | 1 | 0 | 3 | 7.99 | 7.11 |
| `mandate-sim-03` | 1 | 0 | 2 | 7.97 | 7.10 |
| `mandate-sim-04` | 2 | 1 | 11 | 8.53 | 7.59 |
| `mandate-sim-05` | 1 | 0 | 1 | 7.73 | 6.88 |
| `mandate-sim-06` | 1 | 0 | 6 | 8.69 | 7.74 |
| `mandate-sim-10` | 1 | 0 | 1 | 7.95 | 7.08 |
| `mandate-prereq-08-09` | 6 | 0 | 0 | 0.00 | 0.00 |
| `mandate-sim-08` | 1 | 0 | 1 | 8.73 | 7.77 |
| `mandate-sim-09` | 1 | 0 | 1 | 8.17 | 7.27 |
| `mandate-sim-07` | 1 | 0 | 1 | 23.24 | 20.68 |
| launcher tests, outside any cycle | 2 | 0 | 3 | 0.48 | 0.43 |
| **total** | 48 | 1 | 36 | 110.48 | 98.33 |

## 8. Corrections to earlier records found while writing this

The earlier records are not edited.

- `docs/hrl-search-cycles.md` (cycles 02 and 03, "As run") says that the validation-selected checkpoints are
  the final ones "in every fit" above a table that also shows cycle 01. That holds for 02 and 03. In 01,
  H's seeds 2 and 4 were evaluated at an earlier checkpoint.
- A4 says that the smoke runs on the replay computed no comparison, and asks the paper to state that no learned
  agent was compared on real data. Two smoke runs recorded both arms' shortfall (Section 2), so the paper
  says that no full-scale comparison was made.
- "Ten seeds of ten" (A7) and "each of the ten seeds" (cycles 05 and 06) are five seeds under two settings.

## 9. Review of this write-up

**Codex** (reasoning effort xhigh, read-only, neutral brief), before the pull request, on the first version of
this file, of the paper's new text and of the check. It recomputed the ledger totals and the cycle statistics
independently. **Cycle 1.** Result: 42 findings (5 BLOCKER, 28 MAJOR, 9 MINOR), verdict "do not merge as submitted".

| # | Severity | Finding (short) | Answer |
|---|---|---|---|
| 1.1 | BLOCKER | D "against an MRE of 3.73, in all five seeds": positive in five, at or above the MRE in three | Applied |
| 1.2 | MINOR | "at least 1.15 bp": the smallest gap is 1.1478 | Applied: the figure is out of the text; the check prints four decimals |
| 1.3 | MINOR | The replay bound is 1.2101, not 1.21 | Applied |
| 1.4 | MINOR | Cycle 01's 7.255 USD printed as 7.25 | Applied: decimal rounding, half up |
| 1.5 | MINOR | The initial share's range is a percentile interval | Applied |
| 2.1 | BLOCKER | The paper presents the clock explanation as an established cause | Partly: labelled an exploratory diagnosis, not confirmed, in the heading; what changed and what followed are stated. "Traced to" stays: two pairs of runs differ in that setting only (now checked), and A7 asks the paper to report the artefact |
| 2.2 | MAJOR | Comparisons stated without cycle 01's, 04's and 10's differences | Applied: six later complete cycles; like for like only |
| 2.3 | MAJOR | Section 4 turns the diagnosis into a general causal result | Applied: exploratory diagnosis, survivor diagnostics, "precautions"; "larger" removed |
| 2.4 | MAJOR | A range of D over cycles reads as an effect size | Applied: range removed; no later cycle reached the MRE |
| 3.1 | MAJOR | "Neither is a good executor" is not what N3 says | Applied: the comparison with the fixed rule is stated, and that F met N3. "Neither is a strong executor here" stays in the write-up, meaning only that a fixed rule beats both |
| 3.2 | MAJOR | "Confirmation would not have helped" is unknown | Applied |
| 3.3 | MAJOR | The replay rationale is generalised | Applied: that tape, that cost model |
| 4.1 | BLOCKER | The paper implies per-arm clock tuning happened; the grid was never built | Applied, paper and write-up, with the freeze restriction |
| 4.2 | MAJOR | The departure from the tightening-only rule is understated | Applied |
| 4.3 | MAJOR | The plan did not say which pair decides | Applied |
| 4.4 | MAJOR | Cycle 01 was used to form the hypothesis, against A3 item 8 | Applied: stated, not reconciled |
| 4.5 | MAJOR | A7's stopping rules and what the author knew are incomplete | Applied |
| 4.6 | MAJOR | No decision on record between A5's failure and cycle 02 | Applied: said so; the stopped calibration run added |
| 4.7 | MAJOR | Five attempts stated without the cut to three | Applied |
| 4.8 | MINOR | The AI statement attributes every rule decision to the author | Applied: points to the decisions recorded as the author's |
| 5.1 | MAJOR | Cycle 07: "level with" reads as equality | Applied: the two means only |
| 5.2 | MAJOR | "Negative" evidence and "the negative search above" can be read as about this search | Applied: scoped to the controlled comparison and to the edge search |
| 6.1 | BLOCKER | "No comparison on real data" is contradicted by two smoke runs in the ledger | Applied everywhere; A4's own sentence listed in Section 8 |
| 6.2 | MAJOR | Engineering cycles did compute both arms' shortfall | Applied: counted by the check |
| 6.3 | MAJOR | 05 and 06 ran before the replication was complete | Applied |
| 6.4 | MAJOR | Passive-first comparison in cycle 10 | Applied |
| 6.5 | MAJOR | XL's remaining excess omitted | Applied |
| 6.6 | MAJOR | Limits of the matched-pace check omitted | Applied |
| 6.7 | MINOR | "Every fixed execution rule" | Applied: "a set of" |
| 6.8 | MINOR | Trace weights leave out the common discount | Applied |
| 6.9 | MAJOR | Launcher records cover 12 of 16 charged runs | Applied: stated and asserted |
| 6.10 | MINOR | Release statement too broad | Applied: the ten full-scale cycles |
| 7.1 | BLOCKER | The text audit accepts wrong prose | Applied: bounded phrases in the paper's own section, whole quantitative phrases in the write-up, seed counts asserted. The check cannot judge wording, and says so |
| 7.2 | MAJOR | "0 frozen" cannot come from the ledger | Applied: source stated |
| 7.3 | MAJOR | Summaries not bound to ledger outcomes | Applied |
| 7.4 | MAJOR | Seed sets not asserted | Applied: units, fits, survivors, seed 8 |
| 7.5 | MAJOR | Cost and timing parts and the best fixed-pace rule taken from the summary | Applied: recomputed |
| 7.6 | MAJOR | Incomplete-cycle checks insufficient | Applied |
| 7.7 | MAJOR | A missing spend file disables the check | Applied: coverage asserted, pod by pod |
| 7.8 | MAJOR | Configuration labels and clock-only contrasts not verified | Applied: known configurations only, 02/05 and 03/06 compared field by field, offsets read from the calibrations. λ = 0.95 and 12 slices per hour stay constants of the script |
| 7.9 | MAJOR | Champion eligibility trusted | Partly: seeds, checkpoint, capacity, exact departures, membership and winner asserted; the departures themselves are the runner's |
| 7.10 | MINOR | Ledger rows not validated | Applied: the ledger module's validation and relations on every row; GPU runs are those with pods |

**Cycle 2** (reasoning effort high) verified the revision: 24 findings (3 BLOCKER, 12 MAJOR, 9 MINOR), verdict "do
not merge as submitted". All are answered here. The text after these answers was not reviewed again.

| # | Severity | Finding (short) | Answer |
|---|---|---|---|
| 1 | BLOCKER | The clock diagnosis still reads as an established cause | Partly: "exploratory diagnosis" now also in the conclusion, its weak points listed in the paper. "Traced to" stays, for the reason given at 2.1: the manifests of each pair differ in the clock only |
| 2 | BLOCKER | Relative magnitudes and a judgement on executors in the paper | Applied: both removed; the paper says that the hierarchy did not meet the requirement on fixed rules |
| 3 | BLOCKER | The text audit passes reversed or prefixed phrases | Applied: whole propositions, bounded on both sides, in both documents; the three counterexamples now fail |
| 4 | MAJOR | The paper omits four procedural departures | Applied: cycle 01's use, the undecided plan, the incomplete replication, the missing decision after A5 |
| 5 | MAJOR | A6 "lowers D": the grid never ran | Applied |
| 6 | MAJOR | Passive-first is not "like for like": no deadline floor | Applied |
| 7 | MAJOR | "Best flat agent of the search" is only the eligible champion | Applied |
| 8 | MAJOR | 2026-H2: exposure outside the programme omitted | Applied |
| 9 | MAJOR | A freeze also needed code that did not exist | Applied |
| 10 | MAJOR | Ledger and summary compared on few fields | Applied: every common field |
| 11 | MAJOR | Fit identities and the two failures not pinned | Applied |
| 12 | MAJOR | Configurations and champions trust stored inputs | Applied: configuration digest recomputed, manifests compared field by field, capacity recomputed, exact membership asserted |
| 13 | MAJOR | The README's merge instruction is not enough to run | Applied: requirements listed, marked not verified |
| 14 | MAJOR | Execution commits are in `SOURCE_COMMIT`, not in the ledger; more rebased rows | Applied |
| 15 | MAJOR | The checklist generalises the replay diagnosis | Applied |
| 16-20 | MINOR | A4's row; "most" for "at least half"; M1's motivation; "last cycle"; data reuse | Applied |
| 21 | MINOR | Attribution checks: implemented, not run | Applied |
| 22 | MINOR | Coverage of the check overstated | Applied: the script and the README say what is outside it |
| 23, 24 | MINOR | Dates of the last full check run; where the errata's sentences are | Applied |

**2026-12-24, external review (R5) and counter-review.** Both rejected the answers at 2.1 of cycle 1 and at 1 of cycle 2, where
"traced to" was kept. That wording is withdrawn here and in the paper: the two pairs show a sensitivity, not a cause. The
tables above are left as written.
