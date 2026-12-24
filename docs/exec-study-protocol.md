# Protocol: does a hierarchy execute better than a flat agent, and when? (issues #95, #1)

**Status: DRAFT of 2026-12-25. NOT FROZEN.** No arm of this study has been trained. The only numbers
in this file that were computed for it come from fixed rules on a design stream
(`experiments/xl/tools/exec_sizing.txt`), and from arithmetic on committed records
(`experiments/xl/tools/exec_design.txt`). Until the freeze (Section 12) the draft may change freely.
Design choices and reasons: `docs/decisions/XL.md`, section of 2026-12-25. Implementation:
`docs/exec-study-plan.md`.

**This is a new study with its own ledger.** The HRL search (`docs/hrl-search.md`) is closed by its
amendments A7 and A8 and stays closed. Its outcomes are not evidence here. Two things are reused: its
code and, for planning only, its costs and the spread of its differences (Sections 8 and 10).

## 1. Question, estimand, endpoint

**Question.** At equal parent orders, information and budget, does a two-level agent execute better than
a flat agent, and does the answer depend on whether there is something to decide at a slow time scale?

- **Task.** The search's mandate task, unchanged (`docs/hrl-search.md`, section 4.3; `xl/mtask.py`): weekly
  episodes, 20 assets, one tape of parent orders for every arm, a new directive every day with a deadline
  of 2, 6, 12 or 24 hours, settlement of any remainder at the worse of two prices.
- **Endpoint.** Implementation shortfall IS, in bp of arrival notional, pooled over the scored parents of
  an evaluation set. Lower is better. In the control environments it includes the surcharge of Section 2.
- **Estimand.** `D = E[IS(F) - IS(H)]`, over training seeds and market paths drawn together, for the two
  training recipes (tuning included) of Sections 3 and 4. Positive: the hierarchy is cheaper.
- **Unit.** The seed. Seed s has its own training pool and its own evaluation set of 256 episodes; both
  arms use both. Episodes and hours are never observations.
- **Minimum relevant effect: 3.73 bp**, the value the author fixed on 2026-12-21, in all three
  environments. The search's formula (a tenth of TWAP's shortfall before fees) gives 3.42 bp on the design
  stream of the default market, close enough to keep the constant. In the controls the formula would
  give 7.44 bp, because the surcharge adds about 40 bp to every rule that ignores the signal. That addition is
  not a cost such a rule manages, so the formula is wrong there, and the constant is kept.

## 2. The three environments

All three are the XL market of the search (`envs_xl` preset m, 5-minute execution, base condition,
default parameters), whose bars satisfy L <= min(O, C) <= max(O, C) <= H. For a given stream and episode
index **all three have the same prices, volumes and parent orders**. They differ in two things only.

**The hidden cycle.** In the two controls an hour h of the episode is *expensive* (z = 1) when
`(h + phase) mod 16 < 8`: eight expensive hours, eight cheap ones. The phase is drawn once per episode,
uniformly on 0..15, and is never shown. Every unit traded in an expensive hour, by a market order, a
passive order or the settlement, costs **kappa = 80 bp of its arrival notional** more. The surcharge is
booked in the shortfall (and so in the reward), never in the account, so cash and weights do not reveal it.
It does not depend on prices or volumes, so nothing else reveals it either.

**The signal.** At the start of every hour every arm sees one number, held through the hour.

| Environment | Surcharge | Signal at the start of hour h |
|---|---|---|
| **Positive control** | kappa = 80 bp | `y_h = z_h - 1/2 + 2 e_h`, e_h standard normal, independent |
| **Negative control** | kappa = 80 bp | the same formula on the cycle of a second, independent phase |
| **Default** | none | 0 |

The negative control's input has exactly the law of the positive control's input, and carries no
information about the cost. In the default market the input is a constant, so the networks are the same.

### 2.1 What fixed rules gain (design stream, no learned policy)

The **hand-written two-level rule**. *Upper level, every hour:* compute the exact probability b that the hour
is expensive from all signals so far (Bayes over the 16 phases). If b > 0.3 and the order can afford to wait
(hours left after this one at least twice what the participation cap needs for the remainder at the last
hour's volume, and at least one), hand down nothing. Otherwise hand down the whole remainder. *Lower level:*
passive-first's slices. Its three constants were chosen on `design_a` (256 episodes) from 54
combinations. All gains below were measured on `design_b` (2,048 episodes). The noise
and the surcharge were fixed after small runs that also used the first 256 episodes of `design_b`
(`exec_sizing_scan.txt`).

| Rule, against passive-first | Positive control: gain, bp (s.e.) | Negative control: gain, bp (s.e.) |
|---|---:|---:|
| **hand-written two-level rule (belief)** | **15.75 (0.31), 4.2 times the minimum relevant effect** | -0.21 (0.43) |
| perfect knowledge of the state | 23.06 (0.31) | not applicable |
| belief refreshed only every 4 hours | 15.34 (0.34) | -0.11 (0.45) |
| belief refreshed only once a day, at the issue | 10.80 (0.36) | -0.38 (0.43) |
| mean of the last 4 signals | 8.66 (0.31) | +0.13 (0.33) |
| **memoryless: the current signal only** (best of 144) | **6.05 (0.27)** | -0.09 (0.28) |
| best rule that ignores the signal (of 40) | -0.07 (0.24) | -0.07 (0.24) |

Passive-first costs 67.64 bp in the controls and 27.47 bp in the default market, where it is the best of
the search's 13 fixed rules (TWAP 34.19).

### 2.2 Does the positive control need slow decisions?

- **Yes for waiting.** The whole gain comes from working an order hours later than one otherwise would.
  Orders with a 2-hour deadline gain 0.7 bp, those with 12 and 24 hours 24 and 29 bp. A belief refreshed
  once a day keeps 69 % of the gain.
- **A memoryless hourly rule gets part of it: 38 %.** It waits for a low reading. To see how far that can
  go, the best memoryless thresholds were computed exactly with impact and caps removed and one
  threshold for every deadline and number of hours left: 45 % of what the belief gains in the same
  idealisation (`exec_design.txt`, part 2). This covers rules that send all or nothing. It is not a bound on every
  memoryless policy.
- **So the bar of the assay is 50 %** (Section 7). An arm that passes has gained more than the best
  memoryless rule found. A four-hour average of the signal is enough to pass it (55 %).
- **What it is.** The cycle is built at the hourly scale at which H's upper level decides. The positive
  control is therefore a favourable case for a hierarchy, on purpose. A result there says that a hierarchy helps
  (or not) *when slow information exists and matters*. It does not say how often that is so in a market.

### 2.3 Code changes each environment needs (none is written here)

- *Controls:* the cycle, the signal and the belief (`xl/exec_env.py`, from the sizing script); a surcharge
  per hour added to the slice and settlement costs in `mtask.run_episode`, as a part of its own next to cost
  and timing; the signal as a global hourly input in `marms.upper_parts`. With the surcharge and the
  signal off, the search's numbers must come back bit for bit.
- *Default:* the same code with both off.
- *All three:* the account's gross cap goes from 2 to 100. The cap has no role in this task, but on
  one training pool of the search it bound in two episodes and voided a cycle for both arms. It bound in none of
  the 2,048 design episodes under any reference rule, so the change alters no number there.

## 3. Arms

| Arm | What it is | Parameters | Policy evaluations per simulated hour (about, multiply-accumulates) |
|---|---|---:|---|
| **H** | two levels: hourly share per asset, then market and passive shares per slice and asset | 141,230 | 1 + 240 (8.2M) |
| **F** | flat: market and passive shares per slice and asset | 141,531 (+0.2 %) | 240 (34.0M) |
| *H-fixed* | H's upper level; the slices follow passive-first's rule | 107,689 (not matched) | 1 (0.1M) |
| *F-belief* | F, plus the exact belief b as one more input | 141,608 | 240 (34.0M) |
| *H-free* | H with no offsets on its starting pace (Section 4.3) | 141,230 | as H |

H and F are the primary comparison. The arms in italics are attribution arms, in the positive control
only, and descriptive.

- **What the attribution arms separate.** *H-fixed* against H: whether learning the slices matters.
  *F-belief* against F: whether F lacks the inference from past signals or the use of it. It stands
  for the review's "flat agent with the regime inputs". Neither H nor F has regime inputs beyond the
  signal, and both get the signal, so F already is that agent. F-belief has more information than H, and is no
  comparator for a claim. *H-free* against H: whether H's starting pace handicaps it.
- **References**, never trained: passive-first (*the passive rule*), TWAP, the hand-written rule and the
  memoryless rule with the constants of `exec_sizing.txt`, the rule with perfect knowledge. Their
  constants are never re-tuned.

**What is matched between H and F, and how the code verifies it** (tests and a parity table that the
runner prints and stores; a mismatch stops the run):

| Matched | Verified by |
|---|---|
| parent orders, prices, signals | digests of q, B and y per seed, equal for both arms |
| information: at every slice F sees all that any level of H sees | the test by input names in `tests/test_mandate.py`, extended to the signal |
| parameters, within 5 % | `marms.f_hidden`, which refuses otherwise |
| environment steps: 10M simulated hours per fit, 128 environments | the manifest and the counted updates |
| reward, deadline floor, passive orders, discount, optimiser, networks | one `Shared` object used by both |
| tuning: grid size, seeds, validation set, rule | the plan digest (Section 4) |

Not matched, and reported: multiply-accumulates (F about four times H), optimiser steps (H updates two
networks per batch) and wall time. The search measured 6,987 simulated hours per second for H and 6,501 for
F in training (`docs/hrl-search.md`, A2).

## 4. Tuning, the advantage time scale and the starting pace

### 4.1 The grid, the same size for every learned arm

Learning rate in {1e-4, 3e-4, 1e-3} times the advantage estimator's horizon T in {1.6, 5.6, 19.5} hours:
nine points. T is the e-folding time of the trace, `lambda = exp(-(hours per decision) / T)`.

| T (exact) | lambda per 5-minute slice | lambda per hour | In the search |
|---|---:|---:|---|
| 1.6 h (1.625) | 0.95 | 0.540 | the slice level under "per decision" |
| 5.6 h (5.628) | 0.9853 | 0.837 | not tried |
| 19.5 h (19.496) | 0.99573 | 0.95 | every level under the hourly clock |

- **F, F-belief:** T applies to their one level.
- **H, H-free:** T applies to the slice level. The upper level keeps 19.5 h, its value in every cycle of the
  search under either clock.
- **H-fixed:** T applies to its only level, the upper one.

Every arm can therefore choose among the same three horizons for the level that sends orders. The upper
level's long horizon is part of what a hierarchy is. F can choose the same 19.5 hours.

### 4.2 Selection, fixed now

- **Fits.** Two tuning seeds per grid point, 10M simulated hours each, the budget of the confirmation:
  18 fits per arm and tuned environment.
- **Where.** H, F, H-fixed and F-belief are tuned on the positive control, H and F also on the default
  market. **The negative control is not tuned.** It runs the recipes selected on the positive control, because it
  asks whether those recipes produce a D where there is nothing to find. H-free uses H's selected point.
- **Rule.** The lowest mean over the two seeds of the pooled IS on the environment's validation set (256
  episodes, common to all arms), at the **final** checkpoint. Ties: smaller rate, then shorter T. A point with
  a diverged fit is not eligible. An arm with no eligible point makes the study uninformative.
- **No extension.** A selected point at the edge of the grid is reported as such, and the grid is not extended.
- **Futility stop.** If on the positive control's validation set neither H nor F, at its selected point,
  gains at least 25 % of the hand-written rule's gain over passive-first, the study stops there. It is declared
  uninformative, and the confirmation streams are never opened.

### 4.3 Starting pace

Matched as in the search (A3 item 2, which A6 left in place): H's actor biases carry offsets such that
untrained H and untrained F fill the same quantities in the first hour, within A3's acceptance (0.25 pp
pooled, 1 pp in each cell). F has no offsets. The calibration is redone for this study's networks on its
own streams. Its check uses other initialisations, other paths and, unlike A3's, other exploration-noise
keys. It must pass in each of the three environments. If it fails, no fit starts, and the author decides before the freeze.

**Known weakness.** In the search this match put H's upper level at the bound of its offset, where it hands down
99.8 % to 100 % of the remainder and hardly explores (`docs/hrl-search-results.md`, Section 5). In the positive
control that level has to learn to hand down *nothing*. The control can therefore handicap H, exactly where the
study looks for its benefit. Three provisions: *H-free* measures it; Section 9 limits what a win of F may say;
and the author may choose another start before the freeze (Section 13, decision 1).

## 5. Streams and seeds

One key root for the study, `20261224`. The search's root is 20261218 and M1's is 20261217. Each stream is
`fold_in(root, index)`, then a sub-stream, then the episode.

| Stream | Index | Sub-stream | Use |
|---|---:|---|---|
| `design_a`, `design_b` | 201, 202 | - | fixed rules: choice of constants, measurement. **Drawn on 2026-12-25** |
| `norm` | 211 | - | statistics of the feature normaliser |
| `pace_calib`, `pace_check` | 221, 222 | - | untrained policies only |
| `tune_train` | 231 | tuning seed | training pools of the tuning fits |
| `validation` | 241 | - | selection (Section 4.2) |
| `smoke` | 251 | any | tests and smoke runs |
| `confirm_train`, `confirm_eval` | 261, 262 | seed | confirmation: pool and evaluation set of a seed |

- **Seeds.** Tuning 2,000,000 and 2,000,001. Confirmation 2,100,000 to 2,100,019 (the attribution arms use
  the first ten). Smoke from 2,900,000. The search used seeds below 1,000,000 and reserved 1,000,000 to 1,999,999.
- **Enforced in code** (`xl/exec_streams.py`). A run declares its purpose, and each purpose can derive only its own
  streams and seeds. The confirmation keys exist only through an authorisation. It needs a frozen protocol whose digest
  matches, the committed selection record, and an opening row on `origin/v2`. A test checks that no other
  module derives a key from the root.
- **The search's streams are not used at all**, its reserved confirmation stream included.
- Within a seed the three environments share paths and parent orders, so that D in two of them can be compared.

## 6. Failures

- **Infrastructure** (a lost pod, a crash without a result): the same fit is run again, same seed. Never
  because of an outcome: outcomes are sealed until the last fit ends (Section 7).
- **Divergence** (a non-finite loss, parameter or action): it is the recipe's outcome. The seed's IS for
  that arm is the one of its untrained initial policy on the same set. If three or more seeds of an arm diverge in
  an environment, that environment is reported as uninformative.
- **A bad but finite policy** counts with its own IS. No seed is excluded.
- **Price or cap flags.** An episode with a non-positive execution price or a binding gross cap is counted,
  reported per arm and kept.

## 7. Hypotheses and analysis

The confirmation is one attempt: 20 seeds, no interim look. The runner writes evaluations sealed (digests and
completeness only). One merge, after the last planned fit, computes everything below. All tests are on the
per-seed values, with 19 degrees of freedom.

**Step 1, assay sensitivity (positive control).** With G_s the hand-written rule's gain over passive-first on
seed s's set, and g_s(A) that of arm A, test `E[g(A) - 0.5 G] <= 0` against `> 0`, one-sided paired t, for A = H and
A = F, Holm at 0.05. The assay **passes if at least one arm rejects**. It does not require both: an arm that fails
where the other succeeds is an answer to the question, not a fault of the experiment. **If neither rejects, the
study is uninformative, not negative**, and Steps 2 and 3 are reported without tests.

**Step 2, the comparisons.** Five null hypotheses in three environments:

| Environment | Superiority null (two-sided paired t) | Equivalence null (two one-sided t tests) |
|---|---|---|
| Positive control (**primary**) | D = 0 | \|D\| >= 3.73 bp |
| Negative control | - | \|D\| >= 1.865 bp, half the minimum relevant effect |
| Default market (secondary) | D = 0 | \|D\| >= 3.73 bp |

- **Multiplicity.** Holm at familywise 0.05 with Shaffer's divisors. At most one null per environment can
  be true, so at most three at once: the ordered p-values are compared with 0.05 / 3, / 3, / 3, / 2, / 1, stopping
  at the first that is not below. The gate of Step 1 can only remove rejections, so it costs no error.
- **Intervals.** 95 % t-intervals for every D, and the 1 - 0.1/3 (96.7 %) intervals that match the equivalence tests.
- **The margin of the negative control** is a judgement: half of what counts as relevant. The search's
  exploratory D with lambda per decision was 0.06 to 0.62 bp, well inside it.

**Step 3, attribution to the slow signal.** The per-seed contrast `D(positive) - D(negative)`, two-sided
paired t at 0.05, tested only if D(positive) was found different from 0. A claim about slow information needs both, so it adds no error.

**Descriptive, no test:** the attribution arms on ten seeds (paired differences with 95 % intervals), every
reference rule, the gain of each arm as a share of G and next to the memoryless rule's, whether any arm
beats passive-first in the negative control, results by deadline, the cost, timing and surcharge parts, the share of
notional executed in expensive hours, H's mean hourly share when b is above and below 0.5, the size of the trained
policies' starting offsets, seeds that diverged, tuning results of all grid points.

## 8. Number of seeds and power

20 seeds. From `experiments/xl/tools/exec_design.txt`, part 3 (simulated; first Holm step, 0.05 / 3).

**What the records say.** The SD of D over training seeds was 0.15 to 0.60 bp in five of the search's two-level cycles
with default inputs (01, 02, 05, 06, 07; five seeds each), 0.22 in cycle 04 (four survivors) and 1.73 in cycle
03. Its one-sided 80 % upper bound is at most 2.69 bp (cycle 03). All of that is on one common
evaluation set. Here each seed has its own set, which adds the paths' share: 0.99 bp per set for the
difference between two different competent rules. Together: a planning SD of **2.86 bp**.

| Test, n = 20 | Power at SD 1.5 | at 2.86 | at 4 | at 5 | Largest SD with power 0.80 |
|---|---:|---:|---:|---:|---:|
| primary, true D = 3.73 bp | 1.00 | 1.00 | 0.93 | 0.75 | 4.8 |
| no relevant difference (3.73), true D = 0 | 1.00 | 1.00 | 0.93 | 0.69 | 4.6 |
| negative control (1.865), true D = 0 | 1.00 | 0.46 | 0.06 | 0.00 | 2.3 |
| negative control (1.865), true D = 0.5 | 0.96 | 0.36 | 0.05 | 0.01 | 1.9 |
| assay, an arm with 75 % of the rule's gain | 1.00 | 1.00 | 0.99 | 0.92 | 6.0 |

**What this does not show.** *No record gives the SD in the positive control.* The search never trained there. If
some seeds find the signal and others miss it, the SD can exceed 5 bp and the primary test is
underpowered. The claim is conditional: power is at least 0.80 if the SD is at most 4.8 bp. For the negative
control it needs an SD below about 2 bp: all cycles but 03 are consistent with that, cycle 03 is not. The number of
seeds is not raised after the data are seen. A wide interval is reported as inconclusive.

"No difference" is concluded from the equivalence test only, never from power or from a large p-value.

## 9. Decision rules: what each outcome lets the paper say

Written before any outcome. "Found" means rejected in Step 2.

| Outcome (positive control) | What the paper may say | What it may not say |
|---|---|---|
| **Uninformative**: futility stop, or no arm passes the assay | "Under this budget neither agent learned to use a known slow signal, so the experiment cannot tell the architectures apart." | anything about D, in any environment |
| **Hierarchy better**: D = 0 rejected, D > 0 | "With slow information present, the two-level recipe executed the same orders at a lower shortfall", with the estimate. "By a relevant amount" only if the estimate is at least 3.73 bp | that hierarchies are better in general or in markets |
| ... and Step 3 rejects, contrast > 0 | adds "and the advantage is tied to the slow signal" | without Step 3: that slow information is the reason |
| ... and F fails the assay | adds "the flat agent did not learn to use the signal under this budget" | that a flat agent *cannot* |
| **Flat better**: D = 0 rejected, D < 0 | the mirror statement for F | that the cause is the architecture, if H-free is better than H by 3.73 bp or more, or if H-free was not run: then "for a hierarchy started at the matched pace" |
| **No relevant difference**: equivalence found | "The two recipes differ by less than 3.73 bp here", next to the share of G each reached. If D = 0 is rejected too, the sign and size of the small difference | "no difference", "the hierarchy is useless" |
| **Inconclusive**: neither found | the interval, and that the experiment did not resolve the question | any reading of the p-value |

- **Negative control.** Equivalence found: "without information the recipes do not differ by more than 1.865 bp".
  Not found: the paper says that a difference between the recipes unrelated to the signal is not excluded. If its
  95 % interval excludes 0, that is stated next to the primary result.
- **Default market.** The same table with "in the default XL market" for "with slow information present", without the two
  rows that refer to the assay and to Step 3. If both arms are above passive-first, as in every eligible cycle of the search,
  the paper adds that neither is a good executor there.
- **"When does it help?"** may be answered only as a comparison of these three environments.
- In every case: one simulator with illustrative parameters, a synthetic signal, one task. No profit, no market, no
  statement on M1's hypotheses, which stand as published. All outcomes are published.

## 10. Budget and stop rules

**Cap: 150 USD in all**, tuning, failed and rejected pods included. The rate is the mean of the search's
four default-size cycles 02, 03, 05 and 06 (28.82 USD billed for 64 fits): **0.450 USD and 0.506 GPU-hours
per fit** of 10M simulated hours, everything included.

| Cycle | Arms x points x seeds | Environment | Fits | GPU-hours | USD |
|---|---|---|---:|---:|---:|
| E0 GPU smoke and rates | all, no outcome read | all | - | 4.5 | 4.0 |
| E1 tuning | 4 x 9 x 2 | positive | 72 | 36.4 | 32.4 |
| E2 tuning | 2 x 9 x 2 | default | 36 | 18.2 | 16.2 |
| C1 confirmation | 2 x 1 x 20 | positive | 40 | 20.2 | 18.0 |
| C2 confirmation | 2 x 1 x 20 | negative | 40 | 20.2 | 18.0 |
| C3 confirmation | 2 x 1 x 20 | default | 40 | 20.2 | 18.0 |
| C4 attribution | 3 x 1 x 10 | positive | 30 | 15.2 | 13.5 |
| **Planned** | | | **258** | **135.0** | **120.2** |
| Reserve | | | | 33.5 | 29.8 |

The cap holds if a fit costs up to 26 % more than measured.

- **Cuts.** After E0 the total is computed again with the measured rates. If total times 1.10 exceeds the cap, cuts are made
  in this order until it fits: C4; the tuning of H-fixed and F-belief; C3 with E2. The order and the arithmetic are applied by the
  script that writes the plan. The same check runs again, by the same script, before the opening and never
  after it. C1 and C2 are never cut or shortened. If they cannot be paid, the confirmation is not opened, and the study is
  reported as not run. A cut is reported, and what was cut is not claimed.
- **Ledger.** `results/exec-study/ledger.jsonl`, append-only, with the search's discipline: a cycle is planned and its
  reservation merged before it runs; failed and abandoned runs have rows; billed cost, not estimates, counts. A
  reservation is 1.25 times its estimate (the search's factor of 2 would block the last cycles under this cap), and no
  reservation exceeds 25 USD. A pod's hard timeout is what its reservation pays for.
- **One confirmation attempt.** C1 to C4 are one attempt with one opening row. There is no second one, whatever the result.
- **Stops.** The futility stop, the cap, an arm without an eligible grid point.

## 11. Amendments

Before the freeze the draft may change freely. After it, only dated amendments, in this file, that tighten: they may
add a check, a disclosure or a condition for a claim, and never relax one, add an arm to the family, change a margin,
or change the grid, the seeds or the selection rule. Each states which outcomes had been seen. A repair of a
code defect that changes numbers is an amendment. After the opening it makes the attempt invalid, unless the defect is in the merge
alone and the sealed evaluations are intact.

## 12. Freeze

The freeze is a pull request signed off by the author, **before E1**: from E1 on, trained arms can be compared. It contains:

1. the author's answers to Section 13, or the defaults;
2. the code of the plan, merged, with its tests; the digests of the code, the configuration and this file;
3. the pace calibrations, passed in all three environments;
4. the fixed rules' numbers reproduced by the study's own code, equal to `exec_sizing.txt`;
5. the rates of E0 and the plan written by the budget script, cuts included;
6. a rehearsal of the whole pipeline at smoke scale, merge and decision table included, on simulated outcomes for every row of Section 9.

Between E2 and C1 only one thing is committed: the selection record, written by the script.

## 13. Open decisions for the author

The default is used if there is no answer by the freeze.

1. **Starting pace.** *Default (used without an answer): matched as in A3, with H-free as the check.* This is the author's instruction of 2026-12-24. The alternative
   is a moderate start for both arms, matched directly to each other. It gives the hierarchy a fairer
   chance in the positive control, but A5's attempt at one failed its acceptance and it needs a new calibration. This is the
   choice most likely to matter. The draft's recommendation is the alternative, but it departs from the instruction, so it needs an explicit yes.
2. **Bar of the assay.** *Default: 50 % of the hand-written rule's gain (about 7.9 bp).* Lower than 45 % would let a
   memoryless rule pass.
3. **Margin of the negative control.** *Default: 1.865 bp, half the minimum relevant effect.* The full 3.73 bp would be easier to
   meet and would say less.
4. **Seeds.** *Default: 20.* 24 seeds in C1 to C3 cost about 11 USD more and leave a reserve of about 19 USD.
5. **The attribution arms.** *Default: run them, ten seeds, first to be cut.* Dropping them saves about 30 USD, but a win of F could
   then not be told apart from a handicap of H's start.
