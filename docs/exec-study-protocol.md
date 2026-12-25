# Protocol: does a hierarchy execute better than a flat agent, and when? (issues #95, #1)

**Status: FROZEN on 2026-12-25.** At the freeze no arm of this study had been trained beyond the two updates
per arm of E0's smoke runs, under the test root. The only numbers in this
file that were computed for it come from fixed rules on a design stream
(`experiments/xl/tools/exec_sizing.txt`), from arithmetic on committed records
(`experiments/xl/tools/exec_design.txt`), from the pace calibrations (Section 4.3) and from E0's rates
(Section 10). From the freeze (Section 12) on, a change is an amendment (Section 11). Design
choices and reasons: `docs/decisions/XL.md`, section of 2026-12-25. Implementation: `docs/exec-study-plan.md`.

**This is a new study with its own ledger.** The HRL search (`docs/hrl-search.md`) is closed by its amendments
A7 and A8 and stays closed. Its outcomes are not evidence here. Two things are reused: its code and, for
planning only, its costs and the spread of its differences (Sections 8 and 10).

## 1. Question, estimand, endpoint

**Question.** At equal parent orders, information and budget, does a two-level agent execute better than a
flat agent, and does the answer depend on whether there is something to decide at a slow time scale?

- **Task.** The search's mandate task, unchanged (`docs/hrl-search.md`, section 4.3; `xl/mtask.py`): weekly
  episodes, 20 assets, one tape of parent orders for every arm, a new directive every day with a deadline of
  2, 6, 12 or 24 hours, settlement of any remainder at the worse of two prices.
- **Endpoint.** Implementation shortfall IS, in bp of arrival notional, pooled over the scored parents of an
  evaluation set. Lower is better. In the control environments it includes the surcharge of Section 2.
- **Estimand.** `D = E[IS(F) - IS(H)]`, over training seeds and market paths drawn together. Positive: the
  hierarchy is cheaper. It compares two complete training recipes (Sections 3 and 4), and it is conditional on
  the configuration selected for each, on one feature normaliser and on one pace calibration: the tuning is
  not repeated, so its variability is not in the intervals.
- **Unit.** The seed. Seed s has its own training pool and its own evaluation set of 256 episodes; both arms
  use both. Episodes and hours are never observations.
- **Minimum relevant effect: 3.73 bp**, the value the author fixed on 2026-12-21, in all three environments.
  The search's formula (a tenth of TWAP's shortfall before fees) gives 3.31 bp on the design stream of the
  default market, close enough to keep the constant. In the controls the formula would give 7.32 bp, because
  the surcharge adds about 40 bp to every rule that ignores the signal. That addition is not a cost such a
  rule manages, so the formula is wrong there, and the constant is kept.

## 2. The three environments

All three are the XL market of the search (`envs_xl` preset m, 5-minute execution, base condition, default
parameters), whose bars satisfy L <= min(O, C) <= max(O, C) <= H. For a given stream and episode index **all
three have the same prices, volumes and parent orders**. They differ in two things only.

**The hidden cycle.** In the two controls an hour h of the episode is *expensive* (z = 1) when `(h + phase)
mod 16 < 8`: eight expensive hours, eight cheap ones. The phase is drawn once per episode, uniformly on 0..15,
and is never shown. Every unit traded in an expensive hour, by a market order, a passive order or the
settlement, costs **kappa = 80 bp of its arrival notional** more. The surcharge is booked in the shortfall
(and so in the reward), never in the account, so cash and weights do not reveal it. It does not depend on
prices or volumes, so nothing else reveals it either.

**The signal.** At the start of every hour every arm sees one number, held through the hour.

| Environment | Surcharge | Signal at the start of hour h |
|---|---|---|
| **Positive control** | kappa = 80 bp | `y_h = z_h - 1/2 + 2 e_h`, e_h standard normal, independent |
| **Negative control** | kappa = 80 bp | the same formula on the cycle of a second, independent phase |
| **Default** | none | 0 |

The negative control's input has exactly the law of the positive control's input, and carries no information
about the cost. In the default market the input is a constant, so the networks are the same.

### 2.1 What fixed rules gain (design stream, no learned policy)

The **hand-written two-level rule**. *Upper level, every hour:* compute the exact probability b that the hour
is expensive from all signals so far (Bayes over the 16 phases). If b > 0.3 and the order can afford to wait
(hours left after this one at least twice what the participation cap needs for the remainder at the last
hour's volume, and at least one), hand down nothing. Otherwise hand down the whole remainder. *Lower level:*
passive-first's slices. Its three constants were chosen on `design_a` (256 episodes) from 54 combinations. All
gains below were measured on 2,048 episodes of `design_b` that served no choice. Its first 256 episodes had
been used to fix the noise and the surcharge (`exec_sizing_scan.txt`) and are left out.

| Rule, against passive-first | Positive control: gain, bp (s.e.) | Negative control: gain, bp (s.e.) |
|---|---:|---:|
| **hand-written two-level rule (belief)** | **15.78 (0.31), 4.2 times the minimum relevant effect** | -0.25 (0.43) |
| perfect knowledge of the state | 22.99 (0.32) | not applicable |
| belief refreshed only every 4 hours | 15.40 (0.34) | -0.09 (0.45) |
| belief refreshed only once a day, at the issue | 10.51 (0.36) | -0.61 (0.43) |
| mean of the last 4 signals | 8.78 (0.32) | +0.14 (0.34) |
| **memoryless: the current signal only** (best of 144) | **5.82 (0.27)** | -0.31 (0.29) |
| memoryless, with the order's own remainder as memory (best of 144) | 5.49 (0.29) | 0.00 (0.31) |
| best rule that ignores the signal (of 40) | -0.17 (0.24) | -0.17 (0.24) |

Passive-first costs 66.47 bp in the controls and 26.38 bp in the default market, where it is the best of the
search's 13 fixed rules (TWAP 33.08).

### 2.2 Does the positive control need slow decisions?

- **For waiting, yes.** The gain comes from working an order hours later than one otherwise would. Orders with
  a 2-hour deadline gain 0.8 bp, those with 12 and 24 hours 23 and 30 bp. A belief refreshed once a day keeps
  67 % of the gain.
- **For memory, not entirely.** The best memoryless rule found gets 37 % of the gain, by waiting for a low
  reading. A rule without memory can also store what it has seen in the order's own remainder, by sending a
  little after each low reading. The version tried gets 35 %. With impact and caps removed, the best
  memoryless thresholds found (free in the deadline and the hours left) get 9.0 bp against 19.9 for the
  belief, 45 % (`exec_design.txt`, part 2).
- **So the assay is a performance bar, not a proof of memory.** The bar is 50 % of the hand-written rule's
  gain, 7.9 bp in the market. Every memoryless rule tried in the market stays below it. A better one may
  exist: in the idealisation without impact one would pass in absolute terms. A four-hour average of the
  signal passes (56 %). The paper may not say that passing requires memory. It reports each arm's gain next to
  the memoryless rule's.
- **What it is.** The signal arrives once an hour, for all assets together, and H's upper level decides once
  an hour, for all assets together. F meets the same signal twelve times an hour in a network that it applies
  to each asset. The positive control is therefore a favourable case for a hierarchy, on purpose. A result
  there says that a hierarchy helps (or not) *when slow information exists and matters*. It does not say how
  often that is so in a market.

### 2.3 Code changes each environment needs (none is written here)

- *Controls:* the cycle, the signal and the belief (`xl/exec_env.py`, from the sizing script); a surcharge per
  hour added to the slice and settlement costs in `mtask.run_episode`, as a part of its own next to cost and
  timing; the signal as a global hourly input in `marms.upper_parts`. With the surcharge and the signal off,
  the search's numbers must come back bit for bit.
- *Default:* the same code with both off.
- *All three:* the account's gross cap goes from 2 to 100. The cap has no role in this task, but on one
  training pool of the search it bound in two episodes and voided a cycle for both arms. It bound in no design
  episode under any rule tried (largest gross over value 1.34), so the change alters no number there.

## 3. Arms

| Arm | What it is | Parameters | Forward multiply-accumulates per simulated hour (about) |
|---|---|---:|---|
| **H** | two levels: hourly share per asset, then market and passive shares per slice and asset | 142,574 | 8.5M (1 hourly evaluation, 240 slice evaluations) |
| **F** | flat: market and passive shares per slice and asset | 141,531 (-0.7 %) | 11.8M (240; its hourly inputs are embedded once an hour) |
| *H-fixed* | H's upper level; the slices follow passive-first's rule | 107,689 (not matched) | 0.1M (1) |
| *F-belief* | F, plus the exact belief b as one more input | 141,608 | 11.8M (240) |
| *H-free* | H with no offsets on its starting pace (Section 4.3) | 142,574 | as H |

H and F are the primary comparison. The arms in italics are attribution arms, in the positive control only,
and descriptive.

- **What the attribution arms separate.** *H-fixed* against H: learned slices against passive-first's rule,
  which also lacks the learned arms' floor on market orders in the deadline hour. *F-belief* against F:
  whether F lacks the inference from past signals or the use of it. It stands for the review's "flat agent
  with the regime inputs". Neither H nor F has regime inputs beyond the signal, and both get the signal, so F
  already is that agent. F-belief has more information than H, and is no comparator for a claim. *H-free*
  against H: how much H's starting pace matters.
- **References**, never trained: passive-first (*the passive rule*), TWAP, the hand-written rule and the
  memoryless rule with the constants of `exec_sizing.txt`, the rule with perfect knowledge. Their constants
  are never re-tuned.

**What is matched between H and F, and how the code verifies it** (tests and a parity table that the runner
prints and stores; a mismatch stops the run):

| Matched | Verified by |
|---|---|
| parent orders, prices, signals | digests of q, B and y per seed, equal for both arms |
| information: at every slice F sees all that any level of H sees. New here: H's slice level also gets the asset's identity and the signal, which F has | the test by input names in `tests/test_mandate.py`, extended in both directions |
| masks: a decision on an asset with nothing left to send enters no policy update. New here for H's upper level: in the search its mask stayed on | a unit test on a constructed episode |
| parameters, within 5 % | `marms.f_hidden`, which refuses otherwise |
| environment steps: 10M simulated hours per fit, 128 environments | the manifest and the counted updates |
| reward, deadline floor, passive orders, discount, optimiser, networks | one `Shared` object used by both |
| tuning: grid size, seeds, validation set, rule | the plan digest (Section 4) |

Not matched, and reported: multiply-accumulates (F about 1.4 times H), optimiser steps (H updates two networks
per batch), wall time and billed cost. "Equal budget" means equal simulated experience and equal tuning fits.
F sees the other assets' hourly inputs at every slice, H's slice level only through what the upper level hands
down: that is the hierarchy. The search measured 6,987 simulated hours per second for H and 6,501 for F in
training (`docs/hrl-search.md`, A2).

## 4. Tuning, the advantage time scale and the starting pace

### 4.1 The grid, the same size for every learned arm

Learning rate in {1e-4, 3e-4, 1e-3} times the advantage estimator's horizon T in {1.6, 5.6, 19.5} hours: nine
points. T is the e-folding time of the trace, `lambda = exp(-(hours per decision) / T)`.

| T (exact) | lambda per 5-minute slice | lambda per hour | In the search |
|---|---:|---:|---|
| 1.6 h (1.625) | 0.95 | 0.540 | the slice level under "per decision" |
| 5.6 h (5.628) | 0.9853 | 0.837 | not tried |
| 19.5 h (19.496) | 0.99573 | 0.95 | every level under the hourly clock |

- **F, F-belief:** T applies to their one level.
- **H, H-free:** T applies to the slice level. The upper level keeps 19.5 h, the value of the search's hourly
  level in every cycle, under either clock.
- **H-fixed:** T applies to its only level, the upper one.

Every arm can therefore choose among the same three horizons for the level that sends orders. The upper
level's long horizon is part of what a hierarchy is: H can use a long and a short horizon at once, F one of
them. The study therefore compares recipes, and does not isolate the hierarchy from its two time scales.

### 4.2 Selection, fixed now

- **Fits.** Two tuning seeds per grid point, 10M simulated hours each, the budget of the confirmation: 18 fits
  per arm and tuned environment.
- **Where.** H, F, H-fixed and F-belief are tuned on the positive control, H and F also on the default market.
  **The negative control is not tuned.** It runs the recipes selected on the positive control, because it asks
  whether those recipes produce a D where there is nothing to find. H-free uses H's selected point.
- **Rule.** The lowest mean over the two seeds of the pooled IS on the environment's validation set (256
  episodes, common to all arms), at the **final** checkpoint. Ties: smaller rate, then shorter T. A point with
  a diverged fit is not eligible. No eligible point: Section 6.
- **No extension.** A selected point at the edge of the grid is reported as such, and the grid is not
  extended.
- **Order.** H and F on the positive control first (E1a), then the futility check, then the rest.
- **Futility stop, checked once, right after E1a.** If on the positive control's validation set neither H nor
  F, at its selected point, gains at least 25 % of the hand-written rule's gain over passive-first, the study
  stops there. It is declared uninformative, and the confirmation streams are never opened. "At least" is
  literal: an arm that gains exactly 25 % lets the study go on.

### 4.3 Starting pace

**Rule, fixed here before any calibration of this study ran** (ORACLE's choice of 2026-12-25; it replaces the
task brief's "matched as in the search", which was the brief's wording and not an instruction of the author;
the author confirms or changes it at the freeze, Section 13, decision 1):

1. **First choice, a common moderate start.** Both arms start from one moderate pace, matched directly to each
   other: a joint search over both arms' actor offsets on `pace_calib` such that untrained H and untrained F
   fill the same quantities in the first hour within A3's acceptance (0.25 pp pooled, 1 pp in each cell), with
   the non-degeneracy condition of the search's amendment A5 (no level starts saturated: H's upper level must
   keep a spread of its hourly share that allows exploration). This is what the author chose for the search on
   2026-12-21 (A5). A5's own calibration, which matched each arm to a predeclared reference pace, failed its
   acceptance and was not adopted; the joint search targets the acceptance between the two arms instead.
2. **Fallback, the search's match (A3 item 2, which A6 left in place).** H's actor biases carry offsets such
   that untrained H fills what untrained F fills; F has no offsets.
3. **Which one applies is decided by the calibration alone**, with untrained policies and before any fit: the
   common start if its check passes the acceptance and the non-degeneracy condition in each of the three
   environments, otherwise the fallback, if the fallback's check passes in each of the three. If neither
   passes, no fit starts and the author decides before the freeze. The check uses other initialisations, other
   paths and other exploration-noise keys than the calibration. Both calibrations are run and both records are
   committed, whichever applies. `freeze.json` records the start that applies; nothing can change it later.

**Known weakness of the fallback.** In the search the A3 match put H's upper level at the bound of its offset,
where it hands down 99.8 % to 100 % of the remainder and hardly explores (`docs/hrl-search-results.md`,
Section 5). In the positive control that level has to learn to hand down *nothing*. Under the fallback the
control can therefore handicap H exactly where the study looks for its benefit, and every claim then says "a
hierarchy started at the matched pace" (Section 9).

**The moderate pace** (fixed on 2026-12-25 before any calibration ran; `docs/decisions/XL.md`, step 4): leg by leg,
the midpoint of TWAP's and passive-first's market and passive first-hour fills on `pace_calib`, pooled over the
parents.

**The attribution arms' starts.** F-belief takes F's offsets, H-free none. H-fixed gets an upper offset of its own
from the same calibration: its slices are passive-first's, so H's offset would not give it the matched pace. One
offset cannot match two legs, so its acceptance is on their sum, with the same tolerances. The non-degeneracy
condition holds for it too. If either fails, H-fixed starts with no offset, and the calibration's record says so.

**In both cases** *H-free* (no offsets) describes how much the start matters; it inherits H's selected point,
so a small difference does not clear the start.

**Outcome of the calibrations** (2026-12-25, untrained policies and fixed rules only, no shortfall computed;
`checks/exec_pace_calibration.out`, records `xl/exec_pace_common.json` and `xl/exec_pace.json`):

- **The common moderate start passed in each of the three environments, so it is the start that applies.** On
  `pace_check` H minus F is -0.018 pp (market orders) and +0.032 pp (passive orders) pooled, against a tolerance
  of 0.25, and at most 0.534 pp in a cell, against 1. No action head of H or F starts with a spread below
  4.10 pp (the condition asks for at least 1). H's upper level starts by handing down between 27 % and 73 % of
  the remainder (16th to 84th percentile).
- **The search's match failed its check** (-0.310 and +0.251 pp pooled; 1.225 pp in a cell). There is therefore
  no fallback: if the author gives up the common start at the freeze, no fit can start before a further
  calibration passes.
- **H-fixed's own offset failed** (1.149 pp in a cell), so H-fixed starts with no offset and hands down about
  half of the remainder each hour. A comparison of H-fixed with H therefore also contains a difference in
  starting pace, and is described as such.
- **What "the same pace" covers.** The acceptance is on the fills of the first hour. Inside that hour H's
  first slice is faster than F's (0.960 % against 0.846 % of arrival notional with market orders, 0.886 %
  against 0.787 % with passive ones). The three checks share paths, orders, initialisations and noise, and are
  not three independent confirmations.

### 4.4 Details fixed now

- A fit is 465 updates of 128 episodes (9,999,360 simulated hours), each episode used once, drawn from the
  seed's own pool. 4 epochs, 4 minibatches, gamma 0.9995 per hour, as in the search. Training uses the
  stochastic policy, every evaluation the deterministic one.
- The normaliser uses 64 episodes of `norm` and is common to all arms, seeds and environments.
- Initialisation and exploration keys: `fold_in(PRNGKey(20261224), 271)`, then the seed, then the arm's index:
  H 0, F 1, H-fixed 2, F-belief 3. H-free uses H's index, so that it and H differ only by the starting offsets.
  A seed uses the same keys in the three environments.
- A finished hour (nothing left on any asset) leaves the upper level's policy mask and stays in its value mask,
  as at the slice levels. The horizons are the printed values (1.625, 5.628 and 19.496 h), so the upper level's
  lambda is 0.9500007 per hour.
- All of this and the protocol's digest are in one file, `freeze.json`. The selected points, which come after
  the freeze, are in `selection.json`, written by the script. The runner has no other source.

## 5. Streams and seeds

One key root for the study, `20261224`. The search's root is 20261218 and M1's is 20261217. Each stream is
`fold_in(root, index)`, then a sub-stream, then the episode.

| Stream | Index | Sub-stream | Use |
|---|---:|---|---|
| `design_a`, `design_b` | 201, 202 | - | fixed rules: choice of constants, measurement. **Drawn on 2026-12-24 and 25** |
| `norm` | 211 | - | statistics of the feature normaliser |
| `pace_calib`, `pace_check` | 221, 222 | - | untrained policies only |
| `tune_train` | 231 | tuning seed | training pools of the tuning fits |
| `validation` | 241 | - | selection (Section 4.2) |
| `smoke` | 251 | any | smoke runs and rehearsals, under the test root |
| `confirm_train`, `confirm_eval` | 261, 262 | seed | confirmation: pool and evaluation set of a seed |
| `policy` | 271 | seed, arm | initialisation and exploration noise |

The idealised numbers of `exec_design.py` and `exec_signal_forms.py` use NumPy generators and no market path.

- **Seeds.** Tuning 2,000,000 and 2,000,001. Confirmation 2,100,000 to 2,100,019 (the attribution arms use the
  first ten). Untrained initialisations of the pace calibrations 2,800,000 to 2,800,999. Smoke from 2,900,000.
  The search used seeds below 1,000,000 and reserved 1,000,000 to 1,999,999.
- **Enforced in code** (`xl/exec_streams.py`). A run declares its purpose, and each purpose can derive only
  its own streams and seeds. The confirmation keys exist only through an authorisation. It needs a frozen
  protocol whose digest matches, the committed selection record, and an opening row on `origin/v2`. A test
  checks that no other module derives a key from the root.
- **Before the freeze** nothing is drawn under the study's root except the `design`, `norm` and `pace` streams
  already drawn. E0's smoke runs, its rate measurements and every rehearsal use the `smoke` stream under the test
  root, and a rehearsal of the confirmation the confirmation's stream names under that root. (Some unit tests
  compare key values of the tuning streams under the study's root. They draw no episode and no policy with them.)
- **The search's streams are not used at all**, its reserved confirmation stream included.
- `freeze.json` and `selection.json` are in `results/exec-study/`. The number 20261224 also appears as an
  unrelated key in `checks/m1_eltra_by_scenario.py`, on M1's simulator; it draws none of this study's streams.
- Within a seed the three environments share paths and parent orders, so that D in two of them can be
  compared.

## 6. Failures

| What | Where | Consequence |
|---|---|---|
| infrastructure: a lost pod, a crash without a result | any fit | the same fit again, same seed; never because of an outcome |
| divergence: a non-finite loss, parameter, optimiser state, raw action, account value or shortfall, in training or in either evaluation of the fit | tuning | that grid point is not eligible |
| | confirmation | it is the recipe's outcome: the seed's IS for that arm is that of the **immediate** rule on the same set, the dearest reference and the same for every arm |
| no eligible grid point | H or F, positive control | study uninformative, stops |
| | H or F, default market | C3 is not run; its two hypotheses leave the family |
| | an attribution arm | that arm is dropped; nothing else changes |
| three or more distinct seeds at which H or F diverged, counted together, in one environment | confirmation | that environment is uninformative. Its hypotheses, and the contrast if it is a control, keep their place in the family with p = 1. If it is the positive control, so is the study |
| | an attribution arm | reported, no comparison |
| a non-positive execution price or a binding gross cap | any | the episode is counted, reported per arm and kept |
| a bad but finite policy | any | counts with its own IS |

A fit has one evaluation; H and F of C1 have two, the second with the negative control's signal (Section 7). A
divergence in either makes the whole fit a diverged one: the seed's IS for that arm is the immediate rule's, and none
of its other values is reported.

The three causes (infrastructure, divergence, simulator flag) are separate fields of a fit's record. The code
of the search merges some of them in one flag, and that check is not reused. No seed is excluded.

## 7. Hypotheses and analysis

The confirmation is one attempt: 20 seeds, no interim look. The runner prints only which jobs are complete.
Results, failure flags included, go to files that the merge reads first. One merge, after the last planned
fit, computes everything below. All tests are on the per-seed values, with 19 degrees of freedom.

**Step 1, assay sensitivity (positive control).** With G_s the hand-written rule's gain over passive-first on
seed s's set, and g_s(A) that of arm A, test `E[g(A) - 0.5 G] <= 0` against `> 0`, one-sided paired t, for A =
H and A = F, Holm at 0.05. The assay **passes if at least one arm rejects**. It does not require both: an arm
that fails where the other succeeds is an answer to the question, not a fault of the experiment. **If neither
rejects, the study is uninformative, not negative**, and Step 2 is reported without tests. The test is a gate
for the experiment. For a single arm the paper reports the share of G it reached, and never infers from a
missed bar that the arm did not learn the signal.

**Step 2, the comparisons.** Six null hypotheses:

| Environment | Superiority null (two-sided paired t) | Equivalence null (two one-sided t tests) |
|---|---|---|
| Positive control (**primary**) | D+ = 0 | \|D+\| >= 3.73 bp |
| Negative control | - | \|D-\| >= 1.865 bp, half the minimum relevant effect |
| Default market (secondary) | D0 = 0 | \|D0\| >= 3.73 bp |
| Positive minus negative, per seed | D+ - D- = 0 | - |

- **Multiplicity.** Holm at familywise 0.05 with Shaffer's divisors. D = 0 and |D| >= 3.73 cannot both be
  true, so at most four of the six nulls are true at once. The ordered p-values are compared with 0.05 / 4, /
  4, / 4, / 3, / 2, / 1, stopping at the first that is not below. If the default market is cut, four nulls
  remain, at most three true: / 3, / 3, / 2, / 1. The gate of Step 1 can only remove rejections.
- **Intervals.** 95 % t-intervals for every D, labelled as not adjusted, and the interval at the level at
  which each equivalence test was decided.
- **The contrast** says whether the difference between the recipes changes when the signal carries
  information. It does not say how.
- **The margin of the negative control** is a judgement: half of what counts as relevant. In the search's
  cycles with lambda per decision and corrected code (05 to 10) the exploratory D was 0.06 to 0.62 bp at the
  final checkpoints.
- **Every per-seed value is published**, with a plot, because the t-test's level is not guaranteed for a
  skewed mixture of seeds (Section 8).
- **Cases fixed now.** If an arm's values are identical in every seed, the test is undefined and its p is 1.
  If D = 0 is rejected and equivalence is found for the same D, the row of Section 9 is "no relevant
  difference", with the sign and size of the small difference. A contrast that is found without a better
  recipe, or with the opposite sign, is reported in the table and gets no sentence.
- **Default market.** Its signal is the constant 0 and its belief is 0 (no hour is expensive). The rules that
  use the signal carry no information there and are not reported for it.

**Descriptive, no test:** use of the signal by each trained policy, as its IS on the same positive-control
sets with the signal replaced by the negative control's, minus its IS with the true one; the attribution arms
on ten seeds (paired differences with 95 % intervals), every reference rule, the gain of each arm as a share
of G and next to the memoryless rule's, whether any arm beats passive-first in the negative control, results
by deadline, the cost, timing and surcharge parts, the share of notional executed in expensive hours, H's mean
hourly share when b is above and below 0.5, seeds that diverged, tuning results of all grid points.

- **H's mean hourly share** is the share its upper level chose, averaged over the asset-hours with something left
  to trade. Deadline hours are left out: the task hands everything down there, whatever the level chose.
- **Flagged episodes.** A seed's counts in `per_seed.json` (non-positive prices, binding gross cap) add training
  and evaluation. `disclosures.json` keeps them apart.

## 8. Number of seeds and power

20 seeds. From `experiments/xl/tools/exec_design.txt`, part 3 (simulated, first Holm step, 0.05 / 4).

**What the records say.** `checks/hrl_search_results.out` gives the SD of D over training seeds for the
search's ten cycles. Among the seven with two levels, default inputs and passive orders (01 to 07) it is 0.16
to 0.60 bp in six and 1.73 in cycle 03, with four or five seeds each. The largest one-sided 80 % upper bound
is 2.69 bp (cycle 03). All of that is on one common evaluation set. Here each seed has its own set, which adds
the paths' share: 0.99 bp per set for the difference between two competent rules. Added in quadrature: a
planning SD of **2.87 bp**. This is an assumption built from the records, not a bound they give.

| Test, n = 20 | Power at SD 1.5 | at 2.87 | at 4 | at 5 | Largest SD with power 0.80 |
|---|---:|---:|---:|---:|---:|
| primary, true D = 3.73 bp | 1.00 | 1.00 | 0.91 | 0.71 | 4.5 |
| no relevant difference (3.73), true D = 0 | 1.00 | 1.00 | 0.90 | 0.62 | 4.4 |
| negative control (1.865), true D = 0 | 1.00 | 0.38 | 0.03 | 0.00 | 2.2 |
| negative control (1.865), true D = 0.5 | 0.94 | 0.29 | 0.03 | 0.00 | 1.8 |
| assay, an arm with 75 % of the rule's gain | 1.00 | 1.00 | 0.99 | 0.92 | 5.9 |

**What this does not show.**

- *No record gives the SD in the positive control.* The search never trained there. If some seeds find the
  signal and others miss it, the SD can exceed 5 bp and the primary test is underpowered. The claim is
  conditional: for each test alone, with normal differences, power is at least 0.80 up to the SD in the last
  column.
- *The negative control is the weak spot.* It needs an SD of about 2 bp or less. Cycles 01, 02 and 04 to 07,
  with the paths' share added, are consistent with that. Cycle 03 is not. If it fails, the paper says so
  (Section 9).
- *Normality.* When one seed in ten or twenty misses by 10 bp and the mean is zero, the test at 0.0125 rejects
  in 11 to 12 % of the experiments (`exec_design.txt`). Twenty seeds cannot exclude a rare failure. Claims are
  worded for the seeds run.
- *The whole procedure* (gate, family, failures), simulated in `experiments/xl/tools/exec_power.txt`: with
  normal differences the largest error of Step 2 over the corners is 0.053, within Monte Carlo error of 0.05.
- *Diverged fits are costly.* A diverged fit gets the immediate rule's shortfall (Section 6). If each fit
  diverges with probability 0.01, the chance of the row "hierarchy better" at a true D+ of 3.73 bp and SD 2.87
  falls from 0.98 to 0.79; at 0.02, to 0.64. The rule is kept, because any milder value could make a diverging
  recipe look better than it is, and the number of diverged fits is reported next to every result.
- *The family is not protected against skewed seeds either.* If 5 to 10 % of the seeds differ by 10 bp from the
  rest, the error of Step 2 is 0.13 to 0.20 with the mixture in the positive control only and 0.22 to 0.40
  with it in all three environments. The per-seed plot is the reader's check, and a result that rests on one
  or two seeds is described as such.

The number of seeds is not raised after the data are seen. A wide interval is reported as inconclusive. "No
relevant difference" is concluded from the equivalence test only, never from power or from a large p-value.

## 9. Decision rules: what each outcome lets the paper say

Written before any outcome. "Found" means rejected in Step 2. In every sentence "the hierarchy" is the
two-level recipe of this protocol, *started as Section 4.3 fixes* (the sentence names the start that applied: the common moderate start, or the matched pace), and "the flat agent" is its flat recipe.

| Outcome (positive control) | What the paper may say | What it may not say |
|---|---|---|
| **Uninformative**: futility stop, no eligible point, three diverged seeds, or no arm passes the assay | "Under this budget neither agent was shown to reach half the gain of a simple rule that uses the signal, so the experiment cannot tell the recipes apart", with the share each reached (or the failure that occurred) | anything about D, in any environment |
| **Hierarchy better**: D+ = 0 rejected, D+ > 0 | "With slow information present, the hierarchy executed the same orders at a lower shortfall", the estimate, its interval, and whether the estimate is above or below 3.73 bp | "by a relevant amount", unless the lower end of the 95 % interval is above 3.73; that hierarchies are better in general, or in markets; that the hierarchy *alone*, apart from its two time scales, is the reason |
| ... and the contrast is found, > 0 | adds "and the advantage was larger than where the signal carries no information" | without it: that the slow information is the reason |
| ... and F misses the bar | adds the share of G that F reached | that a flat agent cannot, or did not, learn the signal |
| **Flat better**: D+ = 0 rejected, D+ < 0 | the mirror statements | that the architecture is the cause: H's start is a known handicap. H-free is reported next to it and does not remove this limit |
| **No relevant difference**: equivalence found | "The two recipes differ by less than 3.73 bp here", next to the share of G each reached. If D+ = 0 is rejected too, also the sign and size of the small difference | "no difference", "the hierarchy is useless" |
| **Inconclusive**: neither found | the interval, and that the experiment did not resolve the question | any reading of the p-value |

- **Negative control.** Equivalence found: "without information the recipes differ by less than 1.865 bp". Not
  found, or uninformative: the paper says that a difference between the recipes unrelated to the signal is not
  excluded, next to the primary result, with the interval.
- **Default market.** The same table with "in the default XL market" for "with slow information present",
  without the rows on the contrast and the bar. If both arms are above passive-first, as in every cycle of the
  search whose agents could rest passive orders, the paper adds that neither is a good executor there. If cut:
  "not run".
- **"When does it help?"** may be answered only as a comparison of these three environments.
- In every case: one simulator with illustrative parameters, a synthetic signal, one task. No profit, no
  market, no statement on M1's hypotheses, which stand as published. All outcomes are published.

## 10. Budget and stop rules

**Cap: 150 USD in all**, tuning, failed and rejected pods included. The rate is the mean of the search's four
default-size cycles 02, 03, 05 and 06 (28.82 USD billed for 64 fits): **0.450 USD and 0.506 GPU-hours per
fit** of 10M simulated hours, everything included.

| Cycle | Arms x points x seeds | Environment | Fits | GPU-hours | USD |
|---|---|---|---:|---:|---:|
| E0 GPU smoke and rates | all, no outcome read | all | - | 4.5 | 4.0 |
| E1a, E1b tuning | (H, F), then (H-fixed, F-belief); x 9 x 2 | positive | 72 | 36.4 | 32.4 |
| E2 tuning | 2 x 9 x 2 | default | 36 | 18.2 | 16.2 |
| C1 confirmation | 2 x 1 x 20 | positive | 40 | 20.2 | 18.0 |
| C2 confirmation | 2 x 1 x 20 | negative | 40 | 20.2 | 18.0 |
| C3 confirmation | 2 x 1 x 20 | default | 40 | 20.2 | 18.0 |
| C4 attribution | 3 x 1 x 10 | positive | 30 | 15.2 | 13.5 |
| **Planned** | | | **258** | **135.0** | **120.2** |
| Reserve | | | | 33.5 | 29.8 |

**What a dearer fit does** (`tools/exec_budget.py`, all arms at the same rate, E0 at its 4 USD). At the check
after E0, whose total has a margin of 1.10, the first cut comes when a fit costs more than 1.14 times the
planning rate (0.514 USD) and the second above 1.53 times (0.691 USD). Above 2.54 times (1.14 USD) C1 and C2
cannot be paid. The limit of 25 USD per reservation binds for the jobs of 40 fits above 1.11 times the planning
rate (0.500 USD): such a job then reserves less than 1.25 times its estimate, and may need a second reservation.

- **The measured rate** of an arm is, per fit, its simulated hours at E0's training throughput, times the
  search's overhead ratio (0.506 billed GPU-hours per fit over the training time at the mean of 6,987 and 6,501
  simulated hours per second), at 0.89 USD per GPU-hour, the most a pod of the study may cost. As soon as a run
  of a fit job has closed with finished fits, all arms' rates are multiplied by billed cost over predicted cost,
  summed over all such runs.
- **E0 and the plan of the freeze (2026-12-25).** E0 passed on its third run (reservation `c9f351cd` of the
  third plan; 0.25 USD). Two earlier runs failed before any smoke confirmation and cost 0.27 USD: the first on a
  program the GPU compiler refused, the second in E0's own script (`docs/decisions/XL.md`). The rates of the
  run that passed are used, as `bench` wrote them (`results/exec-study/rates.json`): 7,036 simulated hours per
  second for H, 6,332 for F, 6,436 for F-belief and 78,693 for H-fixed; H-free takes H's. The plan of the check
  after E0 (`plan-04-after-E0.json`, digest `e273c869b0f2`) gives 0.411 USD per fit on average, a total of
  117.23 USD with the margin against the cap of 150 USD, **no cut**, and C1 and C2 payable. Billed so far: 0.52
  USD.
- **Order and jobs.** E0, E1a, futility check, E2, E1b, opening, C1, C2, C3, C4: seven jobs of 30 to 40 fits
  after E0, each with its own reservation, on one pod with three GPUs. The peak of billed cost plus
  reservation is 123.6 USD if jobs cost their estimate (`exec_design.txt`, part 4).
- **Cuts.** The budget script recomputes the total from billed cost, open reservations and what is left to
  run, at the measured rate times 1.10. It runs after E0, after E2 and just before the opening. If the total
  exceeds the cap it cuts, in this order, what has not been spent: (1) C4 together with E1b (29.7 USD); (2) C3
  together with E2 (34.2 USD). A cut stays cut in every later plan, also if a later measurement is cheaper. E1a
  and E2 are reserved from the plan of the check after E0, E1b from the one after E2. If a tuning job runs out of
  time, the last check is made again before the job is reserved again. C1 and C2 are never cut or shortened.
- **What the opening needs.** If the total exceeds the cap after both cuts, at any check, C1 and C2 cannot be
  paid. Just before the opening they must also be admissible at reservation level: billed cost, open
  reservations and 1.25 times the estimates of both must stay within the cap. If either condition fails, the
  confirmation is not opened, and the study is reported as not run.
- **After the opening** no new cut is made. C1 to C4 are taken one at a time, in this order, each reserved from a
  plan written after the last close. A job is given up only when no reservation is open and the cap still refuses
  its own; the next job is then tried. If that leaves C1 or C2 incomplete, the attempt is reported as
  uninformative. If it leaves C3 or C4 incomplete, that part is reported as not run and C3's two nulls keep their
  place with p = 1. No fit is made again in a job that was closed with all its fits.
- **Ledger.** `results/exec-study/ledger.jsonl`, append-only, with the search's discipline: a cycle is planned
  and its reservation merged before it runs; failed and abandoned runs have rows; billed cost, not estimates,
  counts. A reservation is 1.25 times its estimate (the search's factor of 2 would block the last jobs under
  this cap), and at most 25 USD. A pod's hard timeout is what its reservation pays for. A job that runs out
  resumes from its checkpoints under a new reservation, unless a check before the opening cuts it or, after it,
  the cap refuses it. It resumes on the same kind of GPU only, because another kind can change the last bits of
  the paths. When few fits are left, the estimate is raised to what makes the reservation cover the launcher's
  fixed margins (70 minutes) and the longest shard.
- **One confirmation attempt.** C1 to C4 are one attempt with one opening row. There is no second one,
  whatever the result.
- **Stops.** The futility stop, the cap, H or F without an eligible point on the positive control.

## 11. Amendments

Before the freeze the draft may change freely. After it, only dated amendments, in this file, that tighten:
they may add a check, a disclosure or a condition for a claim, and never relax one, add an arm to the family,
change a margin, or change the grid, the seeds or the selection rule. Each states which outcomes had been
seen. A repair of a code defect that changes numbers is an amendment. After the opening it makes the attempt
invalid, with one exception: the defect is in the merge or in the report, the files written by the fits and
evaluations are unchanged (same digests), and the repair makes the code do what this file says. The numbers
before and after are both published. An amendment changes this file's digest: it also updates the protocol
digest in `freeze.json`, in the same pull request, and states the digest it replaces.

**How such a repair is authorised.** By a ledger row `merge_repair` on `origin/v2`, written by the pull request
that is the amendment (`run_exec.py --stage repair`). The row names the digests it replaces and the new ones, of
the code, of this file and of `freeze.json`, and the digest of every file that the fits and evaluations wrote.

- The files must be those of each job's closing row, which binds them before any result is read (the merge itself
  makes the same check, repaired or not). If one has changed, or cannot be shown to be unchanged, there is no
  repair and the attempt is invalid. No row is written before every opened job is done or given up.
- `freeze.json` may differ in its two digests only, and the code in `run_exec.py`, `xl/exec_analysis.py` and
  `xl/exec_report.py` only.
- With the row the guard accepts the new code for the two stages that read results, the merge and the analysis.
  Every stage that fits or evaluates is refused from then on, and no job is given up any more.
- If a finished merge had closed the attempt, the row reopens the merge and nothing else. The merge runs again,
  then the analysis, also when only the report was at fault. The files they replace are kept beside the new ones.
- Without such a row the analysis refuses an opened confirmation if this file or the code has changed.

## 12. Freeze

The freeze is a pull request signed off by the author, **before E1a**: from then on, trained arms can be
compared. It contains:

1. the author's answers to Section 13, or the defaults;
2. the code of the plan, merged, with its tests; the digests of the code, the configuration and this file;
3. the pace calibrations, passed in all three environments;
4. the fixed rules' numbers reproduced by the study's own code, equal to `exec_sizing.txt`;
5. the rates of E0 and the plan written by the budget script, cuts included (E0 trains two updates per arm and
   prints no IS);
6. a rehearsal of the whole pipeline at smoke scale under the test root, and of the merge and the decision
   table on simulated outcomes: every row of Section 9, every case of Section 6 and every permitted cut;
7. `freeze.json`: every constant, level, margin, divisor, cut and the order of the jobs. The analysis reads
   them from it.

Between E1a and C1 only what the scripts write is committed: ledger rows, the selection records, the budget
plan.

## 13. Open decisions for the author

The default is used if there is no answer by the freeze.

**The author's answers, 2026-12-25, given to the operator before the freeze and after E0, when no arm had been
trained beyond E0's two updates and no shortfall of a trained arm had been read:** the default in all five.
(1) the common moderate start, with "moderate" as defined below; (2) 50 %; (3) 1.865 bp; (4) 20 seeds; (5) the
attribution arms are run, ten seeds, first to be cut. Nothing in `xl/exec_freeze.py` changes.

1. **Starting pace.** *Default (used without an answer): the common moderate start, which the rule of Section
   4.3 selected because its calibration passed in the three environments.* "Moderate" is the midpoint of
   TWAP's and passive-first's first-hour fills, a definition made by the implementation before any calibration
   ran; the author confirms it with this decision. The author chose a common moderate start for the search on
   2026-12-21 (A5), where it could not be adopted because its calibration failed. The other option, the
   search's match, failed its check here, so choosing it means a new calibration before any fit. This is the
   choice most likely to matter.
2. **Bar of the assay.** *Default: 50 % of the hand-written rule's gain (about 7.9 bp).* 60 % (9.5 bp) would
   also exclude the best memoryless rule found without impact (9.0 bp), but a four-hour average of the signal
   would fail it, and the risk of an uninformative study grows.
3. **Margin of the negative control.** *Default: 1.865 bp, half the minimum relevant effect.* It has power
   0.80 only up to an SD of about 2 bp. The full 3.73 bp would be easier to meet and would say less.
4. **Seeds.** *Default: 20.* 24 seeds in C1 to C3 cost about 11 USD more and leave a reserve of about 19 USD.
5. **The attribution arms.** *Default: run them, ten seeds, first to be cut.* Dropping them saves about 30
   USD, but then nothing describes how much H's start matters.
