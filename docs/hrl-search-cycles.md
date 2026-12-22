# HRL search: plans of the exploration cycles

Each cycle of the HRL search's exploration phase (`docs/hrl-search.md`, section 2.1) is a set of
runs launched under one written plan, committed before the cycle runs. Its identifier is the
`cycle` field of its ledger rows (`results/hrl-search/ledger.jsonl`). Outcomes of exploration
cycles are exploratory: they are counted and listed, never reported as findings or effect sizes.

## Cycle `mandate-build` (2026-12-21): building the mandate task in the simulator

**Plan** (section 8.2, row 2, CPU part; section 8.4, step 3). Committed before any of its runs.

- **What is built.** The simulator's mandate task of section 4.3 (execution account, settlement,
  shortfall and its cost/timing parts), the arms H and F of section 4.4, the mandatory controls,
  the campaign script `experiments/xl/run_mandate.py` and the ledger wiring of section 6.
- **What runs, on CPU only** (nothing billed, no GPU):
  1. a smoke run of the campaign script end to end (4 environments, 2 PPO iterations per fit,
     4 evaluation episodes): it checks the code path; its numbers are not results;
  2. the non-RL controls (TWAP to the deadline, immediate, hourly slice, passive-first) on the
     development evaluation set at full scale (`eval` sub-stream 0, 256 episodes of 168 hours),
     with the doubled-cost check and the equal-weight tape, giving `MRE_dev`;
  3. a learning check of the training loop on a deliberately easy variant (preset s, 48-hour
     episodes, volatility x 0.1, no jumps, temporary impact x 10, no participation cap), where
     immediate execution is expensive and waiting is nearly free: the learned executors must
     beat immediate execution there;
  4. CPU throughput of one PPO iteration of H and F at the full scale's shapes, for the GPU
     estimate of one simulator cycle (section 8.2, row 3).
- **What is varied.** Nothing: H and F have the programme's defaults (`xl/marms.py`), and no
  learned arm is trained at full scale.
- **What it can show.** That the code runs, that the controls' costs on the development set are
  what they are (fixed rules, not arms), and that PPO lowers the shortfall of both arms on a task
  where that is easy. It cannot show anything about H against F on the programme's task.

**As run** (2026-12-21, commit `c102ec6`, CPU, nothing billed): 5 runs, 0 failed, 0 abandoned,
0 GPU-hours (`mandate-build-smoke`, `-controls`, `-learn`, `-bench`, `-bench-alone`; the
throughput measurement was repeated alone on the host because the first shared it with two other
jobs, with the same rates). Outcomes: `docs/decisions/XL.md` (2026-12-21) and
`results/hrl-search/cpu-*-2026-12-21/`.

## Cycle `mandate-rates` (2026-12-21): GPU rates of the mandate arms

**Plan** (section 8.2, row 2, GPU pilot). Committed before its run.

- **Why.** On CPU the mandate arms run at 145 (H) and 124 (F) simulated hours per second with 64
  environments (`mandate-build`). Two scalings of that rate put one simulator cycle of section 8.2
  row 3 between 63 and 234 GPU-hours, 11 to 42 times the 5.6 GPU-hours planned. No simulator cycle
  is reserved before the rate is measured on the GPU.
- **What runs.** One pod with one RTX 4090: `run_mandate.py --scale full --stage bench` with 32,
  64, 128, 192 and 256 environments per program, each in its own process and output directory, so
  that a size that runs out of memory is recorded and does not stop the others. Three timed PPO
  iterations per arm after compilation.
- **What is varied.** The number of environments per program only. No arm is trained beyond the
  timed updates, nothing is evaluated, and no shortfall is computed.
- **What it decides.** The rate and the memory of H and F as a function of the number of
  environments. From them, an amendment to section 8.2 fixes the size of a simulator cycle the
  budget can pay (hours per fit, seeds, environments per program), the same for both arms.
- **Reservation.** Estimate 1.5 USD (reserved 3 USD), run `mandate-rates-gpu`.

**As run** (2026-12-21, commit `493d8ba`, one RTX 4090, 9 minutes of pod, 0.15 GPU-h, 0.13 USD):
1 run, 0 failed. H runs at 2.3k, 4.3k, 7.0k, 9.3k and 10.8k simulated hours per second with 32, 64,
128, 192 and 256 environments, F at 2.4k, 4.1k, 6.5k and 8.2k; F runs out of memory at 256. The
size of a simulator cycle stands (`docs/hrl-search.md`, amendment A2).

## Cycle `mandate-sim-01` (2026-12-21): the programme's default arms on the simulator's mandate task

**Plan** (section 8.2, row 3; section 8.4, step 4). Committed before its run.

- **What runs.** `run_mandate.py --scale full` once: H and F with the defaults of `xl/marms.py`
  (H: one hourly GRU level above the per-asset 5-minute GRU level; F: per-asset 5-minute GRU with
  the union of H's inputs, parameters within 0.2 % of H's; inputs: M1's 50 features; no ELTRA),
  five seeds (0 to 4), 10M simulated hours per fit, 128 environments, the three-rate check on
  seed 0 for both arms, selection of each seed's checkpoint on validation, evaluation on the
  development set (base costs, doubled costs, the equal-weight tape), and the four controls.
  One pod with three RTX 4090 (`NSHARDS=3`).
- **What is varied.** Nothing. This is the baseline cycle: every later cycle changes one stated
  thing against it.
- **What it can show.** Whether both arms learn on the programme's task at this budget (learning
  curves on validation against their initial policies and against the controls); a first
  development estimate of D with its cost and timing parts; the spread of D over seeds, which the
  power analysis of section 5.2 needs; which of N1 to N5 are far from being met.
- **What it cannot show.** Anything confirmatory: the estimate is on development data, with five
  seeds, and counts as exploration. The code that runs was changed after its second adversarial
  review and not reviewed again; a third review of the merged code is requested in parallel, and a
  defect found there invalidates this cycle's numbers, which is recorded in the ledger if it
  happens. The matched-initial-pace check required before any freeze is not part of this cycle.
- **Stop or go after it.** If neither arm beats TWAP on validation at 10M hours, the next cycle
  changes training (budget, rates, reward scale) for both arms before anything else. If both do,
  the next cycle varies H's design (inputs, levels) under change parity.
- **Reservation.** Estimate 9 USD (reserved 18 USD), run `mandate-sim-c01`.
- **Status after review 3** (amendment A3 of `docs/hrl-search.md`, 2026-12-21). The cycle ran on
  the code that review 3 reviewed. It stays in the ledger and counts; its numbers are engineering
  diagnostics only, and its stop-or-go rule above is not applied. The next simulator cycle is
  planned under A3's defaults.

## Cycle `mandate-review3` (2026-12-21): CPU checks of the revision after review 3

**Plan** (section 8.2, row 2, CPU part; amendment A3). Committed before any of its ledger runs.

- **What is built.** Review 3's fixes and A3's attribution controls (`docs/decisions/XL.md`,
  "review 3 applied").
- **What runs, on CPU only** (nothing billed, no GPU, nothing trained beyond smoke scale):
  1. a smoke run of `run_mandate.py` end to end (4 environments, 2 PPO iterations per fit, the
     tuning seed apart, every control on validation, the fixed-pace family): it checks the code
     path; its numbers are not results;
  2. the controls on the development and validation sets at full scale, which must reproduce the
     committed controls of cycle `mandate-build` to the last digit wherever no fix changes them;
  3. CPU throughput of H, F and the compute-matched F (one PPO iteration), for the change in a
     cycle's cost;
  4. two numerical checks under `checks/`, which are scripts rather than ledger runs: the matched
     initial pace's calibration on the stream `pace_calib`, and the untrained-pace probe of review
     3, finding 5, before and after it, on the review's weeks, `pace_calib` and `pace_check`.
     Untrained policies and fixed rules only.
- **What is varied.** Nothing is compared: no trained arm is evaluated, and no outcome of H against
  F is computed or read, including cycle `mandate-sim-01`'s.

**As run** (2026-12-21, CPU, nothing billed): 11 runs, 0 failed, 0 abandoned, 0 GPU-hours.
Before the rebase onto `v2` (commits `1530c69` and `8ab4938`, not on any branch afterwards):
`mandate-review3-smoke`, `-controls`, `-bench-default`, `-bench-cm`, `-bench-split`, `-smoke-2`
(the second smoke run repeats the first after a label fix). At the rebased commit `6f42e8d`:
`-smoke-rebased`, `-controls-rebased`, `-bench-default-rebased`, `-bench-cm-rebased`,
`-bench-split-rebased`; the smoke run and the controls reproduce the pre-rebase ones bit for bit.
The controls reproduce `mandate-build`'s (to the last digit with the stored denominator), the
calibration's four configurations pass their check, and the probe reproduces review 3's table.
Outputs: `results/hrl-search/cpu-*-review3*-2026-12-21/`, `checks/hrl_pace_*.out`.
## Cycle `mandate-a5` (2026-12-21): CPU checks of the common reference pace (amendment A5)

**Plan** (amendment A5; section 8.2, row 2, CPU part). Committed before any of its runs and before
the calibration against the reference ran.

- **What is built.** `shared.init_pace = "common"` as the default (`xl/marms.py`, `xl/pace.py`),
  its calibration and checks (`checks/hrl_pace_common.py`, `xl/pace_common.json`), the
  non-degeneracy measure, the probe's new rows, and the runner's eligibility under the new default.
- **What runs, on CPU only** (nothing billed, no GPU, nothing trained beyond smoke scale):
  1. the `experiments/xl` test suite;
  2. two numerical checks under `checks/`, scripts rather than ledger runs: the common pace's
     calibration with its check, residuals and non-degeneracy (`hrl_pace_common.py`), and the probe
     (`hrl_pace_probe.py`) with the common rows added. Untrained policies and fixed rules only;
  3. a smoke run of `run_mandate.py` end to end (ledger run `mandate-a5-smoke`): it checks the code
     path; its numbers are not results;
  4. the controls on the development and validation sets at full scale (`mandate-a5-controls`),
     which must reproduce the committed controls of cycle `mandate-review3` to the last digit:
     this change does not touch them.
- **What is varied.** Nothing is compared: no trained arm is evaluated, and no outcome under
  `results/hrl-search/runs/` is read.
- **Reservation.** Estimate 0 USD (local CPU), closed with 0 GPU-hours.

**As run** (2026-12-21 to 2026-12-22, CPU, nothing billed): 2 ledger runs, 0 failed, 0 abandoned,
0 GPU-hours. `mandate-a5-controls` (commit `54541f5`): `controls.json` equal to
`mandate-review3-controls-rebased`'s field for field. `mandate-a5-smoke` (commit `515abd5`, with
A3's `"matched"` default, since `"common"` did not pass): complete, every gate computed, NOT A
RESULT. The `experiments/xl` test suite at the final commit: 259 passed, 22 skipped, 0 failed (an
earlier run failed one test only because the source changed under it while it ran: the
manifest's source identity differed). The calibration script ran three times at full size: a first run, stopped after the
default configuration's F had failed its check; the run committed in `aef412c`, with failing
configurations reported in full; and a rerun after the adversarial review that writes the checked
cells, offsets and protocol into the record (its numbers equal the second run's). Outcome: no
configuration passes A5's acceptance, so `"common"` is not the default (amendment A5, "Result").
The probe's A3 rows reproduce the committed ones to the last printed digit. Outputs:
`checks/hrl_pace_common.out`, `checks/hrl_pace_probe.out`, `experiments/xl/xl/pace_common.json`,
`results/hrl-search/cpu-{controls,smoke}-a5-2026-12-21/`.

## Cycles `mandate-sim-02` and `mandate-sim-03` (2026-12-22): the corrected code, under matched and under unmatched initial pace

**Plan** (section 8.2, row 3; amendments A3 and A5). Committed before either run.

- **Where the programme stands.** A3's defaults are in force. A5's common reference pace, which
  the author chose on 2026-12-21, failed its own predeclared acceptance in every configuration and
  is not adopted, so `"matched"` stays the default and `"common"` cannot run. Under `"matched"`
  H's upper level starts saturated (hour share 0.9976 to 0.99995) and cannot explore (A5, "The
  defect"). No outcome of H against F on the corrected code exists.
- **Why two cycles.** They bracket the open question about initial pace with the two settings that
  can run:
  - `mandate-sim-02`, run `mandate-sim-c02`: A3's defaults, nothing varied
    (`arms_config_sha` `adc4c01ce9abf092`). H starts as F, with an upper level that cannot explore.
    This is the protocol's baseline and the only setting a candidate could be frozen under today.
  - `mandate-sim-03`, run `mandate-sim-c03`: one named sensitivity, `shared.init_pace = "default"`
    (`experiments/xl/configs/mandate-sim-03.json`, `arms_config_sha` `26f135ff02909cf2`): neither
    arm gets an offset, so H starts at the slower pace that review 3 found worth about 3 bp at
    initialisation. Everything else is A3's default (hourly lambda clock, tuning seed 900,
    validation controls, the fixed-pace family). It is not champion-eligible and no candidate can
    be frozen under it.
- **What runs in each.** `run_mandate.py --scale full`: the rate check of both arms on the tuning
  seed (three rates), five assessment seeds (0 to 4) per arm at the chosen rate, 10M simulated
  hours per fit, final and validation-selected checkpoints evaluated on the development set (base
  costs, doubled costs, the equal-weight tape), the mandatory controls and the fixed-pace family on
  development and validation. One pod with three RTX 4090 each (`NSHARDS=3`), launched side by
  side.
- **What they can show.**
  - If D is near zero in both, the hierarchy shows no advantage at this budget whether it starts
    handicapped or favoured, and a better pace control would not change that: the next cycles then
    vary H's design or the training budget, not the control.
  - If D is at or above the minimum relevant effect only without matching, the difference is the
    initial pace (review 3, finding 5), and a re-specified common control is needed before any
    design work; the requirements for it are recorded in `docs/decisions/XL.md` (review of A5).
  - If D is at or above the minimum relevant effect under `"matched"`, the cycle is replicated on
    other seeds before anything else.
  - Also: whether H's upper level moves away from saturation during training under `"matched"`
    (per-level statistics in the logs), and learning curves against validation TWAP.
- **What they cannot show.** Anything confirmatory: development data, five seeds, exploration.
  The reading above is fixed here so that it is not chosen after the numbers. The numbers of
  `mandate-sim-01` play no part in it (A3 item 8); the operator who wrote this plan has seen them
  (development D = -0.01 bp with unmatched pace on the earlier code).
- **Reservations.** Estimate 10 USD each (reserved 20 USD each), three GPUs.

**As run** (2026-12-22, two pods with three RTX 4090 each; `mandate-sim-c02` at commit `44b262c`,
2.65 hours, 7.99 GPU-h and 7.11 USD with two pods rejected for a slow network; `mandate-sim-c03`
at commit `c411b95`, 2.65 hours, 7.97 GPU-h and 7.10 USD with one rejected pod). Both complete:
16 fits each, no failed fit, no gross-scaled or price-violating episode, every check of the merge
passed. Small files: `results/hrl-search/runs/mandate-sim-c02/` and `-c03/`; raw fits and
evaluations: GitHub releases `hrl-search-mandate-sim-c02` and `-c03`.

Development IS in bp, mean over the five assessment seeds, final checkpoints (the
validation-selected checkpoints are the final ones in every fit):

| | `mandate-sim-02` (matched pace) | `mandate-sim-03` (unmatched pace) | `mandate-sim-01`, for reference (earlier code, lambda per decision, unmatched) |
|---|---:|---:|---:|
| H | 32.41 | 32.29 | 31.92 |
| F | 36.33 | 34.88 | 31.91 |
| D = IS(F) - IS(H) | +3.92 (SD 0.39; per seed 4.03, 4.00, 4.46, 3.67, 3.42) | +2.59 (SD 1.73; per seed -0.24, 3.90, 3.46, 3.69, 2.13) | -0.01 (SD 0.31) |
| rate chosen on the tuning seed, H / F | 0.0003 / 0.0001 | 0.0003 / 0.0003 | 0.001 / 0.0003 (on seed 0) |
| TWAP 37.28, passive-first 30.60, best fixed-pace member 32.33, `MRE_dev` 3.73 | | | |

**Reading, by the rule fixed in the plan.** D reaches the minimum relevant effect under
`"matched"`, so the plan asks for a replication on other seeds before anything else
(`mandate-sim-04`, below). It is not a candidate: H is above passive-first in both cycles (N2
fails) and, under `"matched"`, above the best fixed-pace member (32.41 against 32.33).

**What the numbers show beyond that rule, and why D is not read as an advantage of the
hierarchy.** This reading was formed after the outcomes were seen, and it is tested by the next
cycles rather than assumed.

- *D comes from F getting worse, not from H getting better.* Against `mandate-sim-01`, H moves
  from 31.92 to 32.3-32.4, and F from 31.91 to 34.9-36.3. F's configuration is the same in the
  three cycles (zero offsets in each) except for two things A3 introduced for both arms: GAE's
  lambda on the hourly clock, and tuning on a seed apart.
- *The hourly clock changes the slice levels' lambda from 0.95 to 0.95^(1/12) = 0.9957 per
  slice*, for F and for H's slice level, and leaves H's hourly level at 0.95. With lambda per
  decision (`mandate-sim-01`), F's validation IS was 30.0 to 30.3 at 10M hours in every seed and
  nearly flat from 5M on. With the hourly clock it is 34.4 to 35.2 at the chosen rate of 0.0001 and
  still falling fast (39.2-39.8 at 5M); at 0.0003 (`mandate-sim-03`) it ends between 30.6 and
  34.3. F has not converged at this budget under the hourly clock. H's validation IS ends at
  30.4 to 30.8 under `"matched"` and 30.9 to 31.7 unmatched.
- *The rate choice for F was a coin flip.* On the tuning seed, F's validation IS at 0.0001 and
  0.0003 was 35.85 and 35.92 in `mandate-sim-02` and 35.88 and 34.81 in `mandate-sim-03`: the same
  configuration, different GPU runs. One tuning seed cannot separate them, and the slower rate
  was chosen where D is largest.
- *A3's flat-champion rule would lock this in.* It ranks only flat variants that depart from none
  of A3's defaults, so the F of `mandate-sim-02` (36.33) is eligible and a flat agent trained with
  lambda per decision is not. If such an agent reaches about 31.9 on the corrected code, the
  default handicaps the comparator, and D under the defaults measures the choice of lambda.
- *H under `"matched"` did learn.* It started at F's untrained IS (41.06) and ended at 30.4 to
  30.8 on validation, so its upper level was not inert for the whole fit, against what the
  operator expected (A5, "The defect"). The per-level statistics of the last update are in the
  fits' records.

## Cycles `mandate-sim-04`, `-05` and `-06` (2026-12-22): replication, and the advantage clock

**Plan.** Committed before any of the three runs.

- `mandate-sim-04`, run `mandate-sim-c04`: the replication the previous plan requires. A3's
  defaults, nothing varied (`arms_config_sha` `adc4c01ce9abf092`), assessment seeds 5 to 9, tuning
  seed 900.
- `mandate-sim-05`, run `mandate-sim-c05`: one named sensitivity,
  `shared.lambda_clock = "decision"` (`experiments/xl/configs/mandate-sim-05.json`,
  `arms_config_sha` `44d4451f2a8fa2f1`); everything else A3's defaults, matched pace included.
  Seeds 0 to 4.
- `mandate-sim-06`, run `mandate-sim-c06`: two named departures, `lambda_clock = "decision"` and
  `init_pace = "default"` (`configs/mandate-sim-06.json`, `arms_config_sha` `55c210a675955299`):
  the configuration of `mandate-sim-01` on the corrected code, with tuning apart. Seeds 0 to 4.
- **The question.** Does F trained with lambda per decision reach a lower development IS than F
  trained with the hourly clock, and by how much, on the corrected code? And does D survive when
  each arm is given the better of the two clocks?
- **The reading, fixed now.**
  - If F's mean development IS with lambda per decision is lower than with the hourly clock by at
    least `MRE_dev`, the hourly clock handicaps the comparator. Then D under A3's defaults is not
    evidence for the hierarchy, whatever `mandate-sim-04` gives, and the operator proposes to the
    author a tightening: the advantage clock joins the tuning grid of both arms, and the flat
    champion ranks flat variants under either clock.
  - If F is no better with lambda per decision, the reading above is wrong: D under the defaults
    stands as an exploration estimate, and the next cycles go after N2 and the fixed-pace family
    (H must beat the best rules, which it does not).
  - `mandate-sim-04` says whether the D of `mandate-sim-02` repeats on other seeds; it does not
    say why.
- **Not eligible.** `mandate-sim-05` and `-06` are sensitivities; no candidate can be frozen under
  them as the rules stand.
- **Reservations.** Estimate 10 USD each (reserved 20 USD each), three GPUs.

**As run** (2026-12-22, three pods with three RTX 4090 each).

- *Launches.* `mandate-sim-c04` found no usable pod (five pods rejected by the network check) and
  was closed as failed, 0.09 USD; the replication ran as `mandate-sim-c04b`. The first launches of
  `mandate-sim-c04b` and `mandate-sim-c06` also found no usable pod (the provider kept handing out
  one machine with a 0.2 to 0.5 MB/s network); the launcher was changed (placement recorded,
  rejected machines remembered, an unused reservation released) and both ran on their second
  launch, under the same reservations. Billed: `-c04b` 7.50 USD, `-c05` 6.88 USD, `-c06` 7.74 USD,
  rejected pods included.
- *Completeness.* `mandate-sim-c05` and `-c06` are complete (16 fits each, no failure).
  `mandate-sim-c04b` is **incomplete**: two training episodes of seed 8's pool had a leg scaled by
  the gross cap, for H and for F alike (the same market paths), so both fits of seed 8 are failed
  fits and the merge withholds the cycle's aggregate. Its four other seeds are reported below as
  survivor diagnostics, which is what they are.
- Small files: `results/hrl-search/runs/mandate-sim-c04/` (the failed launch's log), `-c04b/`,
  `-c05/`, `-c06/`; raw fits and evaluations: GitHub releases `hrl-search-mandate-sim-c04b`,
  `-c05`, `-c06`.

Development IS in bp, mean over the assessment seeds, final checkpoints:

| Cycle | Advantage clock | Initial pace | H | F | D = IS(F) - IS(H) | rate H / F |
|---|---|---|---:|---:|---:|---|
| `mandate-sim-02` | hourly | matched | 32.41 | 36.33 | +3.92 (SD 0.39, n = 5) | 0.0003 / 0.0001 |
| `mandate-sim-04` (survivors: seeds 5, 6, 7, 9) | hourly | matched | 32.55 | 37.10 | +4.55 (SD 0.22, n = 4) | 0.0003 / 0.0001 |
| `mandate-sim-03` | hourly | unmatched | 32.29 | 34.88 | +2.59 (SD 1.73, n = 5) | 0.0003 / 0.0003 |
| `mandate-sim-05` | per decision | matched | 31.86 | 32.25 | +0.38 (SD 0.23, n = 5; per seed 0.22, 0.27, 0.67, 0.16, 0.60) | 0.0003 / 0.0001 |
| `mandate-sim-06` | per decision | unmatched | 31.78 | 32.27 | +0.50 (SD 0.16, n = 5; per seed 0.27, 0.52, 0.62, 0.43, 0.65) | 0.0003 / 0.0001 |

TWAP 37.28, passive-first 30.60, best fixed-pace member 32.33, `MRE_dev` 3.73.

**Reading, by the rule fixed in the plan.**

- *The hourly clock handicaps the comparator.* Under matched pace, the default and the setting in
  which D reached the minimum relevant effect, F's mean development IS is 32.25 with lambda per
  decision and 36.33 with the hourly clock: lower by 4.08 bp, more than `MRE_dev`. (Under unmatched
  pace the difference is 2.61 bp, below `MRE_dev`: there F had drawn the faster rate with the
  hourly clock. Both pairs are reported; the plan did not say which one decides, and the matched
  pair is the one the question was about.) H changes by 0.55 bp and 0.51 bp.
- *So D under A3's defaults is not evidence for the hierarchy*, as the plan says, whatever the
  replication gives. The replication's survivors repeat it (+4.55 bp), which shows that the
  artefact is stable, not that it is an advantage.
- *With lambda per decision, D is +0.38 and +0.50 bp*: positive in each of the ten seeds, and
  about an eighth of the minimum relevant effect. Under that clock F's validation IS is still
  falling at 10M hours at its chosen rate (34.6 to 35.3 at 5M, 30.3 to 30.8 at 10M), so even this
  small difference may be a matter of budget.
- *No candidate.* H is above passive-first in every cycle (N2 fails by 1.2 to 1.9 bp).
- *The operator proposes to the author the tightening named in the plan:* the advantage clock
  joins the tuning grid of both arms, and the flat champion ranks flat variants under either clock.

**A defect of the confirmation rule, found on the way.** One pool in eleven (seed 8) had training
episodes in which the gross cap scaled a leg, for both arms. A3 makes such a fit a failed fit, and
a failed fit makes a confirmation attempt invalid. With 20 to 60 seeds an attempt would then be
invalid with high probability for a reason that has nothing to do with either arm. It does not
matter while there is no candidate; it must be settled before any freeze (for example: what a
gross-scaled training episode does to a fit is fixed in advance and is the same for both arms,
without voiding the attempt).

## The final round: cycles `mandate-sim-07` to `-10` (2026-12-22)

**Plan** (amendments A6 and A7). Committed before any of the four runs. After this round the search
stops (A7).

- **Common to the four.** Lambda per decision for both arms, the clock under which each arm did
  better in cycles `mandate-sim-02` to `-06` (A6 item 1: one clock for both, named here, until the
  joint grid exists). Matched initial pace, tuning seed 900, validation controls, the fixed-pace
  family: A3's defaults. Assessment seeds 0 to 4. The reference is `mandate-sim-05` (H 31.86, F
  32.25, D +0.38 bp).
- **`mandate-sim-07`, run `mandate-sim-c07`: training three times as long.**
  `shared.fit_hours = 30,000,000` (`experiments/xl/configs/mandate-sim-07.json`, `arms_config_sha`
  `17e269d6edcdcac6`), checkpoints at 6M, 15M and 30M hours. Question: at 10M hours F was still
  improving at its chosen rate; does the difference of `mandate-sim-05` shrink, hold or grow when
  both arms have the budget to settle? Estimate 24 USD (reserved 48 USD).
- **`mandate-sim-10`, run `mandate-sim-c10`: passive orders off.** `shared.passive = false`
  (`configs/mandate-sim-10.json`, `arms_config_sha` `a7de0b413d03c55e`): both arms send market
  orders only, so the pacing over hours is all there is to learn. It is also one of A3's
  attribution checks. The mandatory controls and the fixed-pace family are unchanged (their
  passive members still rest orders), so N2 and the family are not comparable here: this cycle is
  read on D and on TWAP, immediate and the hourly slice only. Estimate 10 USD (reserved 20 USD).
- **`mandate-sim-08`: a three-level hierarchy** (`h.cadences = [4, 1]`: a 4-hour level above the
  hourly level and the slice level; F matched in parameters), and **`mandate-sim-09`: regime
  inputs** (`shared.inputs = "eltra"`, XL-1's 64/24 encoder, for both arms). Each needs a matched
  pace calibration for its configuration and a CPU smoke run first; their `arms_config_sha` and
  reservations are added when those exist. Estimate 10 USD each.
- **The reading, fixed now, the same for each cycle.**
  - D below the minimum relevant effect (3.73 bp): no advantage of relevant size in that
    configuration. That is the expected outcome, and it is reported as such.
  - D at or above it with H below every mandatory control and the best fixed-pace member: the
    operator goes back to the author (A7); the first step would be a replication on other seeds.
  - D at or above it without that: not a candidate (the hierarchy beats a flat agent that the
    rules do not beat); reported.
  - Whatever D is, the cycle's F enters the flat champion's ranking if it is complete and eligible
    (A6 item 2).
- **What the round cannot show.** Anything confirmatory. Four more configurations on the same
  development set add four more chances of a large D by accident, which is why nothing is frozen
  without the author.

**`mandate-sim-10` as run** (2026-12-22, one pod with three RTX 4090 in `US-IL-1`, commit
`0f7be0d`, 2.65 hours, 7.95 GPU-h, 7.08 USD). Complete: 16 fits, no failure. Small files:
`results/hrl-search/runs/mandate-sim-c10/`; raw: release `hrl-search-mandate-sim-c10`.

- Development IS, final checkpoints, mean over five seeds: H 37.40 bp, F 38.02 bp, D = +0.62 bp
  (SD 0.42; per seed 0.49, 0.20, 0.86, 0.33, 1.23). Validation-selected checkpoints: H 37.36,
  D +0.66. Rates chosen: H 0.0003, F 0.0001.
- TWAP is 37.28 bp: with market orders only, neither learned arm is below TWAP, and both are far
  below immediate execution (44.89) and the hourly slice (41.33).
- **Reading, by the plan:** D is below the minimum relevant effect (3.73 bp): no advantage of
  relevant size with passive orders off. The sign is the same as with passive orders on (five
  seeds of five). As an attribution check of A3 item 6 it would fail, since D is below the
  minimum relevant effect.

## Cycle `mandate-prereq-08-09` (2026-12-22): prerequisites of the last two cycles of the final round

**Plan** (section 8.2, row 2, CPU part; amendments A6 and A7). Committed before any of its runs.

- **What is built.** The configurations of `mandate-sim-08` (`h.cadences = [4, 1]`,
  `h.upper_hidden = [64, 64]`) and `mandate-sim-09` (`shared.inputs = "eltra"`), both with
  `shared.lambda_clock = "decision"`, matched initial pace and every other default of A3; their
  matched-pace calibrations; amendment A6 item 2 in the runner's eligibility rule.
- **The calibration of a hierarchy with two upper levels, fixed now.** The committed search has
  three coordinates (hour-level offset, slice market, slice passive). With two upper levels the
  first coordinate is one offset common to both, as A5 did for its rungs. The scan, the pattern
  search, the bound, the streams, the seeds and the acceptance are unchanged. A configuration that
  does not pass is reported and its cycle stops here: nothing is adjusted to make it pass.
- **What runs, on CPU only** (nothing billed, no GPU, nothing trained beyond smoke scale):
  1. the `experiments/xl` test suite;
  2. `checks/hrl_pace_calibration.py` with the two configurations added, a script rather than a
     ledger run: `pace_calib` for the calibration, `pace_check` for its check. Untrained policies
     only. The four calibrations already committed are run again and must reproduce;
  3. one smoke run of `run_mandate.py` per configuration, end to end (ledger runs
     `mandate-prereq-08-smoke` and `mandate-prereq-09-smoke`): they check the code path; their
     numbers are not results;
  4. a rehearsal of how the encoder reaches a pod (ledger run `mandate-prereq-09-pod`): the
     commit's `git archive` unpacked elsewhere, the XL-1 directory copied into it with the
     launcher's rsync, `SOURCE_COMMIT` set, two shards, smoke scale. NOT A RESULT;
  5. CPU seconds of one PPO iteration of each arm at the full scale's shapes with 16 environments,
     median of 3, for the default configuration and the two new ones, one after the other on the
     same host (`mandate-prereq-bench-default`, `-08`, `-09`).
- **What is varied.** Nothing is compared: no trained arm is evaluated beyond smoke scale, and no
  outcome under `results/hrl-search/runs/` is read.
- **Reservation.** Estimate 0 USD (local CPU), closed with 0 GPU-hours.

**As run** (2026-12-22, commit `8f04301`, CPU, nothing billed): 6 ledger runs, 0 failed, 0 abandoned,
0 GPU-hours. Both calibrations passed on their first run. The review then asked for the check's
cells in the record, and the script ran a second time with equal numbers. Both smoke runs and the
rehearsal are complete, NOT A RESULT. The test suite at that commit: 278 passed, 22 skipped (they
need the real-data panel), 0 failed.

- `mandate-sim-08`: `arms_config_sha` `90e89db54700ca60`. `mandate-sim-09`: `arms_config_sha`
  `eece9ceaefff94cb`. Command lines, calibration residuals, costs and the review:
  `docs/decisions/XL.md`, 2026-12-22, final round.
- `8f04301` is the commit before the rebase onto `v2`, which brought only launcher changes; the same
  code is `5f6af24` on this branch.
- Added to the plan after the review: `checks/hrl_final_round.py` (what each level sees; upper
  decisions with nothing left to allot), a script rather than a ledger run, untrained policies only.
- The ledger rows of the two smoke runs name a temporary directory as their output. Their files,
  without the pickles, are in `results/hrl-search/cpu-smoke-prereq-{08,09}-2026-12-22/`; the
  rehearsal's are in `cpu-smoke-prereq-09-pod-2026-12-22/`, the benches' in
  `cpu-bench-prereq-{default,08,09}-2026-12-22/`.

## The final round, completed plan of `mandate-sim-08` and `-09` (2026-12-22)

**Plan.** Committed before either run; it completes "The final round" above with what the
prerequisites (cycle `mandate-prereq-08-09`) established. The reading is the one fixed there.

- **`mandate-sim-08`, run `mandate-sim-c08`: a three-level hierarchy.**
  `experiments/xl/configs/mandate-sim-08.json` (`h.cadences = [4, 1]`, `h.upper_hidden = [64, 64]`,
  lambda per decision), `arms_config_sha` `90e89db54700ca60`. H has 250,071 parameters and F
  250,637 (+0.23 %): F is wider than in `mandate-sim-05`, so this cycle's F is a new flat variant
  as well. Matched pace calibration passed. Seeds 0 to 4. Estimate 12 USD (reserved 24 USD).
- **`mandate-sim-09`, run `mandate-sim-c09`: regime inputs.**
  `experiments/xl/configs/mandate-sim-09.json` (`shared.inputs = "eltra"`, lambda per decision),
  `arms_config_sha` `eece9ceaefff94cb`, with XL-1's 64/24 encoder (seed 0, with volume features;
  the `xl1` archive of release `xl-2026-12-21`, checked against its `SHA256SUMS`, uploaded to the
  pod as `deps/xl1`). H has 84,718 parameters and F 84,341 (-0.45 %). Matched pace calibration
  passed. Seeds 0 to 4. Estimate 10 USD (reserved 20 USD).
- **Known before the runs, and to be kept in mind when reading them.**
  - In `-08` both upper levels start saturated, at the calibration's bound, as the single upper
    level does in every matched configuration. A null would be weak evidence against a
    three-level hierarchy.
  - In `-08`, with lambda per decision, the 4-hour level has the longest credit horizon of all (a
    cost 24 hours away keeps a trace weight of 0.735, against 0.292 at the hourly level): a
    difference in its favour would need the sensitivities of A6 item 3 before it meant anything.
  - In `-09` the encoder's 8 outputs per asset replace M1's 50 features for both arms, and both
    arms are smaller than in `mandate-sim-05`. The cycle compares H and F with those inputs; it
    is not a clean test of "regime information helps", since two things change at once.

**`mandate-sim-08` as run** (2026-12-22, one pod with three RTX 4090 in `US-IL-1`, commit
`2c214a2`, 2.91 hours, 8.73 GPU-h, 7.77 USD). Complete: 16 fits, no failure. Small files:
`results/hrl-search/runs/mandate-sim-c08/`; raw: release `hrl-search-mandate-sim-c08`.

- Development IS, final checkpoints (the validation-selected ones are the same), mean over five
  seeds: H 31.87 bp, F 31.93 bp, D = +0.06 bp (SD 0.09; per seed -0.05, 0.09, 0.17, -0.02, 0.09).
  Rates chosen: H 0.0003, F 0.0001.
- **Reading, by the plan:** D is below the minimum relevant effect (3.73 bp): no advantage of
  relevant size for the three-level hierarchy. The caveat written before the run applies: both
  upper levels start saturated, so this is weak evidence against three levels as such.
- **The wider flat agent is the better one.** This cycle's F has 250,637 parameters (hidden 118)
  against 141,454 in `mandate-sim-05`, and reaches 31.93 bp against 32.25 bp there; H is at 31.87
  against 31.86. The +0.38 bp of `mandate-sim-05` is therefore within what a wider flat network
  recovers. Under A6 item 2 this F is complete and eligible, and it is now the flat champion
  (31.93 bp).

**`mandate-sim-09` as run** (2026-12-22, one pod with three RTX 4090 in `US-IL-1`, commit
`5703bc2`, 2.72 hours, 8.17 GPU-h, 7.27 USD; its first launch found no pod with three RTX 4090 on
offer and released the reservation before anything started). Complete: 16 fits, no failure. Small
files: `results/hrl-search/runs/mandate-sim-c09/`; raw: release `hrl-search-mandate-sim-c09`.

- Development IS, final checkpoints (the validation-selected ones are the same), mean over five
  seeds: H 31.94 bp, F 32.01 bp, D = +0.06 bp (SD 0.34; per seed -0.45, 0.28, 0.45, 0.02, 0.01).
  With doubled costs D = -0.32 bp. Rates chosen: H 0.0003, F 0.0003.
- **Reading, by the plan:** D is below the minimum relevant effect (3.73 bp): no advantage of
  relevant size with the encoder's regime outputs as inputs. Neither arm is better than with M1's
  50 features (`mandate-sim-05`: H 31.86, F 32.25), with networks about 40 % smaller; as the plan
  says, inputs and sizes changed together, so this does not isolate what the regime information
  is worth.
- This cycle's F (84,341 parameters, 32.01 bp) is complete and eligible; the flat champion stays
  the F of `mandate-sim-08` (31.93 bp).

**`mandate-sim-07` as run** (2026-12-22, one pod with three RTX 4090 in `EUR-IS-2`, commit
`e763698`, 7.75 hours, 23.24 GPU-h, 20.68 USD; its first launch found no pod with three RTX 4090 on
offer and was stopped before any pod was deployed). Complete: 16 fits of 30M simulated hours, no
failure. Small files: `results/hrl-search/runs/mandate-sim-c07/`; raw: release
`hrl-search-mandate-sim-c07`.

- Development IS, mean over five seeds:
  - final checkpoints (30M hours, the rule of A3 item 3 for a frozen candidate): H 31.80 bp,
    F 32.18 bp, D = +0.38 bp (SD 0.60; per seed 1.28, -0.13, 0.72, 0.05, -0.02);
  - validation-selected checkpoints: H 31.75 bp, F 31.83 bp, D = +0.08 bp (SD 0.15; per seed
    0.17, 0.01, 0.30, -0.06, -0.02).
  Rates chosen: H 0.0003, F 0.0001.
- **The budget of 10M hours was the binding one for F, not for the comparison.** On validation F
  goes from about 33 bp at 6M hours to about 30.1 bp at 15M, and then stops improving or gets worse
  (seed 0: 30.12 at 15M, 31.10 at 30M); H is at about 30.4 bp at 6M and 30.0 bp from 15M on. H
  learns faster; given the budget, F arrives at the same level.
- **Reading, by the plan:** D is below the minimum relevant effect (3.73 bp) at either checkpoint:
  no advantage of relevant size with three times the training. Where the plan asked whether the
  difference of `mandate-sim-05` (+0.38 bp at 10M hours) shrinks, holds or grows: at the
  validation-selected checkpoints it shrinks to +0.08 bp; at the final checkpoints it is +0.38 bp
  again, with two seeds of five negative, and it comes from F drifting after 15M hours on two
  seeds, mostly through timing (N5 fails there), not from H improving.

**The final round as a whole** (A7). Four cycles, all complete, 42.80 USD:

| Cycle | What was varied | H | F | D, final checkpoints (bp) |
|---|---|---:|---:|---:|
| `mandate-sim-07` | 30M hours per fit | 31.80 | 32.18 | +0.38 (SD 0.60); +0.08 at the validation-selected checkpoints |
| `mandate-sim-08` | three levels | 31.87 | 31.93 | +0.06 (SD 0.09) |
| `mandate-sim-09` | regime inputs | 31.94 | 32.01 | +0.06 (SD 0.34) |
| `mandate-sim-10` | passive orders off | 37.40 | 38.02 | +0.62 (SD 0.42) |

No cycle reached the minimum relevant effect (3.73 bp), and in no cycle is H below passive-first
(30.60 bp). By A7 the search stops here: no further cycle is planned or reserved, no candidate was
frozen, and no confirmation attempt was made.

## Cycle `xl`, local CPU run `xl3c-cpu-2026-12-21`: XL-3 (c), simulator-trained policies on the replay

**Plan** (`docs/protocol-xl.md`, XL-3 (c), and its amendments of 2026-12-21: deferred until the
date cut at the disk read existed, `docs/hrl-search.md` A1). Committed before the run. Part of
cycle `xl`: it completes the campaign `xl-2026-12-21` and trains nothing.

- **What runs.** `run_xl.py --experiment xl3c --scale full`, a standalone entry added for this run
  (XL-3 (c) alone), in a new directory `results/xl/xl3c-2026-12-21/`, with `--deps` the
  campaign's XL-1, XL-2 and XL-3 directories rebuilt from the release `xl-2026-12-21` (archives
  checked against `results/xl/xl-2026-12-21/raw-SHA256SUMS`; the campaign's files are only read).
  CPU of host s01, nothing billed. `HRL_DEV_ONLY=1`, `HRL_DATA_DIR` = the development-only copy of
  the panel built on this host with `envs_real/dev_copy.py` and checked with `--verify` (rows
  before 2026-07-01 only, 159 columns).
- **Policies.** XL-2's fits (those XL-3 (a) evaluates): `hrl2` with ELTRA 64/24, 128/72, 256/168
  and `hrl2_no_eltra`, 5 seeds each; `hrl2_filter` is not replayed (its regime input is the
  simulator's model-based filter, undefined on real data; `docs/decisions/XL.md`). XL-3 (b)'s
  stress-trained `hrl2_stress@h64T24` and `hrl2_no_eltra_stress`, 5 seeds each. 30 policies in all,
  with the simulator's normaliser and ELTRA (XL-1, seed 0), as the campaign used them. Non-RL
  baselines: `equal_weight`, `buy_and_hold`, `cash` and the v1 rules.
- **Episodes.** 54 non-overlapping 720-hour episodes, six tiling each of the nine folds' `test`
  blocks (2022-01-01 to 2026-07-01; `xl.real.eval_starts`, validated by `make_market`). Slot view of
  preset m (20 slots by point-in-time rank), hourly cadence, item B's cost model (`envs_real`:
  VWAP fills, 1 % participation, square-root impact, item B's fees and spreads). Units: seed x
  fold (6 episodes each).
- **What is varied.** Nothing.
- **What it can show.** How these simulator-trained policies and the rules behave on the replay
  (net return, drawdown, CVaR, turnover, gross exposure, shortfall), and the transfer gap, real
  minus simulated base condition, per arm, as a descriptive number.
- **What it cannot show.** Anything confirmatory. The test blocks are development data that the
  edge search and earlier replays have used. No policy was fitted on real data. The folds are
  consecutive half-years of one market path, not independent draws, so intervals over seed x fold
  units are descriptive only. Nothing of 2026-H2 is read.
- **Reservation.** Estimate 0 USD (local CPU), run `xl3c-cpu-2026-12-21`, opened before the run and
  closed after it with 0 GPU-hours.

**As run** (2026-12-21, commit `57b1cdd`, CPU of s01, 15.7 minutes, nothing billed): 1 run, 0
failed. 30 policies (6 labels x 5 seeds) and 8 rules on the 54 episodes, no non-finite episode.
Ledger rows `958a3d66` (reservation) and `2e995360` (closed, 0 GPU-h). Outcomes, exploratory:
`docs/xl-results.md`, Section 4 (c).

## Cycle `mandate-real-build` (2026-12-21): building the mandate task on the replay

**Plan** (section 8.2, row 2, CPU part; section 8.3, items 5 and 6 on the replay). Committed
before any of its runs.

- **What is built.** The replay's mandate task of section 4.3 (`experiments/xl/xl/mtask_real.py`:
  the tape on the replay's columns, the execution account, settlement, metaorder impact frozen at
  arrival, the exclusion rule, compulsory exits, shortfall and its cost/timing parts), the arms H
  and F of section 4.4 on the replay (`xl/marms.py`, unchanged in behaviour for the simulator), the
  three replay controls, and the walk-forward campaign `experiments/xl/run_mandate_real.py`.
- **What runs, on CPU only** (nothing billed, no GPU), on the development-only copy of the panel
  with `HRL_DEV_ONLY=1`:
  1. a smoke run of the campaign script end to end on fold 8 (2 environments, 2 PPO iterations
     per fit, 2 validation and 2 test episodes, seeds 0 and 1, the three-rate check): it checks
     the code path; its numbers are not results;
  2. the non-RL controls (TWAP to the deadline, immediate, hourly slice) on the nine folds' test
     blocks at full scale (every weekly episode tiling each block, 25 or 26 per fold), with the
     doubled-cost check and the equal-weight tape: their IS with the cost and timing parts, the
     fee-exclusive TWAP IS, `MRE_dev` for the replay, the share of parents excluded by market data
     and the unfilled fraction before settlement;
  3. CPU throughput of one PPO iteration of H and F on fold 8's training block at the full
     scale's shapes, for the GPU estimate of one real-data cycle (section 8.2, row 4).
- **What is varied.** Nothing: H and F have the programme's defaults (`xl/marms.py`), and no
  learned arm is trained beyond smoke scale.
- **What it can show.** That the code runs on the replay, and what the fixed rules cost on the
  development folds' test blocks under item B's assumed costs (fixed rules, not arms). It cannot
  show anything about H against F.

**As run** (2026-12-21, CPU, nothing billed): 7 runs, 0 failed, 0 abandoned, 0 GPU-hours. The
three planned runs at the first code (`mandate-real-build-smoke`, `-controls`, `-bench`), and,
after the adversarial review changed the code, the controls once more after its first cycle
(`-controls-r2`) and all three at the final code (`-controls-r3`, `-smoke-r2`, `-bench-r2`).
Nothing else was varied; the controls' IS agree to the third decimal across the three code
versions. Outcomes: `docs/decisions/XL.md` (2026-12-21, the replay) and
`results/hrl-search/cpu-real-*-2026-12-21/`.

**As run** (2026-12-21, commit `e22f438`, one pod with three RTX 4090, 2.72 hours of pod, 8.15
GPU-h, 7.26 USD): 1 run, 0 failed; 14 fits and 10 evaluations, every unit complete, no non-finite
or gross-capped episode recorded. Small files: `results/hrl-search/runs/mandate-sim-c01/`; raw fits
and evaluations: GitHub release `hrl-search-mandate-sim-c01` (checksum in `raw-SHA256SUMS`).

**Status of its numbers: diagnostics only.** The adversarial review requested in this plan
(`docs/hrl-search-review-impl-3.md`, merged while the cycle ran, written without its outputs) found
defects in the code this cycle ran on: the arms start from different execution paces, the advantage
trace gives H's upper level a longer credit horizon, validation has no controls, and the merge does
not verify all the evidence it certifies. By this plan's own rule the cycle's numbers choose no
design, and its spread over seeds is not used for power. They are listed here because every cycle
is disclosed:

- Development IS, mean over five seeds: H 31.92 bp, F 31.91 bp; D = -0.01 bp (per seed +0.38,
  -0.03, -0.23, +0.22, -0.38). TWAP 37.28, passive-first 30.60 (`MRE_dev` 3.73 bp).
- Both arms end below TWAP and above passive-first. Their validation IS falls from about 41 (F's
  initial policy) to about 30 to 31 at 10M hours.
- Rates selected on seed 0: H 0.001, F 0.0003.
- The branch rule of this plan ("if both beat TWAP on validation, vary H's design") is not applied:
  the review found it has no validation control. The next cycle is planned on the corrected code.

## Infrastructure runs (2026-12-21): the launcher's own tests

Not a cycle: these pods ran no experiment code. They are entered in the ledger by hand because
they were billed against the programme's 1,000 USD.

- `launcher-test`: one RTX 4090 pod for 12 minutes, to check `tools/runpod_job.py` (detached
  start, periodic sync, the pod removing itself at its watchdog delay).
- `launcher-deadline-test`: two RTX 4090 pods, to check a deadline that needs no ssh. The
  provider's `terminateAfter` field was accepted but not enforced (the pod was still there 8
  minutes after it, and the test terminated it). A timer in the container's start command removed
  the second pod on time. The launcher uses the second mechanism.
