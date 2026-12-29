# Execution study: the record as it ended (2026-12-25)

Part of issues #95 and #1. Protocol: [`exec-study-protocol.md`](exec-study-protocol.md), frozen on 2026-12-25 with the author's
sign-off (pull request #119). In the paper: Section 13. The numbers here and there are checked by `checks/exec_paper.py`; the analysis
is recomputed by `checks/exec_results.py`.

**Verdict of the decision table (protocol, Section 9): uninformative (futility).** The study stopped at the futility check of Section
4.2, after the first tuning job. No confirmation was opened: there is no estimate of D and no test.

> In the tuning, neither agent gained 25 % of what a simple rule that uses the signal gains. The study stopped there, and it cannot tell
> the recipes apart.

**What may not be said:** anything about D, in any environment.

## The question

With the same parent orders, information and budget, does a two-level agent execute better than a flat one, and does that depend on
whether there is something slow to decide? It is the question that the external review of 2026-12-24 (pull request #93, its section 7)
proposed for the paper. The study is new: the HRL search (`hrl-search-results.md`) is closed, and its outcomes are not evidence here.

## What ran, and what did not

| Step | State |
|---|---|
| E0, GPU smoke cycle (smoke runs of two updates; speed measurements of four updates per arm; test streams, no outcome read) | passed on its third run |
| Freeze, with the author's sign-off, recorded in a comment | done, after E0 and before E1a |
| E1a, tuning of H and F on the positive control: 9 grid points, 2 seeds, 36 fits | done, no fit diverged |
| Futility check | **stop** |
| E2 (tuning on the default market), E1b (tuning of two attribution arms) | not run |
| C1 to C4 (confirmation and attribution) | never opened; the ledger has no opening row, and the code derives no confirmation key without one |

E0's two failures, both before any fit of the study: the first run stopped on a program that the GPU compiler refused, the second in E0's
own script, which kept its test ledger where the study's guard forbids it. Causes and repairs: `decisions/XL.md`, 2026-12-25.

## The futility check

Validation set of the positive control, 256 episodes; implementation shortfall in bp of arrival notional, lower is better. The value of
an agent is the mean of its two tuning seeds at the grid point selected for it. For both that is a learning rate of 3e-4 and a horizon of
19.5 h, which is the edge of the grid.

| | Shortfall | Gain over the passive rule |
|---|---:|---:|
| hand-written rule | 53.47 | +15.20 |
| passive rule | 68.68 | 0 |
| bar, 25 % of the hand-written rule's gain | – | +3.80 |
| hierarchy H, selected point | 70.00 | -1.32 |
| flat agent F, selected point | 69.96 | -1.29 |

**The last two rows are not a comparison of the agents.** Each was compared with the bar, and that is all they are for: two seeds, on the
validation set that also selected the points. The protocol forbids any statement about D for this outcome. The values of all 36 fits
are in `results/exec-study/report.md`, under the same warning. None of them is below the passive rule.

## What it shows and what it leaves open

- **Shown:** with this recipe and budget (PPO, the common moderate start, nine grid points, two seeds, 10M simulated hours per fit) neither agent's selected
  configuration had a lower shortfall on the validation set than a rule that ignores the signal, where a hand-written rule that uses it saves
  about 15 bp (15.78 bp on 2,048 design episodes, a design value: rectification 3 below). This is about these trained configurations on this task.
- **Not shown:** that the agents ignored the signal. The measurement for that, the change in their shortfall when the signal
  is replaced by an uninformative one, belonged to the confirmation.
- **Open:** the review's question. Neither that one agent executes better nor that they are alike.
- **Not known:** the reason. The paper names three hypotheses and tests none: the training budget, the starting pace, the edge of
  the grid.

## Cost

| Reservation | Job | Status | Fits | GPU-hours | USD |
|---|---|---|---:|---:|---:|
| `9d76bd13` | E0 | failed | 0 | 0.16 | 0.143 |
| `c9f351cd` | E0 | failed | 0 | 0.14 | 0.128 |
| `b1164d38` | E0 | ok | 0 | 0.28 | 0.250 |
| `b7f0763d` | E1a | ok | 36 | 16.20 | 14.418 |
| **total** | | | **36** | **16.79** | **14.939** |

The cap was 150 USD. No reservation is open. Source: `results/exec-study/ledger.jsonl`.

## Rectifications to the frozen protocol

The protocol is frozen and is not edited. What is wrong in it is recorded here. None of it changes a rule, a number used by the study or the verdict.

**1. The reservation of E0 (recorded on 2026-12-25).** Section 10 calls the E0 run that passed "reservation `c9f351cd` of the third plan". By the ledger
`c9f351cd` is the second run, which failed; the one that passed is `b1164d38`. The rates and the costs that the protocol gives are those of
the right runs.

**2. What had been trained before the freeze (2026-12-26, second independent review, N1).** The status paragraph and Sections 12 and 13 say that no arm had been
trained beyond the two updates per arm of E0's smoke runs. That is wrong, and the error is the operator's. E0 also measured the training speed:
`run_exec.py --stage bench` makes `bench_reps + 1` = 4 consecutive updates of 128 episodes for each of four arms (H, F, H-fixed, F-belief), keeping
parameters and optimiser state from one to the next. The median that gives the rate leaves out the first. E0 ran three times and each run made this measurement from
a fresh start (`reps` 3 in the three `bench.json`: the last one is in `results/exec-study/runs/exec-E0/`, all three are in the release). It then evaluates the
last block of episodes twice, for the time. All of it used the `smoke` stream under the test root. The code drops the outcomes of
the updates and of the evaluations, and writes times, memory, rates and the run's metadata. The correct sentence is: before the freeze the arms had been trained only in smoke runs of two updates and in
speed measurements of four, on test streams, and by the operator's record no shortfall of a trained arm had been read. The first fit of the study is E1a's, after the freeze.

*The sign-off.* It is the author's answer in the working session, recorded by the operator, through the author's GitHub account, in a
[comment on pull request #119](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/pull/119#issuecomment-8070762873) before the merge. It is not
the approving review that the runbook asked for: GitHub does not let the account that opened a pull request approve it. The runbook now says so.

**3. The design episodes (2026-12-26, second independent review, N10).** Section 2.1 says that the gains were measured on 2,048 episodes of `design_b` "that served no
choice". They leave out the 256 episodes of the scan that fixed the noise and the surcharge, but they did inform the design. The first draft (`04f7a39`) measured on episodes 0 to 2047
and gave the 38 % that the best memoryless rule reached there (6.05 of 15.75 bp) as a reason for the 50 % bar of the assay. The present numbers (episodes 256 to 2303; 37 %,
5.82 of 15.78 bp) share 1,792 episodes with those. So 15.78 bp is a design value, not an independent check of the bar. The record does not show which number decided the bar.
The 25 % share of the futility check was in the first draft already, and the episodes of E1a are others.

## Files

| What | Where |
|---|---|
| Report, analysis, per-seed file, selection, disclosures, ledger, freeze, plans, rates | `results/exec-study/` |
| Manifests, logs and checksums of E0 and E1a | `results/exec-study/runs/` |
| Raw files: E0's three runs; E1a's fits, checkpoints, validation evaluations and logs | GitHub release [`exec-study-2026-12-25`](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/releases/tag/exec-study-2026-12-25), three files with their `SHA256SUMS`. Licence: CC BY 4.0 (the author's decision of 2026-12-29, `decisions.md`) |
| How to run the study | `exec-study-runbook.md`, `exec-study-plan.md` |
