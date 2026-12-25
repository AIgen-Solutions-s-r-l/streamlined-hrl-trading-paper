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
| E0, GPU smoke cycle (two updates per arm, test streams, no outcome read) | passed on its third run |
| Freeze, with the author's sign-off | done, after E0 and before E1a |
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
  about 15 bp (15.78 bp on 2,048 design episodes). This is about these trained configurations on this task.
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

**A slip in the frozen protocol.** Section 10 calls the E0 run that passed "reservation `c9f351cd` of the third plan". By the ledger
`c9f351cd` is the second run, which failed; the one that passed is `b1164d38`. The rates and the costs that the protocol gives are those of
the right runs. The protocol is frozen and is not edited; the slip is recorded here.

## Files

| What | Where |
|---|---|
| Report, analysis, per-seed file, selection, disclosures, ledger, freeze, plans, rates | `results/exec-study/` |
| Manifests, logs and checksums of E0 and E1a | `results/exec-study/runs/` |
| Raw files: E0's three runs; E1a's fits, checkpoints, validation evaluations and logs | GitHub release [`exec-study-2026-12-25`](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/releases/tag/exec-study-2026-12-25), three files with their `SHA256SUMS`. Its licence is not decided (`release-checklist.md`) |
| How to run the study | `exec-study-runbook.md`, `exec-study-plan.md` |
