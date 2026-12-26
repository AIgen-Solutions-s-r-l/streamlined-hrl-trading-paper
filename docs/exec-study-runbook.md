# Execution study: operator's runbook

The exact commands, in order, for [`docs/exec-study-protocol.md`](exec-study-protocol.md). The protocol wins where the
two differ. What each stage does and writes: `experiments/xl/run_exec.py --help` and
[`docs/exec-study-plan.md`](exec-study-plan.md).

**Two rules.** Nothing here is chosen by the operator: where a step can end in more than one way, the runbook says
what follows. And nobody opens `raw/`, `smoke/`, `selection.json` or `per_seed.json` by hand before the step that says
so; the commands print no outcome.

## 0. Once per session

On the host that holds the provider's key (`~/.config/runpod/env`) and the claims of reservations
(`~/.local/state/hrl-search/claims`), and always the same one, in bash. Needs `git`, `gh`, `uv`, `rsync`, `python3`.

```bash
cd <a full clone of the repository, used for nothing else>
git fetch -q origin && git switch -q --detach origin/v2 && source experiments/xl/tools/exec_ops.sh
sync_v2 && (cd experiments/xl && uv sync -q)
```

The commands below are functions of [`exec_ops.sh`](../experiments/xl/tools/exec_ops.sh); each is a few lines over the study's tools.

| Command | What it does |
|---|---|
| `sync_v2` | checks out `origin/v2`; refuses if something is not shipped |
| `ship BRANCH TITLE` | a pull request with what changed under `results/exec-study/` |
| `reserve JOB` | `exec_budget.py reserve` from the current plan |
| `launch JOB` | `hrl_ledger.py launch-check`, then `runpod_job.py` with the reservation's GPUs and minutes. Blocks until the pod is gone |
| `close_job JOB` | `run_exec.py --stage status`, `hrl_ledger.py close` with the billed cost of every pod, a copy of the small files |
| `budget CHECK` | `exec_budget.py plan`: the next plan, `plan-<n>-<check>.json`, after the current one |
| `choose JOB` | `run_exec.py --stage select`, and prints whether the study stops |
| `give_up JOB` | `run_exec.py --stage abandon` |
| `analyse` | the analysis, the report, `checks/exec_results.py` |

**Every `ship` is followed by the merge of its pull request and by `sync_v2`** before the next command. The tools refuse the
next step otherwise: a reservation needs a ledger equal to `origin/v2`'s, a pod its reservation merged. If a command
fails, nothing after it on its line is run (`&&`), and its message says why; what follows is in sections 5 and 6.

`launch` runs this, from the repository root. `<R>`, `<G>` and `<M>` are the reservation's row, GPUs and minutes, `<P>` the
current plan, `<stage>` is `tune` or `confirm`:

```bash
python3 tools/runpod_job.py --programme exec-study --name exec-<JOB> --ref origin/v2 --bundle --reservation <R> \
  --gpu-type "NVIDIA GeForce RTX 4090" --gpu-count <G> --disk-gb 80 --max-minutes <M> \
  --out ~/runpod/exec-<JOB>-<R, 8 characters> --fetch results/exec-study/runs/exec-<JOB> \
  --cmd "export LAUNCH_ID=<JOB>-<R, 8 characters> && bash experiments/xl/tools/run_shards.sh <G> results/exec-study/runs/exec-<JOB> run_exec.py --stage <stage> --job <JOB> --plan ../../results/exec-study/<P> --reservation <R>"
# a job with an earlier run also gets: --upload <its last directory>:results/exec-study/runs/exec-<JOB>, and --dead-launch <its LAUNCH_ID>
```

What to copy back is done by the launcher (`--fetch`), every 15 minutes and at the end. `results/.gitignore` keeps `raw/` out of
git. `raw/` is needed by `choose` and by the merge, and it is the evidence of the study: keep `~/runpod/exec-*` until the
release that publishes it.

**Expected cost and duration**, at the planning rate (0.450 USD and 0.506 GPU-hours per fit, 0.89 USD per GPU-hour). The
time limit is the plan's `max_minutes`, printed by `reserve` and used by `launch`; the numbers here are the first plan's.

| Job | Fits | Pod | Disk | Expected time | Expected cost | Reservation | Time limit |
|---|---:|---|---:|---:|---:|---:|---:|
| E0 | - | 1 x RTX 4090 | 80 GB | at most 4.5 h | at most 4.0 USD | 5.0 USD | 267 min |
| E1a, E2, E1b, each | 36 | 3 x RTX 4090 | 80 GB | 6.1 h | 16.2 USD | 20.3 USD | 385 min |
| C1, C2, C3, each | 40 | 3 x RTX 4090 | 80 GB | 6.7 h | 18.0 USD | 22.5 USD | 435 min |
| C4 | 30 | 3 x RTX 4090 | 80 GB | 5.1 h | 13.5 USD | 16.9 USD | 309 min |

A remainder of one or two fits gets as many GPUs.

## 1. E0: rates and smoke on one GPU

Its reservation is in the ledger already, made from the first plan (`exec_budget.py plan --check initial` on an empty
ledger: same inputs, same digest; the pod makes that file again and the runner compares the digest).

```bash
sync_v2 && launch E0
close_job E0                       # after `launch` has returned, with any status
```

`launch E0` sends the pod `tools/exec_e0.py`, on one GPU, for at most 267 minutes. It runs `draft`, `bench` (every tuned arm
at 128 environments), then with `--smoke` a `tune` of E1a, `open` on a test ledger, C1 to C4 and `merge`; E1a and C1 get SIGKILL after a
checkpoint and are resumed. It ends with `E0: all checks pass` and exit status 0. E0 does not need `--bundle`: with it the
confirmation's checkout is tried before the confirmation needs it.

- **`close_job` prints `"status": "ok"`:** section 2.
- **`"status": "failed"`** (a check failed, or the pod ended early): E0 is not done. `ship exec-e0-failed "Execution study: E0 failed"`,
  repair the cause in a pull request of its own, `sync_v2`, then once more:
  `budget initial && reserve E0 && ship exec-e0-reserve "Execution study: reserve E0 again"`, `launch E0`, `close_job E0`.

## 2. The budget with the measured rates

```bash
budget after-E0; ship exec-e0-close "Execution study: E0 closed, rates and plan"
```

The rates are used as `bench` wrote them, at 0.89 USD per GPU-hour, whatever the pod's price was (protocol, section
10). The cuts are final. If `budget` says that C1 and C2 cannot be paid, `ship` all the same, then section 6.

## 3. The freeze pull request

It changes no code: a defect found by E0 is repaired before it, and E0 is then run again. From `sync_v2`:

```bash
cd $REPO && git switch -c exec-study-freeze && P=$(current_plan) && echo $P            # plan-<n>-after-E0.json
# 1. the author's answers to Section 13 of the protocol, or "default", written into that section; the rates of E0 and
#    the cuts of $P written into Section 10. Then the status line, the last change to this file:
sed -i "s/^\*\*Status: DRAFT of 2026-12-25\. NOT FROZEN\.\*\*/**Status: FROZEN on $(date +%F).**/" docs/exec-study-protocol.md
grep -c '^\*\*Status: FROZEN' docs/exec-study-protocol.md                                  # 1
# 2. freeze.json: exec_freeze.build(exec_pace.freeze_start(), the plan's digest, rate and cuts, status="frozen"),
#    with the digests of the protocol and of the code as they are now
cd experiments/xl && uv run python run_exec.py --stage freeze --plan ../../$S/$P
uv run python -c 'from xl import exec_freeze as F; f = F.load("../../results/exec-study/freeze.json"); print(f["status"], f["start"]["applies"], f["plan"])'
# 3. the evidence, run again on the frozen files
uv run python ../../checks/exec_reference_rules.py && git diff --exit-code ../../checks/exec_reference_rules.out
uv run python ../../checks/exec_rehearsal.py > ../../checks/exec_rehearsal.out; tail -n 1 ../../checks/exec_rehearsal.out     # all checks pass
for f in tests/test_exec_*.py; do uv run pytest -q $f || echo "FAILED $f"; done
```

What the pull request must contain, by Section 12 of the protocol:

| Item | Where it is |
|---|---|
| 1. the author's answers, or the defaults | Section 13 of the protocol. An answer that is not the default changes `xl/exec_freeze.py` too: that is code, so it goes in a pull request before this one, and `budget after-E0` is then run again |
| 2. code, tests, digests | on `v2`; `code_sha256`, `protocol_sha256` in `freeze.json`; the test results in the description |
| 3. pace calibrations | `xl/exec_pace_common.json`, `xl/exec_pace.json`, `checks/exec_pace_calibration.out`; `start` in `freeze.json` |
| 4. fixed rules reproduced | `checks/exec_reference_rules.out`, unchanged by the run above |
| 5. E0's rates and the plan | `rates.json`, the `after-E0` plan, `runs/exec-E0/` (merged in section 2); `plan` in `freeze.json` |
| 6. rehearsal | `checks/exec_rehearsal.out` |
| 7. constants | `freeze.json` |

Commit the protocol, `freeze.json` and the two outputs, push, open the pull request. **The author signs it off. It is merged only then.**
GitHub does not let the account that opened a pull request approve it, and the operator works through the author's account, so there can be no
approving review. The operator asks the author in the working session and records the question, the answer in the author's words and the time in a
comment on the pull request, before the merge. This is what was done for #119 (corrected on 2026-12-26; this page asked for an approving review). From the merge on, the protocol and every file of the code digest
(`exec_streams.CODE`, `CODE_FILES`) stay as they are; a change is an amendment (Section 11).

## 4. The cycles

Merge and `sync_v2` after every `ship`. `launch` blocks for hours: use `tmux`. If the launcher itself dies while the pod
runs, the same `runpod_job.py` command with `--attach` goes on polling the pod.

**Tuning.**

```bash
reserve E1a && ship exec-e1a-reserve "Execution study: reserve E1a"
launch E1a
close_job E1a && choose E1a
ship exec-e1a-close "Execution study: E1a closed, selection and futility check"          # "stop: None": go on. Else section 6

reserve E2 && ship exec-e2-reserve "Execution study: reserve E2"
launch E2
close_job E2 && choose E2
budget after-E2; ship exec-e2-close "Execution study: E2 closed, selection, plan"

reserve E1b && ship exec-e1b-reserve "Execution study: reserve E1b"
launch E1b
close_job E1b && choose E1b
budget before-opening; ship exec-e1b-close "Execution study: E1b closed, selection, plan before the opening"
```

- **After every `launch`** read its last lines. Anything but `job finished: exit 0`: section 5. `close_job` prints `fits left:`;
  the lines after it are for a job with none left. `choose` refuses any other.
- **A job that the plan has cut** is left out: `reserve` says so. Its check is made all the same: without E2, `budget
  after-E2` right after E1a's pull request is merged; without E1b, `budget before-opening` right after the `after-E2` one.
- If a `budget` says that C1 and C2 cannot be paid: `ship`, then section 6.

**The opening.** Once.

```bash
(cd $REPO/experiments/xl && uv run python run_exec.py --stage open --plan ../../$S/$(current_plan) --open-the-confirmation)
ship exec-open "Execution study: the confirmation is opened"
```

**Confirmation**, for J = C1, C2, C3, C4 in this order, one at a time, without those that the opening row does not list
under `jobs`:

```bash
budget after-opening && reserve $J && ship exec-$J-reserve "Execution study: reserve $J"
launch $J
close_job $J && ship exec-$J-close "Execution study: $J closed"          # "fits left: 0": the next J. Else the same lines again, same J
```

After the opening `budget` always ends with status 0: only `reserve` can refuse. If it ends with "admission refused", the
job is given up, now, and the next one is tried:

```bash
give_up $J && ship exec-$J-abandon "Execution study: $J given up for lack of budget"
```

**The merge and the analysis**, once every opened job is done or given up:

```bash
(cd $REPO/experiments/xl && uv run python run_exec.py --stage merge --runs $(confirmation_runs)) &&
analyse                                                      # ends with "analysis.json agrees"
ship exec-study-results "Execution study: merge, analysis, report"
```

It is shipped whatever it says, and before anybody looks for a defect in it: section 7 starts from the numbers as they were
published. Then publish `~/runpod/exec-*` as a GitHub release and add `checks/exec_results.py` to `checks/run_all.sh`.

## 5. A job that ran out or lost its pod

`launch` ends without `job finished: exit 0`. There is one way on for each case:

- **The command never started** (`reservation ... released`): `launch` again, the same reservation, until a pod starts;
  `close_job` refuses. A lack of pods is no reason to give a job up. The rejected pods are billed when the job is closed.
- **It started.** `close_job` counts the fits that are whole. The rest runs under a new reservation, from the
  checkpoints, on the same kind of GPU; `launch` finds the earlier files itself. For C1 to C4 these are the same three lines of
  section 4 again. For a tuning job:

  ```bash
  close_job E1a                                            # unless the line of section 4 has done it: it closes once
  budget after-E0; ship exec-e1a-ran-out "Execution study: E1a ran out, plan for the rest"     # the check made last
  reserve E1a && ship exec-e1a-reserve-2 "Execution study: reserve the rest of E1a"
  launch E1a
  close_job E1a && choose E1a                                                                # then on with section 4
  ```

  The check made last is `after-E0` for E1a and E2, `after-E2` for E1b. If it cuts the job, or after the opening the cap
  refuses it, section 4 says what follows. The finished fits of a cut job stay unused.
- **`status` stops at a file that was cut in the middle of a copy:** delete that one `fit_*.pkl` or `ckpt_*.pkl` from the launcher's
  directory and run `close_job` again; the fit runs again. No file is deleted for another reason.

## 6. The study stops before the opening

| Why | What follows |
|---|---|
| `budget after-E0` before the freeze: C1 and C2 cannot be paid | nothing is frozen and nothing was compared: no merge. The shipped plan is the record, and issue #95 says "not run" |
| `choose E1a` prints `stop: futility` or `stop: no_eligible_point` | `(cd $REPO/experiments/xl && uv run python run_exec.py --stage merge)`, `analyse`, `ship` |
| a later `budget` says that C1 and C2 cannot be paid | the same, with `--plan ../../$S/$(current_plan)` added to the merge |

The merge writes `per_seed.json` with the reason, the analysis the report of a study that stopped. No further job runs.

## 7. A defect in the merge or in the report, after the opening

Protocol, Section 11. Any other defect of the code makes the attempt invalid. If the merge has written its files, they
are shipped first (section 4): the numbers before the repair are published too. Then one pull request, from `sync_v2`:

```bash
cd $REPO && git switch -c exec-study-repair
# 1. the repair, in run_exec.py, xl/exec_analysis.py or xl/exec_report.py only, with a test that fails without it
# 2. the dated amendment in Section 11 of the protocol: the defect, which outcomes had been seen, the digest replaced
# 3. the two digests in freeze.json, and nothing else in it
cd experiments/xl && uv run python - <<'PY'
from pathlib import Path
from xl import exec_freeze as F, exec_streams as X, ledger as G
f = G.REPO / X.FREEZE
old, text = F.json.loads(f.read_text()), f.read_text()
for k, new in (("protocol_sha256", F.sha256(G.REPO / X.PROTOCOL)), ("code_sha256", X.code_digest())):
    text = text.replace(old[k], new)
f.write_text(text)
PY
# 4. the ledger row, with the digest of every file of every run
uv run python run_exec.py --stage repair --reason "<what was wrong, which numbers it changes>" --runs $(confirmation_runs)
```

Commit, push, merge, `sync_v2`, then the merge and the analysis of section 4 again. The files they
replace stay beside the new ones as `<name>-before-<row>.<ext>`; `ship` publishes both.

## 8. What of this has been run

On 2026-12-25, on a CPU, nothing on a pod and nothing under the study's root:

- `tools/exec_e0.py --cpu`, whole; `run_shards.sh` with three shards and `run_exec.py --smoke`; `checks/exec_rehearsal.py`: every stage of `run_exec.py` but
  `freeze` and `repair`, every check of the budget script, `reserve`, `close`.
- The functions of `exec_ops.sh`, in a throw-away clone with a bare repository as `origin`: E0 failed, then done; E1a that ran out and
  was resumed; plans, reservations, closing rows and pull requests; `--stage freeze` on a protocol with the frozen status line. The
  launcher ran whole, with its bundle checked out, but its pod was a fake and `gh` a stand-in.
- `--stage repair`, the merge after it and the refusals: unit tests (`tests/test_exec_confirm.py`, `tests/test_exec_streams.py`).

**Not run:** a real pod with this launcher command (`--bundle`, CUDA, `rsync` of `raw/`, `--attach`); `bench` on a GPU, so also a `rates.json` made by it;
`tune`, `open`, `confirm`, `merge` and `analyse` without `--smoke`, which need the freeze; `gh pr create`. E0 is the first run of the first two.
