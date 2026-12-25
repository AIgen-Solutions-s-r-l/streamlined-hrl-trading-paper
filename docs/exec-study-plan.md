# Execution study: implementation plan

For [`docs/exec-study-protocol.md`](exec-study-protocol.md) (draft). Steps are in dependency order. Each is
one pull request of at most about 1,500 changed lines, tests included; the line counts are estimates. Nothing
in steps 1 to 8 trains beyond smoke scale or compares trained arms. Step 9 is the freeze. Every path is under
`experiments/xl/` unless it starts with `docs/`, `results/`, `checks/` or `tools/`.

**Rules for every step.** The search's code paths keep their numbers: with the new options off, `run_episode`,
the arms and the runner return what they return today, bit for bit (a golden test on two episodes and one PPO
update, recorded in step 1 before any change). `results/hrl-search/`, `docs/hrl-search.md`, `xl/confirm.py`'s
rules and `envs_xl` are not changed. Smoke outputs carry "NOT A RESULT", and a smoke run never prints a
difference between trained arms.

| Step | What | Depends on | Lines |
|---:|---|---|---:|
| 1 | streams, seeds, guard | - | 700 |
| 2 | control environments and surcharge | 1 | 1,100 |
| 3 | arms: signal, horizon, H-fixed, F-belief, H-free, masks | 2 | 1,400 |
| 4 | pace calibration: common start, fallback, rule | 3 | 1,300 |
| 5 | ledger, budget script, launcher | 1 | 800 |
| 6 | runner: tuning and selection | 3, 4, 5 | 1,400 |
| 7 | runner: sealed confirmation | 6 | 1,200 |
| 8 | analysis and decision table | 1 | 1,300 |
| 9 | GPU smoke, rates, rehearsal, freeze | 7, 8 | 500 |

## 1. Streams, seeds, guard: `xl/exec_streams.py`

- `ROOT = 20261224`, `STREAMS` and the seed ranges exactly as in Section 5 of the protocol.
- `stream_key(name, sub, purpose, auth=None, *, test=False)`; `purpose` is one of `design`, `norm`, `pace`,
  `tune`, `smoke`, `confirm`. `sub` is the seed, any integer (`smoke`), `(seed, arm name)` (`policy`) or None.
- `check_seeds(purpose, seeds, auth=None)`. `ExecAuth`, `open_attempt(open_the_confirmation=True)`,
  `study_auth()` for later processes, `verify(auth)`: frozen-protocol digest, selection record, opening row on
  `origin/v2`, clean tree, code digest equal to the opening's, one opening ever.
- Tests and rehearsals use a test root (`test=True`) and a test ledger, with their own authorisation path that
  can never yield a study key: `RehearsalAuth`, `open_rehearsal(ledger, seeds, files)`, `rehearsal_auth(ledger)`.
- `ExecDataSet(name, stream, sub, purpose, n_eps, chunk, auth, test, first)`, with the interface of
  `campaign.DataSet` (`block`, `n_blocks`, `key`), so that `campaign.market` takes it.
- **Tests** (`tests/test_exec_streams.py`): every purpose-stream pair allowed or refused as in the table;
  episode keys of all streams pairwise distinct on a sample; `design_a` and `design_b` equal to the sizing
  script's; no other module folds the root (a source scan), the sizing script included, which from this step
  imports its keys; a second opening refused; a changed protocol file refused.
- Golden records of the search's paths (`tests/golden_exec.json`, made by `tests/golden_exec.py` at the commit
  before this step; `tests/test_exec_golden.py`).

## 2. Control environments: `xl/exec_env.py`, `xl/mtask.py`

- `cycle`, `signal`, `belief` and `two_level`, moved from `tools/exec_sizing.py`, which then imports them.
  `ExecEnv(name, kappa, sigma)` for `positive`, `negative`, `default` (`ENVS`), and `observe(env, ep_key, H) ->
  (z, y, b, surcharge)`; `surcharge` is None in the default market.
- `mtask.run_episode(..., surcharge=None, signal=None)`: `surcharge` [H] in fractions of arrival notional. At
  each slice `surcharge[h] |fill| B` is added, and the same on the settled remainder; a new field
  `Parents.state` (with its sources `state_mkt`, `state_pas`, `state_settle`) and a new part `Steps.state`, None
  without a surcharge. `S = cost + timing + state`. Not in cash. `MHour.signal` [d].
- `task_params(pe, max_gross=2.0)`: the study passes 100.
- Host side: `PER_PARENT`, `parents_np`, `pooled_is(part="state")`, `summary`, and the accounting checks of
  `run_mandate.check_result` (`S = cost + timing`, the cash reconciliation) take the new part; market, passive
  and settlement charges are kept apart for the tests. `check_result(..., surcharge=True)` for the controls.
- The reference rules (`two_level`, memoryless, state) with their constants read from
  `tools/exec_sizing.json`.
- **Tests** (`tests/test_exec_env.py`): options off, golden equality; `S(control) = S(default) + kappa x
  expensive share` for fixed rules; cash, weights and fills equal with the surcharge on and off; signal law
  equal in the two controls, correlation with z near 1 / sqrt(17) in one and 0 in the other; belief against
  brute force on short sequences; no input of any arm depends on z in the negative control or on the phase,
  except through y; the shares are the same in the reward and in the endpoint.
- **Smoke:** the reference rules through this path, with the surcharge booked during the episode, at caps 2
  and 100, buys and sells apart, give the numbers of the committed `exec_sizing.txt`, which adds the surcharge
  afterwards at cap 2 (tolerance 1e-3 bp on the pooled IS, float64 denominators):
  `checks/exec_reference_rules.py`, output beside it.

## 3. Arms: `xl/marms.py`, `xl/exec_arms.py`

- `xl/exec_arms.py` builds the five arms and runs them in an environment: `make_arm(name, n, horizon_h, start,
  **shared)`, `make_update(arm, env, backend, pe)`, `make_eval(arm, env, backend, pe)`, `runner(env, arm)`,
  `HORIZONS_H`. The options below are fields of `marms`, off by default.
- `Shared.signal` in {0, 1} (none, y): a global hourly part `signal` in `upper_parts` and so in F's hourly part.
  The belief is F-belief's alone, `FCfg.belief`, one more part, so that no configuration shows it to H.
  `Shared.horizon_h`: T of the sending level; H's upper level fixed at 19.496 h; `level_lambda` reads them when set.
- H's slice level gets `asset_id` and `signal` (`HCfg.lower_full`, on for the study), so that information is
  equal at the level that sends orders.
- H's upper level: a coordinate whose asset has nothing left, or no active parent, has its mean and log-std
  fixed at 0 in the rollout and in PPO's re-evaluation (the device of `fix_passive`, per step), and an hour
  with nothing left on any asset leaves the policy mask (`HCfg.mask_done`, on for the study). `m1.ppo.update`
  takes one log-std per batch, so this level has its own copy of the update, `marms.update_masked`.
- `HCfg.lower = "learned" | "passive_first"`: H-fixed has only the `up0` level, and its slices call
  `mtask.control("passive_first").slice`, without the learned arms' deadline floor. No F is matched to it. It
  starts with H's upper offset.
- Starting offsets: `Shared.init_pace = "given"` and `Arm.offsets`, for either arm (F included), refused if
  missing; the values may be traced, for step 4's joint search. H-free: `init_pace = "default"`, no offsets, and
  H's keys (`exec_streams.ARM_INDEX`). F-belief takes F's offsets: none under the search's match.
- `trajectories`: the reward includes the surcharge part.
- **Tests** (`tests/test_exec_arms.py`): the information test by input names; parameters within 5 %, and equal
  to the numbers in the protocol; lambda per level for the three horizons; an untrained H-fixed equals the
  rule fed the same shares; F-belief differs from F by one input; one PPO update finite for each arm in each
  environment.
- **Smoke** (`checks/exec_arms_smoke.py`): two updates of every arm on CPU at 4 environments, a save and a
  restore.

## 4. Pace calibration: `xl/exec_pace.py`, `checks/exec_pace_calibration.py`

Built. Both calibrations of Section 4.3 of the protocol, each checked in the three environments on `pace_check`
with other initialisations, paths and noise keys. The measures, the acceptance (A3) and the non-degeneracy
condition (A5) come from `xl/pace.py`, which is unchanged. The target and the searches were written down before
the first run (`docs/decisions/XL.md`).

    python ../../checks/exec_pace_calibration.py [--trial]    # from experiments/xl; 4 minutes on 96 cores

- It writes `xl/exec_pace_common.json` (the common start), `xl/exec_pace.json` (the fallback) and
  `checks/exec_pace_calibration.out`, whatever they show. `--trial`: small sizes, test root, no record.
- `start_that_applies(records)` implements item 3 of Section 4.3: `{applies, start, why}`. A record that was changed,
  is incomplete or was made with another setup raises an error; it never counts as a calibration that failed.
- `freeze_start()` gives the field `start` of `freeze.json`. `start_of(freeze["start"])` gives the runner the
  offsets for `exec_arms.make_arm`, and refuses files other than those the freeze names.
- A start now has a third entry, `"H-fixed": {"up0": [u]}`.
- **Tests** (`tests/test_exec_pace.py`): the rollouts against an episode made by hand; the searches on a toy arm;
  the rule; every environment and every fault; a record with a tampered number, another configuration or a missing
  environment is refused, also when its digest is made again.

## 5. Ledger, budget, launcher: `xl/ledger.py`, `xl/exec_ledger.py`, `tools/exec_budget.py`, `tools/runpod_job.py` (repository root)

Built. `tools/exec_budget.py` is under `experiments/xl/`; only the launcher is in the repository root's `tools/`.

- `ledger.Programme(path, cap, reserve_factor, max_reservation)`; `ledger.programmes()` has `hrl-search` (the
  default, unchanged) and `exec-study` (`results/exec-study/ledger.jsonl`, 150, 1.25, 25). A ledger's terms
  follow from its path, so `tools/hrl_ledger.py --ledger ../../results/exec-study/ledger.jsonl` serves the
  study's `status`, `launch-check`, `close`, `cancel` and `correct`.
- `exec_ledger`: `JOBS` (from `exec_freeze.constants()`), `Job.fits()` as `{env, arm, seed}` plus, in tuning,
  `{learning_rate, horizon}`; `load_plan(path)`, `reserve_job(plan, job, commit=)`, `fits_left(rows, job)`.
  A job's run is `exec-<job>`.
- `tools/exec_budget.py plan --check {initial,after-E0,after-E2,before-opening,after-opening} [--rates]
  [--previous] --out`, and `reserve --plan --job`. The plan: `jobs.<name>` = `{status, fits_left, estimate_usd,
  reservation_usd, gpus, pod_timeout_min, max_minutes, shards}`, `cuts`, `confirmation_payable`, and `sha256`,
  `usd_per_fit`, `cuts_made` for `exec_freeze.build`.
- **For step 6:** `--stage bench` gives the rates file, `{"usd_per_gpu_hour": p, "sim_hours_per_s": {arm:
  training throughput on one GPU}}` (`H-free` optional). A run of a job is closed with `--outcome
  '{"job": "E1a", "fits_done": n}'`, n the fits that run completed; `ok` without it means all that was left.
- **Before the opening** `confirmation_payable` also asks that billed cost, open reservations and 1.25 times the
  estimates of C1 and C2 stay within the cap (`opening_level_usd`; protocol, section 10).
- **For step 7:** a job that is not started for lack of budget after the opening has no reservation; its record
  is a row by hand (`ledger.enter_billed`, `abandoned`, 0 USD, `config={"job": ...}`). The pod of a
  confirmation job needs `runpod_job.py --programme exec-study --reservation ID --bundle --ref <commit>`.
- **Tests:** `tests/test_exec_ledger.py`, `tools/test_runpod_job.py`, the search's ledger tests unchanged.

## 6. Runner, tuning and selection: `run_exec.py`

Built. Leases, barriers, manifests and the accounting checks are `run_mandate`'s, imported; the fit and the evaluation
are the study's own. `--job` replaces `--env`: a job fixes its environment, arms and fits.

    run_exec.py --stage draft  --plan PLAN --out DRAFT             # a draft freeze, for bench and --smoke only
    run_exec.py --stage bench  --freeze DRAFT --usd-per-gpu-hour P --reservation ROW --out DIR   # rates.json
    run_exec.py --stage tune   --job E1a --plan PLAN --reservation ROW --out DIR                 # one process per GPU
    run_exec.py --stage status --reservation ROW --out DIR         # the closing outcome, also after a kill
    run_exec.py --stage select --runs DIR [DIR ...]                # results/exec-study/selection.json

- **Shards.** `SHARD`, `NSHARDS`, one fresh `LAUNCH_ID` (`tools/run_shards.sh`). Shard 0 splits the fits that are
  left. A killed run goes on in the same `--out` with a new `LAUNCH_ID` and `--dead-launch <old>`, with any number of
  GPUs of the same kind.
- **A fit** (`fit(world, ctx, f, manifest, launch)`): pool, policy key and evaluation set come from the seed, inside
  `World`. `raw/fit_<label>.pkl` holds `ident`, `params`, `logs`, `tape`, `evaluation`, `diverged`, `divergence`,
  `simulator`, `problems`, and `meta` (launch, restarts, times). Divergence ends it. A price or gross-cap flag is
  counted and kept (`check_eval`). `tune` prints no outcome.
- **Tape.** Digests of q, B and y per pool and for the validation set; the first process records them
  (`claim_tape`), any other must have the same.
- **`selection.json`:** `schema`, `kind` (`study`, `smoke`), `note`, `freeze_sha256`, `jobs`, `tuning` (`points`,
  `selected`, `validation`, as in 8.2), `details` (per arm: `point` with its mean IS and `at_edge`, or null;
  `diverged_fits`), `futility` (`share`, `bar_bp`, `gain_bp`, `futile`), `stop` (null, `futility`, `no_eligible_point`),
  `inputs` (digests of the files read), `previous_sha256`. The first `select` takes E1a alone and makes the futility
  check; later ones add jobs and leave it as it is. `point_of(selection, freeze, env, arm)` gives step 7 the point
  of any arm in any environment.
- E2 and E1b start only with a selection record of this freeze whose `stop` is null.
- **Tests:** `tests/test_exec_runner.py`. **Smoke:** `checks/exec_runner_smoke.py`, output beside it.

## 7. Runner, sealed confirmation: `run_exec.py --stage {open,confirm,abandon,merge}`

Built. `open` and `abandon` were added to the plan's two stages: somebody has to write the opening row with its jobs, and
the row of a job that the cap refuses, and both need checks.

    run_exec.py --stage open    --plan PLAN --open-the-confirmation          # then merge the ledger on v2
    run_exec.py --stage confirm --job C1 --plan PLAN --reservation ROW --out DIR      # one process per GPU
    run_exec.py --stage status  --reservation ROW --out DIR                  # the closing outcome, as in tuning
    run_exec.py --stage abandon --job C4 --plan PLAN                         # then merge the ledger on v2
    run_exec.py --stage merge   --runs DIR [DIR ...]                         # results/exec-study/{per_seed,disclosures}.json

- **Rehearsal:** the same commands with `--smoke --ledger FILE` (a ledger outside the study's directory) and explicit
  `--freeze`, `--selection`, `--out`. The authorisation is then a `RehearsalAuth`, so every key is the test root's. A run
  without `--smoke` takes the study's own files and `study_auth()` only. `World(fr, env, smoke, auth)` refuses a mixture.
- **`open`** needs a current `before-opening` plan that can pay C1 and C2, and a selection of every tuning job that was
  not cut, which `exec_analysis` would accept. The row's `config`: `jobs`, `not_opened` (`{C3: cut |
  no_eligible_point}`), `dropped_arms`, `plan_sha256`.
- **`confirm`** shares shards, leases, resume and tape digests with `tune` (`run_job`). The reference rules of every seed
  come first (`raw/references_s<seed>.pkl`; none in C4, whose sets are C1's), then the fits, each on its seed's own pool
  and set.
- **Sealed.** A diverged fit goes on to the planned length with a stand-in, the seed's initial policy: same programs,
  lines, checkpoints, fields and shapes. Its record says when it diverged; nothing after that is used. This guards
  against accidents: whoever holds `raw/` can open it.
- **Measures.** `exec_arms.make_measured_eval(arm, env, backend, pe, signal_of=None)` returns `(EpOut, {measure: [E]})`:
  the notional executed in expensive hours, from fills and cycle and not from the booked surcharge, and the upper
  level's chosen shares by b, over the asset-hours in which the choice counts. `signal_of` shows another environment's
  signal under this one's surcharge; H and F of the positive control get a second evaluation with the negative control's.
- **`abandon`** writes the 0 USD `abandoned` row only if the cap refuses the job's reservation and no other reservation is
  open. A later reservation of the job takes it back.
- **`merge`** first asks for every planned file by name, and only then reads a result. It works out every divergence again,
  makes the accounting checks (flagged episodes are counted and kept), and compares orders and prices of a seed over all
  arms, rules, environments and jobs. It writes both files, has `exec_analysis.validate` accept the first, and closes the
  attempt with a `confirmation_result` row of status `merged`. For a study that stopped before the opening it writes the
  record of the stop (`--plan` for `not_paid`).
- **`disclosures.json`:** `fits` (each with `diverged`, `divergence`, `simulator`, `infrastructure_retries`, times; and
  `values` if its job is not complete), `files` (digests of what was read), `unused_references`.
- **Tests:** `tests/test_exec_confirm.py` (`tests/exec_confirm_driver.py` makes one fit diverge). **Smoke:**
  `checks/exec_confirm_smoke.py`, output beside it.

### 7.1 A repair of the merge or of the report (protocol, section 11): `--stage repair`

    run_exec.py --stage repair --runs DIR [DIR ...] --reason "..."           # on the branch of the amendment

- `exec_streams.write_repair` appends a row of kind `merge_repair`: `replaced` and `repaired` (each `protocol_sha256`,
  `freeze_sha256`, `code_sha256`), `files` `{job: {name: sha256}}`, `reason`, `opens`. It refuses files that are not those of the job's
  closing row (`outcome.files_sha256`, which `--stage status` prints), a freeze that differs in more than its two digests,
  code changed outside `REPAIRABLE`, and a protocol that was not amended. The stage also refuses while a planned file is
  missing: nothing is fitted after the row. `merge` compares the files with the closing rows in any case.
- `study_auth(reading=True)` and `rehearsal_auth(ledger, reading=True)` take the last repair on `origin/v2`. Only `merge`
  asks for it. Such an authorisation has no policy key and draws no training path, and `World.block` refuses. Every other
  authorisation is refused once a repair row exists. A result recorded before the row does not close the attempt; the
  repaired merge writes another, which does.
- Repaired files name the freeze of the opening, on which the fits ran; `disclosures.json` lists the repairs. The old files
  stay as `<name>-before-<row>.<ext>`.
- The analysis of a confirmation refuses changed code, protocol or freeze without a repair row, and a per-seed file that
  the last merge did not write.

## 8. Analysis: `xl/exec_analysis.py`, `xl/exec_report.py`, `xl/exec_freeze.py`, `checks/exec_results.py`

Built. `analyse(per_seed, freeze)` = `validate`, `assay` (Step 1), `family` (Step 2: six p-values, or four without
the default market), `verdict` (the rows of Section 9 and their sentences), `describe`. Command, no other option:

    python -m xl.exec_analysis PER_SEED FREEZE OUT_DIR    # analysis.json, report.md, per_seed.svg
    python checks/exec_results.py [DIR]                   # independent recomputation (repository root)

Margins, levels, seeds and divisors are read from `freeze.json`. A `smoke` per-seed file is refused, so a smoke
run cannot print a difference between trained arms. `checks/exec_results.py` joins `checks/run_all.sh` when the
results are published. `tools/exec_power.py` (output committed) gives power and error of the whole procedure;
its `draft`, `draw`, `per_seed` and `tuning_record` make simulated inputs, for the rehearsal of step 9 too.

### 8.1 `freeze.json` (for steps 6, 7 and 9)

`xl/exec_freeze.py` defines it. `constants()` is the protocol in JSON types, `build(start, plan, status=)` adds the
fields known only at the freeze, `load(path, test=False)` returns a checked file. `load` refuses constants that
are not `constants()`, a draft unless `test=True`, and a protocol or code that is not the digests' one. A change
of a default (Section 13) before the freeze changes the protocol and `constants()` in one pull request. Every
user takes the values from the loaded file.

| Key | Content |
|---|---|
| `schema`, `status` | 1; `draft` or `frozen` |
| `protocol_sha256`, `code_sha256` | of `docs/exec-study-protocol.md`; `exec_streams.code_digest()` |
| `start` | `{applies: "common" or "match", records: {repository path: sha256}}`: the start that applies under Section 4.3 (step 4's `start_that_applies`) and the calibration records it was decided on |
| `plan` | `{sha256, usd_per_fit, cuts_made}`: digest of the committed budget plan, E0's measured rate, the cuts made by the freeze (`[]`, `["C4"]` or `["C4", "C3"]`) |
| `root`, `streams`, `seeds` | as in `exec_streams`; `seeds` = `{tune, confirmation, attribution, smoke_from}` |
| `environments` | `order`, `period_h`, `expensive_h`, `signal_noise_sd`, `max_gross`; per environment `kappa_bp` and `signal` (`own_cycle`, `independent_cycle`, `zero`) |
| `arms` | `order`, `primary`, `attribution`, `parameters`, `parameter_tolerance` |
| `references` | the reference rules evaluated on every confirmation set, per environment, by their names in `tools/exec_sizing.json`: `belief` is the hand-written rule, `last` the memoryless one, `state` perfect knowledge |
| `fit`, `evaluation` | updates, episodes, epochs, minibatches, gamma, normaliser; set sizes, checkpoint, policy |
| `tuning` | `learning_rates`, `horizons_h` (label -> exact hours), `upper_horizon_h`, `tuned` (environment -> arms), `takes_point_of`, `negative_takes_points_of`, `ties`, `futility_share` |
| `analysis` | `alpha`, `interval_level`, `min_relevant_effect_bp`, `assay` (`share`, `rule`, `against`, `divisors`), `nulls` (name -> `env`, `kind`, `margin_bp`, `minus`), `divisors` (`with_default`, `without_default`), `max_diverged_seeds` (2: three make an environment uninformative), `diverged_seed_gets` |
| `budget` | `cap_usd`, `reservation_factor`, `max_reservation_usd`, `forecast_factor`, planning rates, `order` (jobs, futility check and opening), `jobs` (environment, arms, fits), `checks`, `cuts` (ordered groups), `never_cut` |

### 8.2 `per_seed.json` (written by step 7's `merge`)

| Key | Content |
|---|---|
| `schema`, `kind` | 1; `confirmation`, `simulated` or `smoke` |
| `freeze_sha256`, `selection_sha256` | digests of the two files the run used |
| `stop` | null, or why the study ended before the opening: `futility`, `no_eligible_point` (H or F, positive control), `not_paid`. Then every job is `not_opened`, `environments` is `{}`, `attribution` null |
| `jobs` | C1, C2: `complete`, `incomplete`; C3: also `cut`, `no_eligible_point`; C4: also `cut`. `cut` means before the opening, `incomplete` that the budget ran out after it |
| `dropped_arms` | attribution arms without an eligible grid point |
| `environments` | one entry per complete C1, C2, C3: `{seeds, arms: {H, F}, references: {rule: [IS per seed]}}` |
| `attribution` | `{seeds, arms}` of a complete C4, else null |
| `opening` | `{row_id, jobs}`: the opening row and the jobs it opened, in order; null after a stop. The command checks it, and the two digests, against the row on `origin/v2`. Step 7 passes `config={"jobs": [...]}` to `open_attempt`, and `merge` copies the list from the row on `origin/v2` |
| `tuning` | `points`: `{env, arm, learning_rate, horizon (label), seed, is_bp, diverged}` for all 18 fits of every tuned arm; `selected`: `{env, arm, learning_rate, horizon}`; `validation` (null if the budget ended the study before E1a): `{passive_first, belief}`, their IS on the positive control's validation set (from `selection.json`; step 6 evaluates them for the futility check) |

An arm's record holds one value per seed, in the order of `seeds`:

- `is_bp`, `diverged`. A diverged seed carries, to the last bit, the immediate rule's IS on the same set, and
  null in every other field below but the counts.
- `cost_bp`, `timing_bp`, `surcharge_bp` (the part called `state` in section 2): they add up to `is_bp` within
  1e-3 bp, and the surcharge is kappa times `expensive_share` within 0.01 bp (0 in the default market).
  `by_deadline_bp`: `{"2", "6", "12", "24"}`.
- `infrastructure_retries`, `bad_price_episodes`, `gross_cap_episodes`: counts.
- `expensive_share` (the two controls): share of the arrival notional executed, or settled, in expensive hours. In the positive control `other_signal_is_bp` (H and F: the IS with the
  negative control's signal), `upper_share_b_above` and `upper_share_b_below` (H: mean hourly share handed down
  when b is above and below 0.5).

`merge` waits for every planned artifact of a job, unless a ledger row closes the job as abandoned for lack of
budget. Such a job is `incomplete`; its finished fits go to `disclosures.json`, never to `per_seed.json`. The
merge is final. Without a complete C1, C4 is recorded as `incomplete` too, having nothing to be compared with.

`validate` recomputes the selection (`best_point`, which step 6 can call) and the futility check, and refuses a
file that disagrees. It also refuses NaN, a missing or extra seed, field, arm or rule, an incomplete tuning grid, a job that the
freeze has cut, cuts out of order, and controls whose signal-blind rules differ by more than 0.01 bp (the two
controls share paths, orders and surcharge).

- **Tests** (`tests/test_exec_analysis.py`), on simulated values only: each p-value against SciPy; the divisors
  by enumeration of the nulls; a constructed data set for every row of the decision table and every case of
  Section 6 that reaches the analysis; familywise error at most 0.05 (within Monte Carlo error) at the corners:
  D = 0 everywhere, |D| at each margin, D+ = D- different from 0 with D0 = 0, and mixtures of them; power equal
  to `tools/exec_design.txt` for four cells; NaN or 19 seeds refused.

## 9. GPU smoke, rates, rehearsal, freeze

Every command, in order: [`docs/exec-study-runbook.md`](exec-study-runbook.md).

1. Plan and reservation of E0 (4 USD) in the ledger, merged first. **Done** (step 9a). The plan is the budget script's
   `initial` one on an empty ledger; the row has its digest.
2. E0 on one GPU: `tools/exec_e0.py`, which runs `--stage bench` for each arm (simulated hours per second, memory at 128
   environments), then a two-update smoke of `tune`, `confirm` and `merge` on the smoke stream, with a kill and a
   resume. No IS is printed.
3. `tools/exec_budget.py` with the measured rates; the plan and its cuts are committed.
4. Rehearsal, **done** (step 9a) and run again for the freeze: `checks/exec_rehearsal.py`, output beside it. `write_merge`, the
   analysis and the report on simulated per-seed files (every row of the decision table, every failure case, every cut),
   and the whole pipeline at smoke scale with the real commands.
5. The freeze pull request: the checklist of Section 12 of the protocol. `run_exec.py --stage freeze --plan PLAN` writes
   `freeze.json`.

After the author's sign-off: E1a, `select` and the futility check, E2, E1b, the budget check, the opening, C1
to C4, `merge`, results. Each cycle is planned and reserved in the ledger before it runs. A pod has three
GPUs, as in the search. By the planning rate E1 and E2 take about 18 hours of such a pod, C1 to C4 about 25. One
job runs at a time: each waits for the close, or the check, of the one before.
