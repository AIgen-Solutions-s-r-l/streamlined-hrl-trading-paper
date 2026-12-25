# XL: M1's agents on N assets (exploratory, part of issue #1)

M1's arms (two-level HRL, three-level, flat, no-ELTRA, no-SKB) extended to N assets and wired onto
the XL simulated environments (`experiments/envs_xl/`) and the real-data replay
(`experiments/envs_real/`), with the campaign script for the exploratory plan
[`docs/protocol-xl.md`](../../docs/protocol-xl.md) (DRAFT).

**Status: EXPLORATORY.** Since 2026-12-21 this is the exploration phase of the HRL search
([`docs/hrl-search.md`](../../docs/hrl-search.md)); exploration runs never use its reserved
`confirm` stream or seeds (`xl/confirm.py`). No output of this directory goes into the paper. Nothing here touches
M1's frozen test split (XL has its own key streams) or the real-data final test period (envs_real
refuses it; only the walk-forward folds' development test blocks are replayed). Decisions:
[`docs/decisions/XL.md`](../../docs/decisions/XL.md) (section "multi-asset agents"). Sizing:
[`docs/xl-sizing.md`](../../docs/xl-sizing.md).

```bash
cd experiments/xl
uv sync                      # CPU
uv sync --extra cuda         # CUDA 12
uv run pytest                # 94 tests, CPU, about 15 minutes (tests/test_real.py needs the panel)
uv run python run_xl.py --experiment all --scale smoke --out ../../results/xl/smoke-<date>/
uv run python tools/xl_sizing.py --cpu <xl0 run on CPU>   # docs/xl-sizing.md
```

M1 (`experiments/m1/m1`) is imported, never modified. `envs_xl` is a path dependency;
`envs_real` and `m1` are put on `sys.path` by `xl/paths.py`.

## Campaign

```bash
uv run python run_xl.py --experiment <name> --scale {smoke,full} --out ../../results/xl/<run-id>/ \
    [--deps <dirs of prerequisite runs>]
```

| `--experiment` | Protocol section | Needs `--deps` |
|---|---|---|
| `xl0` | XL-0 pilot: ELTRA training samples/s for the nine (h, T), training ticks/s per arm x preset x cadence, compile times, memory, env-step `cost_analysis`, `scan` unroll, `rbg` PRNG | - |
| `xl1` | XL-1 ELTRA scaling (h in {64, 128, 256} x T in {24, 72, 168}) -> regime classification, vs the reference filter | - |
| `xl2` | XL-2 ELTRA scale -> policy: hrl2 with ELTRA 64/24, 128/72, 256/168, hrl2_no_eltra, hrl2 with the filter posterior | xl1 |
| `xl3` | XL-3 (a) XL-2's policies under base + 4 stresses + all; (b) stress-randomised training; (c) sim-to-real on the replay | xl1, xl2 |
| `xl4lr` | learning-rate check per (preset, cadence) cell (reserve) | xl1 |
| `xl4` | XL-4 presets s/m/l x hourly/5-minute: hrl2 (ELTRA 64/24) and flat; non-RL baselines | xl1 (xl4lr) |
| `xl5` | XL-5 preset l, 5-minute: hrl3 and capacity-matched hrl2 (hrl2 and flat from xl4) | xl1, xl4 |
| `xl5ext` | XL-5's 10M-hour extension of hrl3 and hrl2 on 3 seeds | xl1, xl4, xl5 |
| `all` | all of the above in order, in `<out>/<name>/`, one shared ELTRA-output cache | - |

**Budget gate.** At full scale `--experiment all` stops after `xl0` unless `--budget <json>` gives
the approved GPU-hour estimate of every experiment (the protocol: rerun the sizing with XL-0's
measured rates, apply the cut rules, record an amendment). Shard 0 then admits each experiment
only if the device-hours spent so far (persisted in `<out>/spend.json`) plus its estimate stay
within `--max-gpu-hours` (default 33.7 x 1.2); every shard follows that one decision.
`tools/xl_sizing.py` writes the estimate file (`tools/xl_sizing_budget.json`).

**Sharding, one seed per GPU.** Start one process per GPU with `SHARD=k NSHARDS=n` and
`CUDA_VISIBLE_DEVICES=k`. Each process computes its share of the ELTRA-output cache (blocks
`b mod n == k`), waits for the others (file barrier), fits and evaluates only its seeds
(`seed mod n == k`; XL-1: fits assigned by planned cost) and writes `raw/*_shard<k>.pkl`. Shard 0
then waits for every shard and merges (`summary.md`, `summary.json`); `--stage merge` re-runs only
the merge. With `--experiment all` the other shards wait for each merge before the next experiment.

```bash
for k in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=$k SHARD=$k NSHARDS=5 uv run python run_xl.py --experiment xl2 \
      --scale full --out ../../results/xl/xl2-<date>/ --deps ../../results/xl/xl1-<date>/ &
done; wait
```

Outputs of a run: `config_shard<k>.json` (scale, git commit, devices, deps), `logs/`,
`raw/` (fits: parameters, Adam states, training logs, validation learning curves at the
checkpoints; per-episode evaluation metrics per seed, path set and condition; throughput),
`cache/` (ELTRA outputs, float16, in directories named by a hash of every input),
`manifest.json` (a directory belongs to one configuration; incompatible resumes are refused),
`summary.md` / `summary.json` (per-unit tables, the
pre-declared contrasts with descriptive 95 % intervals, throughput, decision latency). A smoke
summary is labelled NOT A RESULT.

## Design (details and reasons in `docs/decisions/XL.md`)

| Module | Content |
|---|---|
| `xl/market.py` | market pass: XL path of `warmup + horizon + 1` bars per episode (`envs_xl.m1_interface.simulate_path`'s keys and bars, tested equal), M1's 50 features per asset, per-asset ELTRA outputs with shared weights (`m1.market.eltra_outputs`), M1's observables (close, volume, realised vol, return), v1-rule inputs, filter posterior |
| `xl/backend.py` | `SimBackend`: the XL env jump-started at bar `warmup - 1` from the market pass plus one non-trading warm-up hour (reproduces the market pass's closes bit for bit); one hour toward target units, hourly slice or 12 five-minute slices with an executor |
| `xl/arms.py` | the arms on N assets: SPA (item C's action set: leverage x softmax over eligible assets, one urgency), TAA, per-asset recurrent EOA (M1's GRU, shared weights, one hidden state per asset; hourly fraction, or per-slice market and passive shares), flat (hourly, or a target every slice); M1's networks, PPO update, rewards, option structure; `make_update` / `make_eval` |
| `xl/eltra_xl.py` | XL-1: banks of asset windows, M1's two-phase ELTRA training with epochs and early stopping, classification metrics (balanced accuracy, macro-F1, log-loss, Brier, ECE, switch delay), reference forward filter (with/without liquidity emissions) |
| `xl/baselines.py` | equal weight (daily, TWAP), buy-and-hold, cash, M1's v1 rules per asset sleeve |
| `xl/real.py` | the replay as 20 slots of the point-in-time top 20; `RealBackend` (envs_real's decide/execute/finish_hour) |
| `xl/campaign.py` | path sets (common random numbers), ELTRA-output cache, sharding, fit and evaluation loops |
| `xl/analysis.py` | per-unit (seed x path set) summaries, paired descriptive intervals |
| `xl/confirm.py` | guard of the HRL search's confirmation stream (`docs/hrl-search.md`, section 5): the `confirm` key stream and training seeds 1,000,000-1,999,999 are refused without an authorisation from `open_confirmation(..., spend_alpha=True)`, which records the attempt and its alpha in the ledger |
| `xl/ledger.py` | append-only run ledger of the HRL search (`results/hrl-search/ledger.jsonl`; the authoritative copy is the one on `origin/v2`), validated rows, clean-checkout and commit checks |
| `xl/mandate.py` | the HRL search's mandate task: directive generator and the cost-free reference portfolio that fixes one tape of parent orders for every arm |
| `xl/mtask.py` | the mandate task in the simulator (`docs/hrl-search.md`, sections 4.3-4.6): execution account (funding line, `max_gross = 2`, ruin off), the tape issued online from the reference portfolio, settlement at the deadline (worst-of price, one uncapped market order from envs_xl's price identity, carried and permanent impact), per-parent shortfall with its cost and timing parts, the four controls slice by slice, the equal-weight secondary tape, `cost_scale`, the measures (pooled and directive-level IS, unfilled fraction, ADV terciles, CVaR95, MRE) |
| `xl/marms.py` | arms H (a configurable chain of hourly-or-slower levels above a per-asset 5-minute level) and F (per asset, every slice, the union of H's inputs, hidden size matched to H's parameters within 5 %), M1's GRU or a feed-forward net, the shortfall reward, PPO trajectories per level, the change-parity list |
| `run_xl.py` | the experiments, merge and summaries |
| `run_mandate.py` | one exploration cycle of the mandate task: controls, the three-rate check, fits with checkpoints and validation selection, evaluation on the development set (base, doubled costs, equal-weight tape), merge and summary with D, its cost and timing parts, `MRE_dev`, every control's IS and N1-N5 (descriptive); refuses the confirmation stream and seeds |
| `tools/hrl_ledger.py` | the operator's entry to the ledger: status, reserve (admission against 1,000 USD), launch-check, close from the launcher's spend file, cancel, hand entry, correction |
| `tools/xl_sizing.py` | work per experiment, CPU rates (from `xl0`), GPU estimate from M1's RTX 4090 rates; output `tools/xl_sizing.txt`, `.json`, `_budget.json` |
| `runs/` | the smoke run's summaries (NOT A RESULT) and the CPU benchmark used by the sizing |

## Mandate task (HRL search, `docs/hrl-search.md`)

```bash
uv run python run_mandate.py --scale smoke --out /tmp/mandate-smoke            # NOT A RESULT
uv run python run_mandate.py --scale full --stage controls --out <dir>          # CPU, minutes
uv run python run_mandate.py --scale full --stage bench --out <dir>             # CPU throughput
uv run python run_mandate.py --scale learn --out <dir>                          # learning check
# one simulator cycle on one pod with 5 GPUs: see docs/decisions/XL.md (2026-12-21)
```

Exploration only. Pools: `rl_train` sub-stream 2s for seed s; validation: `validation`; the
development evaluation set (common to every arm, control and seed): `eval` sub-stream 0, 256
episodes of 168 hours. A directory holds one experiment (`manifest.json`: code commit, scale, arms
configuration, seeds, options). Local CPU runs may write their ledger rows (`--ledger production
--run-id <id> --cycle <cycle>`); GPU runs need `--reservation <row id>` of a reservation merged on
`v2` (`tools/hrl_ledger.py reserve`, then `launch-check`), and are closed with the launcher's
billed hours (`tools/hrl_ledger.py close --spend-file`).

## Tests

| File | What |
|---|---|
| `test_market.py` | market pass = `envs_xl` `simulate_path`; the env pass reproduces it exactly (both cadences, stress scenarios); warm-up covers T = 168; stress onsets after the warm-up; ELTRA per asset with shared weights (equals per-asset `skb_outputs`, permutation equivariant); causality of features and ELTRA windows; no five-minute data of hour t+1 in bar t's features |
| `test_agents.py` | trajectory and observation shapes of every arm and cadence; item C feasibility (w >= 0, sum w <= L_max, ineligible = 0, long-only positions, gross <= cap) under wide exploration; positions change only by fills and fills never exceed or reverse the parent, also for a partially executed rebalance above the cap and for holdings above the cap (review findings); `feasible_target` properties; directives complete at the deadline without caps (M1's invariant, with a no-fill mutation control); slot changes cancel only older directives; 5-minute completion decided inside the hour; unexecutable parents masked; ruin absorbing; no look-ahead from five-minute bars or future market arrays into SPA/TAA decisions or earlier EOA actions; EOA weight sharing and state by asset identity; `gru_step_pre` = M1's `gru_step`; the recurrent EOA's and the flat 5-minute agent's PPO re-evaluation reproduce the rollout; EOA PPO subset; capacity control; a training step |
| `test_learning.py` | PPO beats the untrained policy on an easy multi-asset market (hrl2 and flat; M1's criterion) |
| `test_eltra_xl.py` | metrics on known cases, switch delay, the filter (normalised, causal, informative), volume features removed, early stopping keeps the best epoch |
| `test_confirm.py` | the confirmation guard: `split_key`, `fit` and evaluation refuse the reserved stream and seeds without an authorisation; one seed per confirmation fit, bound to its own pool (2s) and set (2s + 1); refusal without the explicit flag; the design fixed by venue; one attempt per candidate and venue; serialised simulator attempts; caps, alpha sum <= 0.05 and stop states after a pass; a result needs its registration in the seal; strict decision inputs; whole blocks only; the real-data seal closes registration; the status computed by the decision rule; results close the authorisation; forged or altered authorisations; production history on `origin/v2`, clean tree, no untracked files, code equal to the opening commit (temporary repository); concurrent openings serialised; cache namespace per attempt; duplicate result keys; ledger validation; directive generator known answers and reference-portfolio parents |
| `test_campaign.py` | path sets deterministic and disjoint, conditions share paths, cache round trip (float16), cache namespace by content and shape check, divergence counted as failure, run manifests and dependency checks, the budget admission gate and resume, sharding helpers |
| `test_real.py` | (panel needed) episode starts only in the folds' test blocks, never the final test; the source is cut before `unused`/`final_test` and starts are validated; slots = point-in-time ranks; a month boundary (no purchase of entering assets, rank swaps keep holdings); baselines and a policy on the replay (cash constant, feasible allocations); positions change by fills |
| `test_exec_runner.py` | the execution study's runner (`run_exec.py`): selection, ties, divergence and futility on made-up records; order of the jobs; a fit's streams are its seed's; flagged episodes counted; no outcome in a log; resume gives the same record |
| `test_exec_confirm.py`, `test_exec_streams.py` | the study's sealed confirmation and its guard, a repair of the merge included; the operator's commands are in `docs/exec-study-runbook.md` |
| `test_mandate.py` | the mandate task: settlement = an uncapped market order at constant prices with a nonzero prior displacement, plus the worst-of adjustment; a remainder never gains; every unit filled or settled once; costs counted once (account cash = tape + shortfall); one tape for every arm and control; fills never exceed or reverse the remainder (greedy executor); fail-closed gross flag; equal-weight tape; the controls against hand-computed schedules; the hourly slice re-sends what the cap leaves; cost scaling; F never sees less than H; parameters within 5 % (levels, network types, inputs); the deadline override identical for H and F; PPO's re-evaluation equals the rollout; no look-ahead (future keys and market arrays; the hour's own plan) |
| `test_final_round.py` | the configurations of cycles mandate-sim-08 (three levels) and mandate-sim-09 (ELTRA inputs): parity, calibration records recomputed and tampered with, F sees the union of H's levels in the rollout, PPO re-evaluation and period rewards of every level, the 4-hour allotment, end to end at a tiny scale, the encoder as a pod receives it, cache refusal; amendment A6: the advantage clock is no departure |
| `test_hrl_ledger.py` | reservations, admission against the cap, closing with billed hours, the launcher's spend file, pods charged once, bounded corrections, cancel, production admission fail-closed and serialised through `origin/v2`, the operator's command line, run_mandate's guards (reserved stream and seeds, duplicate seeds, single writer, manifest), the GPU estimate's barrier |
