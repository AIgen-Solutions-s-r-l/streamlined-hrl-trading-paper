# M1 experiment: hierarchical vs flat RL on the v1 simulator (JAX)

Review item M1 (issue #1): the HRL architecture of the paper was never implemented or validated.
This directory implements it, its comparators and the campaign that will compare them. **No result
of this code is in the paper.** The campaign runs only after a person freezes
[`docs/protocol-m1.md`](../../docs/protocol-m1.md). Design decisions and deviations from the paper
are listed in [`docs/decisions/M1.md`](../../docs/decisions/M1.md); compute sizing in
[`docs/m1-sizing.md`](../../docs/m1-sizing.md).

Everything is pure JAX: the simulator, the features, ELTRA, the execution and cost model and the
environments are vectorized with `vmap`. Each arm's training (episode generation, rollout and
PPO updates for every level) is one `jit`-compiled `lax.scan`, `vmap`ped over seeds x tuning
configurations. There is no Python loop per environment step. The same code runs on CPU and GPU.

## Setup and commands

```bash
cd experiments/m1
uv sync                                  # CPU
uv sync --extra cuda                     # CUDA 12 GPUs
uv run pytest tests                      # all tests, CPU, a few minutes
uv run python run_campaign.py --scale smoke --out ../../results/m1/<run-id>/
uv run python run_campaign.py --scale full  --out ../../results/m1/<run-id>/   # after the freeze
uv run python run_campaign.py --scale full  --cost-scale 0.5 --out ../../results/m1/<run-id>-cost0.5/  # sensitivity
uv run python run_campaign.py --scale full  --cost-scale 2.0 --out ../../results/m1/<run-id>-cost2/    # sensitivity
uv run python run_campaign.py --scale smoke --bars consistent --out ../../results/m1/<run-id>/   # consistent bars
uv run python bench.py --out ../../results/m1/bench-<device>.json            # throughput only
```

`--scale full` shards seeds over all visible GPUs (one worker process per GPU,
`CUDA_VISIBLE_DEVICES=i`). Options: `--seeds N` (override), `--arms hrl2,flat,...`.

`--bars {v1,consistent}` (default `v1`) sets the bar convention of the four transformed scenarios
for every path of the campaign (training, validation, ELTRA banks, calibration, test):

- `v1` reproduces v1's transform, and the frozen campaigns bit for bit. Its open (`close_{t-1}`)
  lies outside `[low, high]` in every bar with a non-zero return, a known defect
  (`docs/protocol-m1.md`, amendment A9; `checks/m1_bars.out`).
- `consistent` extends `high` and `low` to contain the open and the close. Closes, opens, volumes,
  regimes, keys and the base scenario are unchanged; 7 of the 50 features change (1, 2, 3, 39-42).

The replication of amendment A9 runs the phases separately, one job per seed: use the commands of
`docs/protocol-m1.md`, A9 item 8, not a single `--phase all` run.

Phases run separately must all receive the same `--bars`: select, b and merge refuse files
produced with the other convention.

## Layout and interfaces

| Module | Interface | Notes |
|---|---|---|
| `m1/config.py` | `v1_sim_params() -> SimParams`; `SCENARIOS`; `scenario_arrays(sim) -> {transform, scale, trend}` (`run_campaign.build` adds `bars`, one of `BARS`); `CostConfig`, `EnvConfig`, `EltraConfig`, `PPOConfig`; `SCALES["smoke"\|"full"]` | every frozen constant lives here |
| `m1/simulator.py` | `simulate_path(key, sim, n) -> Path(open, high, low, close, volume, regime, jump)`; `simulate_batch(key, sim, n_paths, n)`; `apply_condition(path, transform, scale, trend, bars="v1")` | port of `MarketDataSimulator` @ `7e29554d` |
| `m1/features.py` | `compute_features(close, high, low, volume) -> [n, 50]`; `realized_vol(close, k=24)` | causal; first 50 bars are warm-up |
| `m1/eltra.py` | `init_params(key, cfg)`; `forward(params, x[T, d]) -> [2 + n_regimes + 1]`; `train(key, train_bank, calib_bank, cfg) -> (EltraState, log)`; `skb_outputs(state, window) -> [8]`; `evaluate(...)`; `evaluate_by_scenario(...)` (the same windows, within each scenario) | 80,136 parameters (5 regimes); 80,201 with the paper's 6 |
| `m1/market.py` | `split_key(root, split)`; `make_episodes(key, n_envs, scenario_ids, sim, scen, env, ecfg, norm, eltra, need_feats, need_rules) -> Episodes` (env-major `[N, H, ...]`); `make_eltra_bank(...) -> Bank`; `eltra_bank_scenarios(key, n_paths, scen)` (scenario of each path of the bank); `fit_normalizer(bank)` | one episode of exogenous market data per reset |
| `m1/execution.py` | `hour_step(port, order_units, close, close_next, volume_next, sigma, cost, env) -> (Port, StepInfo)`; `cvar_ru(losses, beta)`; `port_obs(...)` | fill at next open (= `close_t`) with spread, impact, fee; mark at `close_{t+1}` |
| `m1/nets.py` | `gru_init/gru_step`, Gaussian log-prob/entropy | recurrent actor-critic, all levels |
| `m1/ppo.py` | `Traj(obs, act, logp, value, reward, done, pmask, vmask)` env-major `[N, T]`; `update(params, opt_state, traj, key, apply_seq, opt, cfg, gamma, ent_coef)` | masked GAE/PPO; recurrent sequences from zero state |
| `m1/arms.py` | `ARMS`; `rollout(params, ep_one_env, key, spec, setup, det) -> ({level: Traj}, HourInfo[H])`; `make_train(spec, setup, n_envs, n_updates) -> train(data_key, policy_key, lr, ent_coef, eltra_state, norm)`; `make_eval(spec, setup)` | `hrl2`, `hrl3`, `flat`, `hrl2_no_eltra`, `hrl2_no_skb` |
| `m1/baselines.py` | `BASELINES`; `make_eval(rule, setup) -> evaluate(path_key, scenario_ids, norm, policy_key)` | the six v1 rules + cash |
| `m1/metrics.py` | `episode_metrics(HourInfo, v0) -> {metric: [N]}`; `run_summary`; `cvar_ru` (numpy) | definitions in the module docstring |
| `m1/analysis.py` | `paired_t`, `noninferiority`, `crossed_bootstrap`, `holm` | seed is the unit |
| `m1/profiling.py` | `latency(fn, args, reps)`; analytic `policy_forward_flops`, `eltra_forward_flops`; `device_info()` | |
| `run_campaign.py` | the campaign (phases A/B/C, see its docstring); `--cost-scale` (default 1.0) multiplies every cost component; `--phase a/b/select/merge` run the phases separately, one machine per seed (`docs/m1-sizing.md`, Sec. 4c) | |
| `bench.py` | throughput benchmark for the sizing | |
| `reference/` | read-only copy of the v1 baselines (provenance in `reference/README.md`) | tests only |

`HourInfo` (per environment and hour) is the common output of every method (learned or rule):
`value, ret, reward, notional, spread, impact, fee, is_cost, w_actual, w_target, new_order,
order_active, decisions, units, q_target`. All metrics are computed from it.

### Time and information

Hourly primitive clock. At step `k` of an episode (bar `t = warmup + k`) a level sees only bars
`<= t` (features, ELTRA outputs, portfolio state); its order fills at the next bar's open, which
is `close_t` in this simulator, through the cost model; the portfolio is marked at `close_{t+1}`.
SPA decides every 24 h, the tactical agent every 4 h, EOA and the flat agent every hour.
The latent regime is never observed (`tests/test_env.py`).

## Outputs of a campaign (`--out`)

| File | Content |
|---|---|
| `config.json` | scale, bar convention (`bars`), simulator/cost/protocol constants, git commit and dirty flag, devices, wall time |
| `logs/campaign*.log` | progress, throughput, compile times |
| `raw/eltra*.pkl` | ELTRA states, normalizers, training logs and validation diagnostics per seed, pooled (`diag`) and by scenario (`diag_by_scenario`); bar convention (`bars`) |
| `raw/train_<arm>*.pkl` | parameters of every (seed, config) run, training curves, validation summaries; bar convention (`bars`) |
| `raw/test*.pkl` | per-episode test metrics of every method and seed |
| `selection.json` | tuning config chosen per arm (validation only); `bars` if not `v1` |
| `per_seed.json` | per method x seed x scenario summaries |
| `analysis.json` | declared paired comparisons (protocol family) |
| `accounting.json`, `throughput.json` | parameters, FLOPs (analytic), wall-clock, latency |
| `summary.md` | summary table and ELTRA diagnostics by scenario (a smoke run is labelled NOT A RESULT) |

## Tests added with `--bars` (amendment A9)

- `tests/test_bars.py`: the bar invariant under `consistent`; the known defect under `v1`, so that
  the default is not changed silently; identical open, close, volume and regime; exactly features
  1, 2, 3, 39-42 differ, only in transformed scenarios; the rules and `cash` do not depend on the
  convention; the option reaches the GPU workers; mixed phases are refused.
- `tests/test_eltra_by_scenario.py`: the scenario recovered for each window is checked against the
  bank; the pooled row equals `eltra.evaluate`.

`results/` is git-ignored except small smoke-run summaries.
