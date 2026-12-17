# M2: regime objects in the code and in the paper

Review item M2 (GitHub issue #2). Code: `https://github.com/AIgen-Solutions-s-r-l/AlphaPulse`,
read-only clone of `main` at `68939611` (2026-10-03). Paper: `v1/paper_overleaf_safe.pdf`.
Numbers below are from `checks/regime_generator.out` unless a file is cited.

## Which code produced the v1 artifacts

The v1 result file (`checks/data/alphapulse_results_20250906_133138.json`, see item E) was written
by `comprehensive_validation.py` at commit `7e29554d` (2025-09-06 13:46, "feat: comprehensive
empirical validation and architecture simplification"). That script builds, for each of the
12 scenarios, `MarketDataSimulator(initial_price=50000.0, random_seed=42)` from
`src/alpha_pulse/research/empirical_validation/simulation/market_simulator.py` and calls
`generate_dataset(n_days=...)`. Evidence that this simulator produced the file: the keys of
`regime_analysis` in the result file are exactly the five enum names of that module
(`MarketRegime.BULL`, `.BEAR`, `.SIDEWAYS`, `.HIGH_VOLATILITY`, `.LOW_VOLATILITY`), each with
12 entries (all five regimes occur in every run).

The 6x6 matrix Q of v1 eq. (64) and the 5-state continuous-time chain of v1 eq. (19)–(20) first
appear in `paper.md` in commit `548d622c` (2025-09-06 17:49, "feat(paper): comprehensive
mathematical reconstruction and empirical validation"), which changes only `paper.md`, a second
result JSON, `poetry.lock` and `pyproject.toml`. `git log -S` finds the Q entries in no Python file
in any commit. The six trend×volatility classes of v1 eq. (4) likewise appear only in `paper.md`.

Later changes to `market_simulator.py` (`41341b1b`, `fe532733`, `84c38668`, `d85d3b75`, all
2025-11) are type hints and formatting; the transition matrix and regime parameters are unchanged
(checked by extracting the matrix from `7e29554d` and `d85d3b75`). `comprehensive_validation.py`
was deleted from `main` in `f0709552` (2026-01-03).

## The simulator (latent regime)

`market_simulator.py` @ `7e29554d`:

- 5 states, enum order BULL, BEAR, SIDEWAYS, HIGH_VOLATILITY, LOW_VOLATILITY.
- `transition_matrix` is a 5x5 **one-step transition probability matrix** (rows sum to 1), not a
  generator. `simulate_regime_path` draws the next regime from row *i* with `np.random.choice` once
  per step; the step is `dt = 1/365/24` year = 1 hour. So the regime is a discrete-time Markov chain
  on the hourly grid, started in SIDEWAYS.

  ```
  [0.85, 0.05, 0.05, 0.03, 0.02]  BULL
  [0.03, 0.85, 0.07, 0.03, 0.02]  BEAR
  [0.10, 0.10, 0.70, 0.05, 0.05]  SIDEWAYS
  [0.05, 0.10, 0.10, 0.70, 0.05]  HIGH_VOL
  [0.15, 0.05, 0.15, 0.05, 0.60]  LOW_VOL
  ```

- Stationary distribution (bull, bear, sideways, high-vol, low-vol): 30.12, 32.59, 19.66, 10.70,
  6.93 %. Mean holding times 6.67, 6.67, 3.33, 3.33, 2.50 hours; in stationarity the regime changes
  on 21.3 % of hourly steps (about 1,865 changes per year).
- `logm(P)` is real with non-negative off-diagonal entries (min 0.023184), so P is embeddable:
  P = expm(G dt) with G = logm(P)/dt, exit rates 1,489–4,605 per year. The first-order rates
  (P − I)/dt also form a valid generator, but I + G dt is not a good approximation of expm(G dt)
  at this step (p_ii between 0.60 and 0.85).
- Price model, per step `i` with regime `regimes[i]`: with probability `P(Poisson(λ dt) > 0)` add one
  jump `N(μ_J, σ_J²)` to the log price; then add `[μ − κ (log S − log S_0)] dt + σ √dt ε`. So:
  log-price model, Gaussian log-jumps with support ℝ, **no compensation**, a mean-reversion term
  κ that v1 never mentions, no Itô correction (μ is the log drift). At most one jump per step; the
  dropped probability of ≥2 jumps is ≤ 4.07e-6.
- Regime parameters (μ, σ, κ, λ, μ_J, σ_J): bull (0.15, 0.4, 0.1, 10, 0.02, 0.01), bear (−0.20, 0.6,
  0.15, 15, −0.03, 0.015), sideways (0, 0.3, 0.3, 5, 0, 0.008), high-vol (0.05, 0.8, 0.05, 25, 0,
  0.025), low-vol (0.08, 0.2, 0.2, 2, 0.01, 0.005). The v1 ranges λ ∈ [2, 25], μ_J ∈ [−0.03, 0.02],
  σ_J ∈ [0.005, 0.025] (p. 33) match these.
- After simulation, `comprehensive_validation.modify_data_for_market_condition` rescales the simple
  returns to a target volatility and adds a trend per market condition, then rebuilds prices. The
  regime labels are not changed. The returns the strategies see are therefore an affine transform
  of the model's returns, with one scale per run, not per regime.

## HMM states

No HMM is used anywhere in `comprehensive_validation.py` or in `research/empirical_validation/`.
The production code has several regime models, none run on the synthetic data in v1:

| File @ `7e29554d` | Model | States |
|---|---|---|
| `src/alpha_pulse/ml/regime/hmm_regime_detector.py` | Gaussian HMM (`HMMConfig.n_states = 5`) | labelled BULL, BEAR, SIDEWAYS, CRISIS, RECOVERY |
| `src/alpha_pulse/models/market_regime_hmm.py` | wrapper around the above | `n_states=5` |
| `src/alpha_pulse/risk/market_regime_models.py` (now `risk_management/`) | `hmmlearn` HMM, `n_states=5`; statsmodels Markov switching, `n_regimes=3` | unlabelled |
| `src/alpha_pulse/risk/regime_detector.py` (now `risk_management/`) | GMM `n_components=5`; transition counts, `n_regimes = 5` | RegimeType |
| `src/alpha_pulse/risk/scenario_generators.py` (now `risk_management/scenario_generators_core.py`) | GMM, `n_regimes = 3` ("Bull, Bear, Normal") | unlabelled |
| `src/alpha_pulse/config/regime_parameters.py` | `REGIME_TRANSITION_MATRIX`, 5x5 dict, rows sum to 1, no time unit | BULL, BEAR, SIDEWAYS, CRISIS, RECOVERY |
| `src/alpha_pulse/models/market_regime.py` | `RegimeAnalytics.transition_matrix = zeros((6, 6))` | 6 = the 5 RegimeType labels + UNKNOWN; never filled with Q |

`src/alpha_pulse/config/simulation_parameters.py` has no regime or transition parameters.
`risk/path_simulation.py` has no regime process. None of these is the simulator chain, and the
5-state production label set (with CRISIS, RECOVERY) differs from the simulator's (with HIGH_VOL,
LOW_VOL). The only "6" is the zero placeholder above.

v1 §6.4 (p. 16) numbers:

- "In-sample accuracy 78.4 %, out-of-sample 71.2 %": no code, log or result file in the repository
  produces them. They first appear in `paper.md` at `548d622c`; `git grep` over all commits finds
  them in no `.py`, `.ipynb`, `.log` or `.txt` file (only as unrelated digits inside equity-curve
  CSV values). Unverified.
- "Regime persistence: Bull (85 %), Bear (85 %), Sideways (70 %)" equals `diag(P)[:3]` of the
  simulator: one-hour self-transition probabilities set in code, not HMM estimates.

## ELTRA classes

ELTRA is not implemented (issue #1). `research/empirical_validation/agents/lstm_agent.py` has price,
volatility and confidence heads, no regime head. In `comprehensive_validation.py` the HRL prototype
receives `generate_mock_lstm_signals`, which branches on the **true** simulator label
(`regime == 'bull'`, ...). Because the column holds `MarketRegime` enum members and the comparison
is with strings, every row falls into the final `else` (sideways) branch; the mock signals carry no
regime information. (Reported here; not fixed, it belongs with the HRL items.)

v1 eq. (4) defines six classes {bull, bear, sideways} × {low-vol, high-vol}; v1 §3 lists ELTRA's
output as probabilities over {bull, bear, sideways, high-vol, low-vol}. The simulator's five states
are not a product of trend and volatility (high-vol and low-vol have no trend label; bull, bear,
sideways have no volatility label), so no one-to-one mapping between the two sets exists; any
5→6 or 6→5 map would have to be invented. v2 uses the five simulator states for ELTRA's head and
for S_regime (see `docs/decisions/M2.md`).

## Summary

| Object | Cardinality | Matrix | Time unit | Where |
|---|---|---|---|---|
| Simulator latent regime R_t | 5 | P, one-step probabilities | 1 hour | `market_simulator.py` @ `7e29554d` |
| v1 paper Q | 6 | generator, rates | per year | `paper.md` @ `548d622c` only |
| v1 paper R_t, S_regime | 5 | "Q" | continuous | paper only |
| ELTRA head (v1 eq. 4) | 6 | none | n/a | paper only; not implemented |
| ELTRA head (v2) | 5 = simulator states | none | 1 hour | paper; not implemented |
| Production HMM | 5 (different labels) | estimated | data frequency | `ml/regime/hmm_regime_detector.py`; not used in v1 experiments |

## What would need regeneration

From the frozen code (review plan step 3), not now:

- regime counts per run and overall (v1 p. 24 distribution 34.2/31.8/19.4/8.9/5.7 %: close to the
  stationary distribution of P, differences −1.80 to +1.68 percentage points, but no artifact);
- any HMM/ELTRA classification accuracy (v1 p. 16, 78.4 % / 71.2 %), after fixing the
  HMM-to-simulator state assignment before evaluation.
