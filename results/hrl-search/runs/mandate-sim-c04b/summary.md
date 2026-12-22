# Mandate task, simulator: exploration summary (full, variant base)

**EXPLORATORY (docs/hrl-search.md, section 2.1): not a finding, not an effect size. Simulator parameters are illustrative and uncalibrated.**

Complete: **False**; units (seeds) passing every check: [5, 6, 7, 9] of [5, 6, 7, 8, 9]; tuning seed 900 (not assessed: True).

**Primary aggregates and gates withheld: not every planned artifact passed its checks (invalid_reasons).**

- invalid: fit H_r1_s8: failed ({'train_gross_scaled_episode': 2})
- invalid: fit F_r0_s8: failed ({'train_gross_scaled_episode': 2})

## Controls (bp of arrival notional)

| control | dev IS | dev cost | dev timing | dev unfilled | dev IS, costs x 2 | dev IS, equal-weight | validation IS |
|---|---:|---:|---:|---:|---:|---:|---:|
| twap | 37.279 | 35.051 | 2.228 | 5.04 % | 72.330 | 17.338 | 37.055 |
| immediate | 44.890 | 42.967 | 1.923 | 4.43 % | 87.856 | 24.736 | 43.255 |
| hourly | 41.332 | 39.368 | 1.964 | 4.61 % | 80.700 | 21.422 | 41.235 |
| passive_first | 30.602 | 26.240 | 4.362 | 4.72 % | 56.843 | 10.857 | 30.454 |
| fixed_m0_p0 | 44.944 | 41.386 | 3.559 | 7.56 % | 86.330 | 23.821 | 44.019 |
| fixed_m0_p1 | 34.748 | 30.924 | 3.824 | 5.11 % | 65.673 | 15.391 | 34.007 |
| fixed_m0_p2 | 32.328 | 27.764 | 4.563 | 4.51 % | 60.092 | 11.941 | 30.612 |
| fixed_m1_p0 | 39.307 | 36.778 | 2.529 | 5.67 % | 76.085 | 19.838 | 38.652 |
| fixed_m1_p1 | 35.241 | 32.099 | 3.142 | 4.77 % | 67.340 | 15.536 | 34.438 |
| fixed_m1_p2 | 33.281 | 29.162 | 4.119 | 4.45 % | 62.442 | 12.703 | 31.602 |
| fixed_m2_p0 | 38.243 | 36.179 | 2.064 | 4.80 % | 74.422 | 18.445 | 37.434 |
| fixed_m2_p1 | 36.622 | 34.039 | 2.583 | 4.56 % | 70.661 | 16.468 | 35.621 |
| fixed_m2_p2 | 34.924 | 31.304 | 3.620 | 4.44 % | 66.227 | 14.265 | 33.260 |

Fixed-pace family: best member on validation fixed_m0_p2 (validation 30.612, dev 32.328 bp); reported, never selected on the development set.

`MRE_dev` = **3.728 bp** (TWAP ex-fee 37.279)

## H against F (exploratory, descriptive: no test, no effect size)


**SURVIVOR DIAGNOSTICS: computed on the units that passed every check, a selected subset of the planned comparison; not the cycle's result and not usable for a decision or for power**: units [5, 6, 7, 9], mean D 4.553 bp.

Fits (validation IS: initial, selected, final; against validation TWAP): {"H_r0_s900": {"initial": 41.06079722399101, "selected": 36.92570177508299, "final": 36.92570177508299, "failed": false}, "H_r1_s900": {"initial": 41.06079722399101, "selected": 31.651072394467388, "final": 31.651072394467388, "failed": false}, "H_r2_s900": {"initial": 41.06079722399101, "selected": 35.746390913080695, "final": 36.50031257272962, "failed": false}, "F_r0_s900": {"initial": 41.06557984038578, "selected": 35.7738975689452, "final": 35.7738975689452, "failed": false}, "F_r1_s900": {"initial": 41.06557984038578, "selected": 36.08301421102109, "final": 36.08301421102109, "failed": false}, "F_r2_s900": {"initial": 41.06557984038578, "selected": 40.87195391928456, "final": 42.10448910777668, "failed": false}, "H_r1_s5": {"initial": 41.06289803619033, "selected": 30.58179518336602, "final": 30.58179518336602, "failed": false}, "F_r0_s5": {"initial": 41.06386129172797, "selected": 35.197932879367, "final": 35.197932879367, "failed": false}, "H_r1_s6": {"initial": 41.059107235555636, "selected": 30.682053884756886, "final": 30.682053884756886, "failed": false}, "F_r0_s6": {"initial": 41.05947289345871, "selected": 35.30550266348933, "final": 35.30550266348933, "failed": false}, "H_r1_s7": {"initial": 41.06361991415763, "selected": 31.529701239178728, "final": 31.529701239178728, "failed": false}, "F_r0_s7": {"initial": 41.0635987343561, "selected": 36.572473697104606, "final": 36.572473697104606, "failed": false}, "H_r1_s8": {"initial": 41.059848664668934, "selected": 30.40055349845702, "final": 30.40055349845702, "failed": true}, "F_r0_s8": {"initial": 41.060629823912045, "selected": 33.788444074712025, "final": 33.788444074712025, "failed": true}, "H_r1_s9": {"initial": 41.06468400748292, "selected": 30.326410734463735, "final": 30.326410734463735, "failed": false}, "F_r0_s9": {"initial": 41.06280709096732, "selected": 34.8377444654578, "final": 34.8377444654578, "failed": false}}

Decisions per day: {"H": {"scheduled": 5784.0, "active": 2561.7008928571427}, "F": {"scheduled": 5760.0, "active": 2223.630859375}}. Parameters: {"h_params": 141166, "f_params": 141454, "f_hidden": 77, "ratio": 1.0020401513112223}. Optimizer steps per batch: {"H": {"up0": 16, "lo": 16}, "F": {"f": 16}}.

## Change parity (section 4.4)

| field | programme default | value | changed | H | F |
|---|---|---|---|---|---|
| `shared.inputs` | `feats` | `feats` | no | applied | applied (same value) |
| `shared.net` | `gru` | `gru` | no | applied | applied (same value) |
| `shared.reward_timing` | `1.0` | `1.0` | no | applied | applied (same value) |
| `shared.reward_scale` | `10000.0` | `10000.0` | no | applied | applied (same value) |
| `shared.lambda_speed` | `0.0` | `0.0` | no | applied | applied (same value) |
| `shared.lrs` | `[0.0001, 0.0003, 0.001]` | `[0.0001, 0.0003, 0.001]` | no | applied | applied (same value) |
| `shared.fit_hours` | `10000000` | `10000000` | no | applied | applied (same value) |
| `shared.n_envs` | `128` | `128` | no | applied | applied (same value) |
| `shared.slice_assets` | `0` | `0` | no | applied | applied (same value) |
| `shared.ppo` | `{'gamma': 0.9995, 'gae_lambda': 0.95, 'clip': 0.2, 'vf_coef': 0.5, 'ent_coef': 0.0, 'max_grad_norm': 0.5, 'epochs': 4, 'minibatches': 4, 'hidden': 64, 'reward_scale_portfolio': 100.0, 'reward_scale_execution': 1000.0}` | `{'gamma': 0.9995, 'gae_lambda': 0.95, 'clip': 0.2, 'vf_coef': 0.5, 'ent_coef': 0.0, 'max_grad_norm': 0.5, 'epochs': 4, 'minibatches': 4, 'hidden': 64, 'reward_scale_portfolio': 100.0, 'reward_scale_execution': 1000.0}` | no | applied | applied (same value) |
| `shared.init_pace` | `matched` | `matched` | no | applied | applied (same value) |
| `shared.lambda_clock` | `hour` | `hour` | no | applied | applied (same value) |
| `shared.discount` | `gamma` | `gamma` | no | applied | applied (same value) |
| `shared.tuning_seed` | `900` | `900` | no | applied | applied (same value) |
| `shared.validation_controls` | `True` | `True` | no | applied | applied (same value) |
| `shared.fixed_pace` | `True` | `True` | no | applied | applied (same value) |
| `shared.passive` | `True` | `True` | no | applied | applied (same value) |
| `shared.queue_reset` | `False` | `False` | no | applied | applied (same value) |
| `h.cadences` | `[1]` | `[1]` | no | applied | not applicable: the hierarchy itself |
| `h.upper_hidden` | `[64]` | `[64]` | no | applied | not applicable: the hierarchy itself |
| `h.lower_hidden` | `64` | `64` | no | applied | not applicable: the hierarchy itself |
| `f.hidden` | `matched` | `77` | no | 141166 parameters | 141454 parameters (+0.2%) |
| `f.embedding` | `joint` | `joint` | no | not applicable: a stronger flat challenger | applied |
| `f.compute_matched` | `False` | `False` | no | not applicable: a stronger flat challenger | applied (16 optimizer steps per batch) |
