# Mandate task, simulator: exploration summary (full, variant base)

**EXPLORATORY (docs/hrl-search.md, section 2.1): not a finding, not an effect size. Simulator parameters are illustrative and uncalibrated.**

Complete: **True**; units (seeds) passing every check: [0, 1, 2, 3, 4] of [0, 1, 2, 3, 4]; tuning seed 900 (not assessed: True).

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

- validation-selected checkpoint: D = IS(F) - IS(H) mean 0.061 bp, SD 0.342, n = 5; cost 0.046, timing 0.015; doubled costs -0.320; equal-weight -0.184; mean IS H 31.945, F 32.005
- final checkpoint: D = IS(F) - IS(H) mean 0.061 bp, SD 0.342, n = 5; cost 0.046, timing 0.015; doubled costs -0.320; equal-weight -0.184; mean IS H 31.945, F 32.005

Conditions of section 5.5 and A3 (point values on development data; they decide nothing here):

- n1_completion: True {"parts": {"all": {"holds": true, "h_unfilled": 0.04478496983141429, "twap_unfilled": 0.05044377359205692, "margin": 0.01565880376064263}, "tercile0": {"holds": true, "h_unfilled": 0.1195366159922917, "twap_unfilled": 0.1314251314315297, "margin": 0.021888515439238004}, "tercile1": {"holds": true, "h_unfilled": 0.015187753551222956, "twap_unfilled": 0.020037229313403994, "margin": 0.01484947576218104}, "tercile2": {"holds": true, "h_unfilled": 5.619880281444549e-05, "twap_unfilled": 0.0003489812380935925, "margin": 0.010292782435279146}}}
- n2_beats_controls: False {"h": 31.944564265191804, "controls": {"twap": 37.27911101423108, "immediate": 44.88955343596838, "hourly": 41.33184979120168, "passive_first": 30.602247858664235}}
- n3_flat_competent: True {"f": 32.00544043075472, "bound": 41.00702211565419}
- n4_tail: True {"cvar95_h": 286.5664256352894, "cvar95_f": 286.6679147478316}
- n5_cost_not_timing: True {"mean_d_cost": 0.045745974433953764, "mean_d": 0.06087616556291735}
- doubled_costs: False {"mean_d_cost2x": -0.31965151778162665}
- mre_reached: False {"mean_d": 0.06087616556291735, "mre": 3.727911101423108}
- beats_fixed_pace: True {"h": 31.944564265191804, "best_fixed": "fixed_m0_p2", "best_fixed_dev_is": 32.32769123974548}

Fits (validation IS: initial, selected, final; against validation TWAP): {"H_r0_s900": {"initial": 41.067070846864304, "selected": 33.00676012508941, "final": 33.00676012508941, "failed": false}, "H_r1_s900": {"initial": 41.06707084396978, "selected": 30.18958665169715, "final": 30.18958665169715, "failed": false}, "H_r2_s900": {"initial": 41.06707084396978, "selected": 32.08463086427985, "final": 33.1991955676419, "failed": false}, "F_r0_s900": {"initial": 41.06331471553931, "selected": 31.068901315812717, "final": 31.068901315812717, "failed": false}, "F_r1_s900": {"initial": 41.06331471195867, "selected": 30.026506720381704, "final": 30.026506720381704, "failed": false}, "F_r2_s900": {"initial": 41.0633147115244, "selected": 37.98539362994018, "final": 41.58655132701279, "failed": false}, "H_r1_s0": {"initial": 41.061316568216434, "selected": 30.40652070991929, "final": 30.40652070991929, "failed": false}, "F_r1_s0": {"initial": 41.0747981116579, "selected": 29.951467103036254, "final": 29.951467103036254, "failed": false}, "H_r1_s1": {"initial": 41.065818979632546, "selected": 30.07098641902334, "final": 30.07098641902334, "failed": false}, "F_r1_s1": {"initial": 41.06773005575379, "selected": 30.348619020760726, "final": 30.348619020760726, "failed": false}, "H_r1_s2": {"initial": 41.05766832883963, "selected": 30.201608078422908, "final": 30.201608078422908, "failed": false}, "F_r1_s2": {"initial": 41.068876546769275, "selected": 30.62028971354065, "final": 30.62028971354065, "failed": false}, "H_r1_s3": {"initial": 41.05970080734282, "selected": 30.164239034087313, "final": 30.164239034087313, "failed": false}, "F_r1_s3": {"initial": 41.07296601109789, "selected": 30.196723551655033, "final": 30.196723551655033, "failed": false}, "H_r1_s4": {"initial": 41.06443729538212, "selected": 30.037083000606643, "final": 30.037083000606643, "failed": false}, "F_r1_s4": {"initial": 41.075905233347555, "selected": 30.054511745605705, "final": 30.054511745605705, "failed": false}}

Decisions per day: {"H": {"scheduled": 5784.0, "active": 2561.7008928571427}, "F": {"scheduled": 5760.0, "active": 1706.1042410714285}}. Parameters: {"h_params": 84718, "f_params": 84341, "f_hidden": 84, "ratio": 0.995549942161052}. Optimizer steps per batch: {"H": {"up0": 16, "lo": 16}, "F": {"f": 16}}.

## Change parity (section 4.4)

| field | programme default | value | changed | H | F |
|---|---|---|---|---|---|
| `shared.inputs` | `feats` | `eltra` | yes | applied | applied (same value) |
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
| `shared.lambda_clock` | `hour` | `decision` | yes | applied | applied (same value) |
| `shared.discount` | `gamma` | `gamma` | no | applied | applied (same value) |
| `shared.tuning_seed` | `900` | `900` | no | applied | applied (same value) |
| `shared.validation_controls` | `True` | `True` | no | applied | applied (same value) |
| `shared.fixed_pace` | `True` | `True` | no | applied | applied (same value) |
| `shared.passive` | `True` | `True` | no | applied | applied (same value) |
| `shared.queue_reset` | `False` | `False` | no | applied | applied (same value) |
| `h.cadences` | `[1]` | `[1]` | no | applied | not applicable: the hierarchy itself |
| `h.upper_hidden` | `[64]` | `[64]` | no | applied | not applicable: the hierarchy itself |
| `h.lower_hidden` | `64` | `64` | no | applied | not applicable: the hierarchy itself |
| `f.hidden` | `matched` | `84` | no | 84718 parameters | 84341 parameters (-0.4%) |
| `f.embedding` | `joint` | `joint` | no | not applicable: a stronger flat challenger | applied |
| `f.compute_matched` | `False` | `False` | no | not applicable: a stronger flat challenger | applied (16 optimizer steps per batch) |
