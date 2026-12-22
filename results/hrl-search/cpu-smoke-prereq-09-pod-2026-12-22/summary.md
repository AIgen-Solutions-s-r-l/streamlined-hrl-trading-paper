# Mandate task, simulator: exploration summary (smoke, variant base)

**EXPLORATORY (docs/hrl-search.md, section 2.1): not a finding, not an effect size. Simulator parameters are illustrative and uncalibrated. SMOKE RUN: NOT A RESULT.**

Complete: **True**; units (seeds) passing every check: [0, 1] of [0, 1]; tuning seed 900 (not assessed: True).

## Controls (bp of arrival notional)

| control | dev IS | dev cost | dev timing | dev unfilled | dev IS, costs x 2 | dev IS, equal-weight | validation IS |
|---|---:|---:|---:|---:|---:|---:|---:|
| twap | 29.977 | 22.707 | 7.270 | 4.37 % | 52.683 | 59.253 | 41.089 |
| immediate | 28.188 | 31.434 | -3.247 | 3.81 % | 59.622 | 28.176 | 42.493 |
| hourly | 33.939 | 27.125 | 6.814 | 3.98 % | 61.065 | 58.915 | 45.699 |
| passive_first | 23.940 | 14.261 | 9.680 | 4.06 % | 38.201 | 48.770 | 35.222 |
| fixed_m0_p0 | 37.592 | 29.793 | 7.799 | 6.96 % | 67.385 | 77.888 | 42.023 |
| fixed_m0_p1 | 22.467 | 18.663 | 3.804 | 4.44 % | 41.130 | 41.936 | 31.659 |
| fixed_m0_p2 | 16.022 | 15.327 | 0.695 | 3.88 % | 31.349 | 15.383 | 30.001 |
| fixed_m1_p0 | 28.044 | 24.775 | 3.268 | 4.99 % | 52.819 | 53.315 | 36.008 |
| fixed_m1_p1 | 21.547 | 19.889 | 1.658 | 4.09 % | 41.435 | 34.452 | 32.569 |
| fixed_m1_p2 | 16.769 | 16.775 | -0.006 | 3.84 % | 33.545 | 15.845 | 30.941 |
| fixed_m2_p0 | 24.065 | 24.229 | -0.165 | 4.11 % | 48.294 | 35.098 | 35.624 |
| fixed_m2_p1 | 21.481 | 21.934 | -0.452 | 3.89 % | 43.415 | 27.902 | 34.404 |
| fixed_m2_p2 | 18.259 | 18.973 | -0.715 | 3.81 % | 37.232 | 17.302 | 32.591 |

Fixed-pace family: best member on validation fixed_m0_p2 (validation 30.001, dev 16.022 bp); reported, never selected on the development set.

`MRE_dev` = **2.998 bp** (TWAP ex-fee 29.977)

## H against F (exploratory, descriptive: no test, no effect size)

- validation-selected checkpoint: D = IS(F) - IS(H) mean -0.009 bp, SD 0.049, n = 2; cost -0.010, timing 0.001; doubled costs -0.037; equal-weight -0.018; mean IS H 25.949, F 25.940
- final checkpoint: D = IS(F) - IS(H) mean -0.012 bp, SD 0.063, n = 2; cost -0.013, timing 0.001; doubled costs -0.045; equal-weight -0.024; mean IS H 25.974, F 25.961

Conditions of section 5.5 and A3 (point values on development data; they decide nothing here):

- n1_completion: True {"parts": {"all": {"holds": true, "h_unfilled": 0.03813154752016404, "twap_unfilled": 0.04366401928722708, "margin": 0.015532471767063044}, "tercile0": {"holds": true, "h_unfilled": 0.09244715409412095, "twap_unfilled": 0.10879143190535094, "margin": 0.026344277811229985}, "tercile1": {"holds": true, "h_unfilled": 0.03108437103346713, "twap_unfilled": 0.03304564720131353, "margin": 0.011961276167846403}, "tercile2": {"holds": true, "h_unfilled": 0.0, "twap_unfilled": 0.0, "margin": 0.01}}}
- n2_beats_controls: False {"h": 25.949220111824673, "controls": {"twap": 29.976710416178356, "immediate": 28.187716766264288, "hourly": 33.939483601472254, "passive_first": 23.940382554963353}}
- n3_flat_competent: True {"f": 25.939753861427953, "bound": 32.97438145779619}
- n4_tail: True {"cvar95_h": 166.05307374197307, "cvar95_f": 166.0522332985433}
- n5_cost_not_timing: False {"mean_d_cost": -0.01039590724244377, "mean_d": -0.009466250396721776}
- doubled_costs: False {"mean_d_cost2x": -0.03746484788752369}
- mre_reached: False {"mean_d": -0.009466250396721776, "mre": 2.997671041617836}
- beats_fixed_pace: False {"h": 25.949220111824673, "best_fixed": "fixed_m0_p2", "best_fixed_dev_is": 16.02221468681067}

Fits (validation IS: initial, selected, final; against validation TWAP): {"H_r0_s900": {"initial": 40.408821257851045, "selected": 40.40701284515254, "final": 40.40933553446614, "failed": false}, "H_r1_s900": {"initial": 40.408821257851045, "selected": 40.403416443938426, "final": 40.410537985924336, "failed": false}, "H_r2_s900": {"initial": 40.408821257851045, "selected": 40.38801820367126, "final": 40.41095070653621, "failed": false}, "F_r0_s900": {"initial": 40.40526075451099, "selected": 40.39737388700678, "final": 40.39737388700678, "failed": false}, "F_r1_s900": {"initial": 40.40526075451099, "selected": 40.380668836992115, "final": 40.380668836992115, "failed": false}, "F_r2_s900": {"initial": 40.40526075451099, "selected": 40.334145945749, "final": 40.334145945749, "failed": false}, "H_r2_s0": {"initial": 40.40378860001109, "selected": 40.40593478306549, "final": 40.418184379243804, "failed": false}, "F_r2_s0": {"initial": 40.416886807595745, "selected": 40.36874515665082, "final": 40.36874515665082, "failed": false}, "H_r2_s1": {"initial": 40.4079998481894, "selected": 40.444404358526015, "final": 40.47550561654662, "failed": false}, "F_r2_s1": {"initial": 40.409365911474175, "selected": 40.46689950886666, "final": 40.507319906372835, "failed": false}}

Decisions per day: {"H": {"scheduled": 5784.0, "active": 2874.785714285714}, "F": {"scheduled": 5760.0, "active": 2821.3035714285716}}. Parameters: {"h_params": 84718, "f_params": 84341, "f_hidden": 84, "ratio": 0.995549942161052}. Optimizer steps per batch: {"H": {"up0": 2, "lo": 2}, "F": {"f": 2}}.

## Change parity (section 4.4)

| field | programme default | value | changed | H | F |
|---|---|---|---|---|---|
| `shared.inputs` | `feats` | `eltra` | yes | applied | applied (same value) |
| `shared.net` | `gru` | `gru` | no | applied | applied (same value) |
| `shared.reward_timing` | `1.0` | `1.0` | no | applied | applied (same value) |
| `shared.reward_scale` | `10000.0` | `10000.0` | no | applied | applied (same value) |
| `shared.lambda_speed` | `0.0` | `0.0` | no | applied | applied (same value) |
| `shared.lrs` | `[0.0001, 0.0003, 0.001]` | `[0.0001, 0.0003, 0.001]` | no | applied | applied (same value) |
| `shared.fit_hours` | `10000000` | `1344` | yes | applied | applied (same value) |
| `shared.n_envs` | `128` | `4` | yes | applied | applied (same value) |
| `shared.slice_assets` | `0` | `0` | no | applied | applied (same value) |
| `shared.ppo` | `{'gamma': 0.9995, 'gae_lambda': 0.95, 'clip': 0.2, 'vf_coef': 0.5, 'ent_coef': 0.0, 'max_grad_norm': 0.5, 'epochs': 4, 'minibatches': 4, 'hidden': 64, 'reward_scale_portfolio': 100.0, 'reward_scale_execution': 1000.0}` | `{'gamma': 0.9995, 'gae_lambda': 0.95, 'clip': 0.2, 'vf_coef': 0.5, 'ent_coef': 0.0, 'max_grad_norm': 0.5, 'epochs': 1, 'minibatches': 2, 'hidden': 64, 'reward_scale_portfolio': 100.0, 'reward_scale_execution': 1000.0}` | yes | applied | applied (same value) |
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
| `f.compute_matched` | `False` | `False` | no | not applicable: a stronger flat challenger | applied (2 optimizer steps per batch) |
