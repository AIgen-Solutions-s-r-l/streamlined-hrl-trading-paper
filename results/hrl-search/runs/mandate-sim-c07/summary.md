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

- validation-selected checkpoint: D = IS(F) - IS(H) mean 0.080 bp, SD 0.152, n = 5; cost 0.082, timing -0.002; doubled costs 0.164; equal-weight 0.045; mean IS H 31.750, F 31.831
- final checkpoint: D = IS(F) - IS(H) mean 0.382 bp, SD 0.603, n = 5; cost 0.059, timing 0.322; doubled costs 0.394; equal-weight 0.218; mean IS H 31.796, F 32.178

Conditions of section 5.5 and A3 (point values on development data; they decide nothing here):

- n1_completion: True {"parts": {"all": {"holds": true, "h_unfilled": 0.04493630231582368, "twap_unfilled": 0.05044377359205692, "margin": 0.015507471276233246}, "tercile0": {"holds": true, "h_unfilled": 0.11967277238740198, "twap_unfilled": 0.1314251314315297, "margin": 0.021752359044127728}, "tercile1": {"holds": true, "h_unfilled": 0.015506035352576325, "twap_unfilled": 0.020037229313403994, "margin": 0.01453119396082767}, "tercile2": {"holds": true, "h_unfilled": 5.750593692983551e-05, "twap_unfilled": 0.0003489812380935925, "margin": 0.010291475301163757}}}
- n2_beats_controls: False {"h": 31.750024525090385, "controls": {"twap": 37.27911101423108, "immediate": 44.88955343596838, "hourly": 41.33184979120168, "passive_first": 30.602247858664235}}
- n3_flat_competent: True {"f": 31.830522123821623, "bound": 41.00702211565419}
- n4_tail: True {"cvar95_h": 286.59733643080637, "cvar95_f": 286.7280862630587}
- n5_cost_not_timing: True {"mean_d_cost": 0.08220340759965979, "mean_d": 0.08049759873124174}
- doubled_costs: True {"mean_d_cost2x": 0.16378720278839723}
- mre_reached: False {"mean_d": 0.08049759873124174, "mre": 3.727911101423108}
- beats_fixed_pace: True {"h": 31.750024525090385, "best_fixed": "fixed_m0_p2", "best_fixed_dev_is": 32.32769123974548}

Fits (validation IS: initial, selected, final; against validation TWAP): {"H_r0_s900": {"initial": 41.06079722399101, "selected": 30.161673321138462, "final": 30.276796406665966, "failed": false}, "H_r1_s900": {"initial": 41.06079722399101, "selected": 30.119291326008774, "final": 30.194725321360107, "failed": false}, "H_r2_s900": {"initial": 41.06079722399101, "selected": 30.541755899648642, "final": 34.21845123750026, "failed": false}, "F_r0_s900": {"initial": 41.06557984038578, "selected": 30.11942514959275, "final": 30.799620478850503, "failed": false}, "F_r1_s900": {"initial": 41.06557984038578, "selected": 30.661574368500418, "final": 34.77084832511492, "failed": false}, "F_r2_s900": {"initial": 41.06557984038578, "selected": 42.501573460232585, "final": 43.02662082242758, "failed": false}, "H_r1_s0": {"initial": 41.061135223179875, "selected": 29.92020686890084, "final": 29.92020686890084, "failed": false}, "F_r0_s0": {"initial": 41.07222258126936, "selected": 30.124951974839018, "final": 31.095477330019378, "failed": false}, "H_r1_s1": {"initial": 41.05838626293272, "selected": 30.07566961285324, "final": 30.202602754413363, "failed": false}, "F_r0_s1": {"initial": 41.06857618167398, "selected": 30.075213144643385, "final": 30.0917831232904, "failed": false}, "H_r1_s2": {"initial": 41.0613514248123, "selected": 29.726982144999116, "final": 29.726982144999116, "failed": false}, "F_r0_s2": {"initial": 41.06396806254675, "selected": 30.119191109611307, "final": 30.397330794796158, "failed": false}, "H_r1_s3": {"initial": 41.06171946154218, "selected": 30.099345498543457, "final": 30.186314481542038, "failed": false}, "F_r0_s3": {"initial": 41.066956346609004, "selected": 30.097783801948005, "final": 30.302578656747542, "failed": false}, "H_r1_s4": {"initial": 41.061485423646964, "selected": 29.906659826880475, "final": 29.906659826880475, "failed": false}, "F_r0_s4": {"initial": 41.06658784544597, "selected": 29.96198296771184, "final": 29.96198296771184, "failed": false}}

Decisions per day: {"H": {"scheduled": 5784.0, "active": 2561.7008928571427}, "F": {"scheduled": 5760.0, "active": 1746.6214285714286}}. Parameters: {"h_params": 141166, "f_params": 141454, "f_hidden": 77, "ratio": 1.0020401513112223}. Optimizer steps per batch: {"H": {"up0": 16, "lo": 16}, "F": {"f": 16}}.

## Change parity (section 4.4)

| field | programme default | value | changed | H | F |
|---|---|---|---|---|---|
| `shared.inputs` | `feats` | `feats` | no | applied | applied (same value) |
| `shared.net` | `gru` | `gru` | no | applied | applied (same value) |
| `shared.reward_timing` | `1.0` | `1.0` | no | applied | applied (same value) |
| `shared.reward_scale` | `10000.0` | `10000.0` | no | applied | applied (same value) |
| `shared.lambda_speed` | `0.0` | `0.0` | no | applied | applied (same value) |
| `shared.lrs` | `[0.0001, 0.0003, 0.001]` | `[0.0001, 0.0003, 0.001]` | no | applied | applied (same value) |
| `shared.fit_hours` | `10000000` | `30000000` | yes | applied | applied (same value) |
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
| `f.hidden` | `matched` | `77` | no | 141166 parameters | 141454 parameters (+0.2%) |
| `f.embedding` | `joint` | `joint` | no | not applicable: a stronger flat challenger | applied |
| `f.compute_matched` | `False` | `False` | no | not applicable: a stronger flat challenger | applied (16 optimizer steps per batch) |
