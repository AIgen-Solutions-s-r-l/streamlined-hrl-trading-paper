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

- validation-selected checkpoint: D = IS(F) - IS(H) mean 0.664 bp, SD 0.392, n = 5; cost 0.681, timing -0.017; doubled costs 1.320; equal-weight 0.230; mean IS H 37.360, F 38.023
- final checkpoint: D = IS(F) - IS(H) mean 0.620 bp, SD 0.419, n = 5; cost 0.463, timing 0.158; doubled costs 1.090; equal-weight 0.258; mean IS H 37.403, F 38.023

Conditions of section 5.5 and A3 (point values on development data; they decide nothing here):

- n1_completion: True {"parts": {"all": {"holds": true, "h_unfilled": 0.04766233114231138, "twap_unfilled": 0.05044377359205692, "margin": 0.012781442449745543}, "tercile0": {"holds": true, "h_unfilled": 0.12374523657435414, "twap_unfilled": 0.1314251314315297, "margin": 0.017679894857175568}, "tercile1": {"holds": true, "h_unfilled": 0.019382760350353277, "twap_unfilled": 0.020037229313403994, "margin": 0.01065446896305072}, "tercile2": {"holds": true, "h_unfilled": 0.0003132611557849326, "twap_unfilled": 0.0003489812380935925, "margin": 0.01003572008230866}}}
- n2_beats_controls: False {"h": 37.35973412868701, "controls": {"twap": 37.27911101423108, "immediate": 44.88955343596838, "hourly": 41.33184979120168, "passive_first": 30.602247858664235}}
- n3_flat_competent: True {"f": 38.023446456543766, "bound": 41.00702211565419}
- n4_tail: True {"cvar95_h": 292.7355742747686, "cvar95_f": 291.08706813799796}
- n5_cost_not_timing: True {"mean_d_cost": 0.6807267327529715, "mean_d": 0.6637123278567628}
- doubled_costs: True {"mean_d_cost2x": 1.320398990532763}
- mre_reached: False {"mean_d": 0.6637123278567628, "mre": 3.727911101423108}
- beats_fixed_pace: False {"h": 37.35973412868701, "best_fixed": "fixed_m0_p2", "best_fixed_dev_is": 32.32769123974548}

Fits (validation IS: initial, selected, final; against validation TWAP): {"H_r0_s900": {"initial": 41.61227114862219, "selected": 37.77334321463984, "final": 37.77334321463984, "failed": false}, "H_r1_s900": {"initial": 41.61227114862219, "selected": 37.46907304253535, "final": 37.46907304253535, "failed": false}, "H_r2_s900": {"initial": 41.612271152975296, "selected": 37.555800722657835, "final": 38.141367513474, "failed": false}, "F_r0_s900": {"initial": 41.57673222169738, "selected": 37.28323649312472, "final": 37.28323649312472, "failed": false}, "F_r1_s900": {"initial": 41.57673222169738, "selected": 37.60181378157057, "final": 37.60181378157057, "failed": false}, "F_r2_s900": {"initial": 41.57673222169738, "selected": 39.57484166265357, "final": 42.430747278792545, "failed": false}, "H_r1_s0": {"initial": 41.61259863766879, "selected": 37.125669070773654, "final": 37.92573354903693, "failed": false}, "F_r0_s0": {"initial": 41.58156364947487, "selected": 37.09261280569518, "final": 37.09261280569518, "failed": false}, "H_r1_s1": {"initial": 41.61082568476925, "selected": 37.43168421916983, "final": 37.43168421916983, "failed": false}, "F_r0_s1": {"initial": 41.57908184101296, "selected": 36.978958565703984, "final": 36.978958565703984, "failed": false}, "H_r1_s2": {"initial": 41.61265827331122, "selected": 37.489215751421575, "final": 37.489215751421575, "failed": false}, "F_r0_s2": {"initial": 41.57587318502948, "selected": 37.3656840078618, "final": 37.3656840078618, "failed": false}, "H_r1_s3": {"initial": 41.61324635311997, "selected": 37.014918431361764, "final": 37.980209942136455, "failed": false}, "F_r0_s3": {"initial": 41.57797419481817, "selected": 37.33020250505657, "final": 37.33020250505657, "failed": false}, "H_r1_s4": {"initial": 41.612996233636004, "selected": 37.352415129395126, "final": 37.352415129395126, "failed": false}, "F_r0_s4": {"initial": 41.57766949463361, "selected": 37.776811050896356, "final": 37.776811050896356, "failed": false}}

Decisions per day: {"H": {"scheduled": 5784.0, "active": 2561.7008928571427}, "F": {"scheduled": 5760.0, "active": 2551.0714285714284}}. Parameters: {"h_params": 141166, "f_params": 141454, "f_hidden": 77, "ratio": 1.0020401513112223}. Optimizer steps per batch: {"H": {"up0": 16, "lo": 16}, "F": {"f": 16}}.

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
| `shared.lambda_clock` | `hour` | `decision` | yes | applied | applied (same value) |
| `shared.discount` | `gamma` | `gamma` | no | applied | applied (same value) |
| `shared.tuning_seed` | `900` | `900` | no | applied | applied (same value) |
| `shared.validation_controls` | `True` | `True` | no | applied | applied (same value) |
| `shared.fixed_pace` | `True` | `True` | no | applied | applied (same value) |
| `shared.passive` | `True` | `False` | yes | applied | applied (same value) |
| `shared.queue_reset` | `False` | `False` | no | applied | applied (same value) |
| `h.cadences` | `[1]` | `[1]` | no | applied | not applicable: the hierarchy itself |
| `h.upper_hidden` | `[64]` | `[64]` | no | applied | not applicable: the hierarchy itself |
| `h.lower_hidden` | `64` | `64` | no | applied | not applicable: the hierarchy itself |
| `f.hidden` | `matched` | `77` | no | 141166 parameters | 141454 parameters (+0.2%) |
| `f.embedding` | `joint` | `joint` | no | not applicable: a stronger flat challenger | applied |
| `f.compute_matched` | `False` | `False` | no | not applicable: a stronger flat challenger | applied (16 optimizer steps per batch) |
