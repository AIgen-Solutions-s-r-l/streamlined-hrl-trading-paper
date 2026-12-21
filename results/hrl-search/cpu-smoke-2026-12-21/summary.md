# Mandate task, simulator: exploration summary (smoke, variant base)

**EXPLORATORY (docs/hrl-search.md, section 2.1): not a finding, not an effect size. Simulator parameters are illustrative and uncalibrated. SMOKE RUN: NOT A RESULT.**

Tape identical for every arm, control and cost condition: True. Complete: True; units (seeds) complete: [0, 1] of [0, 1].

## Controls on the development evaluation set (bp of arrival notional)

| control | IS | IS ex-fee | cost | timing | unfilled before settlement | IS, costs x 2 | IS, equal-weight tape |
|---|---:|---:|---:|---:|---:|---:|---:|
| twap | 29.977 | 29.977 | 22.707 | 7.270 | 4.37 % | 52.683 | 59.253 |
| immediate | 28.188 | 28.188 | 31.434 | -3.247 | 3.81 % | 59.622 | 28.176 |
| hourly | 33.939 | 33.939 | 27.125 | 6.814 | 3.98 % | 61.065 | 58.915 |
| passive_first | 23.940 | 23.940 | 14.261 | 9.680 | 4.06 % | 38.201 | 48.770 |

`MRE_dev` = max(1 bp, 0.10 x 29.977) = **2.998 bp**

## H against F (exploratory, descriptive: no test, no effect size)

D = IS(F) - IS(H), per seed pooled over its parents: mean 0.742 bp, SD 0.021, n = 2; cost part 3.358, timing part -2.616; doubled costs 4.114; equal-weight tape -7.830. Mean IS: H 25.205, F 25.947.

| seed | IS H | IS F | D | D cost | D timing | D costs x 2 | D equal-weight |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 25.207 | 25.935 | 0.728 | 3.340 | -2.613 | 4.083 | -7.843 |
| 1 | 25.202 | 25.959 | 0.757 | 3.376 | -2.619 | 4.144 | -7.817 |

Conditions of section 5.5 (point values on development data; they decide nothing here):

- n1_completion: True {"parts": {"all": true, "tercile0": true, "tercile1": true, "tercile2": true}, "h_unfilled": 0.03906256259822542, "twap_unfilled": 0.04366401914978205}
- n2_beats_controls: False {"h": 25.204619782651346, "controls": {"twap": 29.976710321818064, "immediate": 28.187716677535363, "hourly": 33.939483494638, "passive_first": 23.940382479604132}}
- n3_flat_competent: True {"f": 25.94676134150371, "bound": 32.974381353999874}
- n4_tail: True {"cvar95_h": 162.4514033138424, "cvar95_f": 166.04969717869704}
- n5_cost_not_timing: True {"mean_d_cost": 3.3580479294542354, "mean_d": 0.7421415588523654}
- doubled_costs: True {"mean_d_cost2x": 4.113620146341681}
- mre_reached: False {"mean_d": 0.7421415588523654, "mre": 2.9976710321818065}

Validation IS of every fit: initial policies (update 0; H and F start from different execution paces, review cycle 2, finding 29) and the selected checkpoint: {"initial": {"fit_F_r0_s0": {"0": 40.415775574903336}, "fit_F_r1_s0": {"0": 40.415775574903336}, "fit_F_r2_s0": {"0": 40.415775574903336}, "fit_F_r2_s1": {"1": 40.410678881841086}, "fit_H_r0_s0": {"0": 38.11561028079884}, "fit_H_r0_s1": {"1": 38.11065398738489}, "fit_H_r1_s0": {"0": 38.11561028079884}, "fit_H_r2_s0": {"0": 38.11561028079884}}, "selected": {"fit_F_r0_s0": {"0": 40.41544392654417}, "fit_F_r1_s0": {"0": 40.41491923673912}, "fit_F_r2_s0": {"0": 40.410436589838994}, "fit_F_r2_s1": {"1": 40.43802880680061}, "fit_H_r0_s0": {"0": 38.116461632734634}, "fit_H_r0_s1": {"1": 38.115082788798055}, "fit_H_r1_s0": {"0": 38.117836882667}, "fit_H_r2_s0": {"0": 38.123879862014455}}}

Decisions per day: {"H": 5784.0, "F": 5760.0}. Parameters: {"h_params": 141166, "f_params": 141454, "f_hidden": 77, "ratio": 1.0020401513112223}. Flags (gross cap bound / non-finite episodes): {"H_s0_base": {"gross_bound": 0, "bad": 0, "episodes": 4}, "H_s0_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 4}, "H_s0_ew": {"gross_bound": 0, "bad": 0, "episodes": 4}, "H_s1_base": {"gross_bound": 0, "bad": 0, "episodes": 4}, "H_s1_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 4}, "H_s1_ew": {"gross_bound": 0, "bad": 0, "episodes": 4}, "F_s0_base": {"gross_bound": 0, "bad": 0, "episodes": 4}, "F_s0_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 4}, "F_s0_ew": {"gross_bound": 0, "bad": 0, "episodes": 4}, "F_s1_base": {"gross_bound": 0, "bad": 0, "episodes": 4}, "F_s1_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 4}, "F_s1_ew": {"gross_bound": 0, "bad": 0, "episodes": 4}, "twap_base": {"gross_bound": 0, "bad": 0, "episodes": 4}, "twap_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 4}, "twap_ew": {"gross_bound": 0, "bad": 0, "episodes": 4}, "immediate_base": {"gross_bound": 0, "bad": 0, "episodes": 4}, "immediate_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 4}, "immediate_ew": {"gross_bound": 0, "bad": 0, "episodes": 4}, "hourly_base": {"gross_bound": 0, "bad": 0, "episodes": 4}, "hourly_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 4}, "hourly_ew": {"gross_bound": 0, "bad": 0, "episodes": 4}, "passive_first_base": {"gross_bound": 0, "bad": 0, "episodes": 4}, "passive_first_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 4}, "passive_first_ew": {"gross_bound": 0, "bad": 0, "episodes": 4}}.

## Change parity (section 4.4)

| field | programme default | value | changed | H | F |
|---|---|---|---|---|---|
| `shared.inputs` | `feats` | `feats` | no | applied | applied (same value) |
| `shared.net` | `gru` | `gru` | no | applied | applied (same value) |
| `shared.reward_timing` | `1.0` | `1.0` | no | applied | applied (same value) |
| `shared.reward_scale` | `10000.0` | `10000.0` | no | applied | applied (same value) |
| `shared.lambda_speed` | `0.0` | `0.0` | no | applied | applied (same value) |
| `shared.lrs` | `[0.0001, 0.0003, 0.001]` | `[0.0001, 0.0003, 0.001]` | no | applied | applied (same value) |
| `shared.fit_hours` | `10000000` | `1344` | yes | applied | applied (same value) |
| `shared.n_envs` | `128` | `4` | yes | applied | applied (same value) |
| `shared.slice_assets` | `0` | `0` | no | applied | applied (same value) |
| `shared.ppo` | `{'gamma': 0.9995, 'gae_lambda': 0.95, 'clip': 0.2, 'vf_coef': 0.5, 'ent_coef': 0.0, 'max_grad_norm': 0.5, 'epochs': 4, 'minibatches': 4, 'hidden': 64, 'reward_scale_portfolio': 100.0, 'reward_scale_execution': 1000.0}` | `{'gamma': 0.9995, 'gae_lambda': 0.95, 'clip': 0.2, 'vf_coef': 0.5, 'ent_coef': 0.0, 'max_grad_norm': 0.5, 'epochs': 1, 'minibatches': 2, 'hidden': 64, 'reward_scale_portfolio': 100.0, 'reward_scale_execution': 1000.0}` | yes | applied | applied (same value) |
| `h.cadences` | `[1]` | `[1]` | no | applied | not applicable: the hierarchy itself |
| `h.upper_hidden` | `[64]` | `[64]` | no | applied | not applicable: the hierarchy itself |
| `h.lower_hidden` | `64` | `64` | no | applied | not applicable: the hierarchy itself |
| `f.hidden` | `matched` | `77` | no | 141166 parameters | 141454 parameters (+0.2%) |
