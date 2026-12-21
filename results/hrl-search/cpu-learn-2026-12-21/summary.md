# Mandate task, simulator: exploration summary (learn, variant easy)

**EXPLORATORY (docs/hrl-search.md, section 2.1): not a finding, not an effect size. Simulator parameters are illustrative and uncalibrated.**

Tape identical for every arm, control and cost condition: True. Complete: True; units (seeds) complete: [0] of [0].

## Controls on the development evaluation set (bp of arrival notional)

| control | IS | IS ex-fee | cost | timing | unfilled before settlement | IS, costs x 2 | IS, equal-weight tape |
|---|---:|---:|---:|---:|---:|---:|---:|
| twap | 17.689 | 17.689 | 17.555 | 0.135 | 0.00 % | 35.244 | 16.537 |
| immediate | 645.904 | 645.904 | 645.932 | -0.028 | 0.00 % | 1291.836 | 617.067 |
| hourly | 173.661 | 173.661 | 173.620 | 0.041 | 0.00 % | 347.281 | 157.169 |
| passive_first | -0.117 | -0.117 | -0.223 | 0.105 | 0.00 % | -0.340 | 0.902 |

`MRE_dev` = max(1 bp, 0.10 x 17.689) = **1.769 bp**

## H against F (exploratory, descriptive: no test, no effect size)

D = IS(F) - IS(H), per seed pooled over its parents: mean -0.143 bp, SD n/a, n = 1; cost part -0.062, timing part -0.082; doubled costs -0.125; equal-weight tape -0.252. Mean IS: H 0.438, F 0.294.

| seed | IS H | IS F | D | D cost | D timing | D costs x 2 | D equal-weight |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.438 | 0.294 | -0.143 | -0.062 | -0.082 | -0.125 | -0.252 |

Conditions of section 5.5 (point values on development data; they decide nothing here):

- n1_completion: True {"parts": {"all": true, "tercile0": true, "tercile1": true, "tercile2": true}, "h_unfilled": 0.0, "twap_unfilled": 0.0}
- n2_beats_controls: False {"h": 0.43763841625417776, "controls": {"twap": 17.689104736007643, "immediate": 645.9039689276265, "hourly": 173.66073002562752, "passive_first": -0.11742901754880776}}
- n3_flat_competent: True {"f": 0.29420079102032337, "bound": 19.45801520960841}
- n4_tail: False {"cvar95_h": 5.315528950826899, "cvar95_f": 3.50465187570887}
- n5_cost_not_timing: True {"mean_d_cost": -0.06159248171050763, "mean_d": -0.1434376252338544}
- doubled_costs: False {"mean_d_cost2x": -0.1247865172901933}
- mre_reached: False {"mean_d": -0.1434376252338544, "mre": 1.7689104736007644}

Validation IS of every fit: initial policies (update 0; H and F start from different execution paces, review cycle 2, finding 29) and the selected checkpoint: {"initial": {"fit_F_r0_s0": {"0": 222.7035403775342}, "fit_H_r0_s0": {"0": 88.3549671913442}}, "selected": {"fit_F_r0_s0": {"0": 0.46390473461015086}, "fit_H_r0_s0": {"0": 0.7622611033394804}}}

Decisions per day: {"H": 1176.0, "F": 1152.0}. Parameters: {"h_params": 78670, "f_params": 77950, "f_hidden": 85, "ratio": 0.9908478454302784}. Flags (gross cap bound / non-finite episodes): {"H_s0_base": {"gross_bound": 0, "bad": 0, "episodes": 64}, "H_s0_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 64}, "H_s0_ew": {"gross_bound": 0, "bad": 0, "episodes": 64}, "F_s0_base": {"gross_bound": 0, "bad": 0, "episodes": 64}, "F_s0_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 64}, "F_s0_ew": {"gross_bound": 0, "bad": 0, "episodes": 64}, "twap_base": {"gross_bound": 0, "bad": 0, "episodes": 64}, "twap_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 64}, "twap_ew": {"gross_bound": 0, "bad": 0, "episodes": 64}, "immediate_base": {"gross_bound": 0, "bad": 0, "episodes": 64}, "immediate_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 64}, "immediate_ew": {"gross_bound": 0, "bad": 0, "episodes": 64}, "hourly_base": {"gross_bound": 0, "bad": 0, "episodes": 64}, "hourly_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 64}, "hourly_ew": {"gross_bound": 0, "bad": 0, "episodes": 64}, "passive_first_base": {"gross_bound": 0, "bad": 0, "episodes": 64}, "passive_first_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 64}, "passive_first_ew": {"gross_bound": 0, "bad": 0, "episodes": 64}}.

## Change parity (section 4.4)

| field | programme default | value | changed | H | F |
|---|---|---|---|---|---|
| `shared.inputs` | `feats` | `feats` | no | applied | applied (same value) |
| `shared.net` | `gru` | `gru` | no | applied | applied (same value) |
| `shared.reward_timing` | `1.0` | `1.0` | no | applied | applied (same value) |
| `shared.reward_scale` | `10000.0` | `10000.0` | no | applied | applied (same value) |
| `shared.lambda_speed` | `0.0` | `0.0` | no | applied | applied (same value) |
| `shared.lrs` | `[0.0001, 0.0003, 0.001]` | `[0.001]` | yes | applied | applied (same value) |
| `shared.fit_hours` | `10000000` | `307200` | yes | applied | applied (same value) |
| `shared.n_envs` | `128` | `16` | yes | applied | applied (same value) |
| `shared.slice_assets` | `0` | `0` | no | applied | applied (same value) |
| `shared.ppo` | `{'gamma': 0.9995, 'gae_lambda': 0.95, 'clip': 0.2, 'vf_coef': 0.5, 'ent_coef': 0.0, 'max_grad_norm': 0.5, 'epochs': 4, 'minibatches': 4, 'hidden': 64, 'reward_scale_portfolio': 100.0, 'reward_scale_execution': 1000.0}` | `{'gamma': 0.9995, 'gae_lambda': 0.95, 'clip': 0.2, 'vf_coef': 0.5, 'ent_coef': 0.0, 'max_grad_norm': 0.5, 'epochs': 4, 'minibatches': 4, 'hidden': 64, 'reward_scale_portfolio': 100.0, 'reward_scale_execution': 1000.0}` | no | applied | applied (same value) |
| `h.cadences` | `[1]` | `[1]` | no | applied | not applicable: the hierarchy itself |
| `h.upper_hidden` | `[64]` | `[64]` | no | applied | not applicable: the hierarchy itself |
| `h.lower_hidden` | `64` | `64` | no | applied | not applicable: the hierarchy itself |
| `f.hidden` | `matched` | `85` | no | 78670 parameters | 77950 parameters (-0.9%) |
