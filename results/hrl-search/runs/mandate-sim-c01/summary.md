# Mandate task, simulator: exploration summary (full, variant base)

**EXPLORATORY (docs/hrl-search.md, section 2.1): not a finding, not an effect size. Simulator parameters are illustrative and uncalibrated.**

Tape identical for every arm, control and cost condition: True. Complete: True; units (seeds) complete: [0, 1, 2, 3, 4] of [0, 1, 2, 3, 4].

## Controls on the development evaluation set (bp of arrival notional)

| control | IS | IS ex-fee | cost | timing | unfilled before settlement | IS, costs x 2 | IS, equal-weight tape |
|---|---:|---:|---:|---:|---:|---:|---:|
| twap | 37.279 | 37.279 | 35.051 | 2.228 | 5.04 % | 72.330 | 17.338 |
| immediate | 44.890 | 44.890 | 42.967 | 1.923 | 4.43 % | 87.856 | 24.736 |
| hourly | 41.332 | 41.332 | 39.368 | 1.964 | 4.61 % | 80.700 | 21.422 |
| passive_first | 30.602 | 30.602 | 26.240 | 4.362 | 4.72 % | 56.843 | 10.857 |

`MRE_dev` = max(1 bp, 0.10 x 37.279) = **3.728 bp**

## H against F (exploratory, descriptive: no test, no effect size)

D = IS(F) - IS(H), per seed pooled over its parents: mean -0.007 bp, SD 0.312, n = 5; cost part -0.286, timing part 0.280; doubled costs -0.322; equal-weight tape -0.205. Mean IS: H 31.919, F 31.912.

| seed | IS H | IS F | D | D cost | D timing | D costs x 2 | D equal-weight |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 31.695 | 32.076 | 0.381 | -0.101 | 0.482 | 0.284 | -0.023 |
| 1 | 31.912 | 31.886 | -0.026 | -0.280 | 0.254 | -0.196 | -0.062 |
| 2 | 32.252 | 32.018 | -0.234 | -0.436 | 0.201 | -0.923 | -0.465 |
| 3 | 31.554 | 31.775 | 0.221 | 0.311 | -0.090 | 0.576 | 0.081 |
| 4 | 32.180 | 31.805 | -0.375 | -0.927 | 0.552 | -1.353 | -0.556 |

Conditions of section 5.5 (point values on development data; they decide nothing here):

- n1_completion: True {"parts": {"all": true, "tercile0": true, "tercile1": true, "tercile2": true}, "h_unfilled": 0.04541943027816585, "twap_unfilled": 0.050443773584825186}
- n2_beats_controls: False {"h": 31.918696868382142, "controls": {"twap": 37.27911100888666, "immediate": 44.88955342953292, "hourly": 41.33184978527625, "passive_first": 30.602247854277028}}
- n3_flat_competent: True {"f": 31.912020412531138, "bound": 41.00702210977533}
- n4_tail: True {"cvar95_h": 287.2375707599294, "cvar95_f": 286.8604904952686}
- n5_cost_not_timing: False {"mean_d_cost": -0.28644824358109205, "mean_d": -0.006676455851004448}
- doubled_costs: False {"mean_d_cost2x": -0.322379416055918}
- mre_reached: False {"mean_d": -0.006676455851004448, "mre": 3.727911100888666}

Validation IS of every fit: initial policies (update 0; H and F start from different execution paces, review cycle 2, finding 29) and the selected checkpoint: {"initial": {"fit_F_r0_s0": {"0": 41.07222259944776}, "fit_F_r1_s0": {"0": 41.07222259944776}, "fit_F_r1_s1": {"1": 41.068576199850774}, "fit_F_r1_s2": {"2": 41.0639680807215}, "fit_F_r1_s3": {"3": 41.06695636478508}, "fit_F_r1_s4": {"4": 41.06658786362188}, "fit_F_r2_s0": {"0": 41.07222259944776}, "fit_H_r0_s0": {"0": 39.02447216521687}, "fit_H_r1_s0": {"0": 39.02447216521687}, "fit_H_r2_s0": {"0": 39.02447216521687}, "fit_H_r2_s1": {"1": 39.021615360855435}, "fit_H_r2_s2": {"2": 39.024822726079925}, "fit_H_r2_s3": {"3": 39.02431397090391}, "fit_H_r2_s4": {"4": 39.02427166661869}}, "selected": {"fit_F_r0_s0": {"0": 30.265660580361047}, "fit_F_r1_s0": {"0": 30.257760209531483}, "fit_F_r1_s1": {"1": 30.15530084365044}, "fit_F_r1_s2": {"2": 30.277263777779677}, "fit_F_r1_s3": {"3": 29.997946949038898}, "fit_F_r1_s4": {"4": 30.01566466087322}, "fit_F_r2_s0": {"0": 35.30529075650343}, "fit_H_r0_s0": {"0": 32.270352153778475}, "fit_H_r1_s0": {"0": 30.921730761679306}, "fit_H_r2_s0": {"0": 30.715879911828875}, "fit_H_r2_s1": {"1": 30.826476531298614}, "fit_H_r2_s2": {"2": 31.409924114446625}, "fit_H_r2_s3": {"3": 30.254761721803572}, "fit_H_r2_s4": {"4": 31.0913986111381}}}

Decisions per day: {"H": 5784.0, "F": 5760.0}. Parameters: {"h_params": 141166, "f_params": 141454, "f_hidden": 77, "ratio": 1.0020401513112223}. Flags (gross cap bound / non-finite episodes): {"H_s0_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s0_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s0_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s1_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s1_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s1_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s2_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s2_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s2_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s3_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s3_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s3_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s4_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s4_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "H_s4_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s0_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s0_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s0_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s1_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s1_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s1_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s2_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s2_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s2_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s3_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s3_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s3_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s4_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s4_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "F_s4_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}, "twap_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "twap_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "twap_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}, "immediate_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "immediate_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "immediate_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}, "hourly_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "hourly_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "hourly_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}, "passive_first_base": {"gross_bound": 0, "bad": 0, "episodes": 256}, "passive_first_cost2x": {"gross_bound": 0, "bad": 0, "episodes": 256}, "passive_first_ew": {"gross_bound": 0, "bad": 0, "episodes": 256}}.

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
| `h.cadences` | `[1]` | `[1]` | no | applied | not applicable: the hierarchy itself |
| `h.upper_hidden` | `[64]` | `[64]` | no | applied | not applicable: the hierarchy itself |
| `h.lower_hidden` | `64` | `64` | no | applied | not applicable: the hierarchy itself |
| `f.hidden` | `matched` | `77` | no | 141166 parameters | 141454 parameters (+0.2%) |
