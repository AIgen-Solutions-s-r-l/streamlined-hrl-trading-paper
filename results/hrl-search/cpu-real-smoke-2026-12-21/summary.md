# Mandate task, replay: walk-forward summary (smoke)

**EXPLORATORY (docs/hrl-search.md, section 2.1): not a finding, not an effect size. Binance spot replay of the development period under item B's assumed costs; no price reaction, no passive orders. SMOKE RUN: NOT A RESULT.**

Complete: True; seeds complete over every fold: [0, 1].

## Controls on the folds' test blocks (bp of arrival notional, pooled over the folds)

| control | IS | IS ex-fee | cost | timing | fee | unfilled before settlement | IS, costs x 2 | IS, equal-weight tape | parents scored | excluded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| twap | 25.269 | 15.244 | 35.164 | -9.895 | 10.025 | 22.82 % | 60.433 | -26.650 | 280 | 0 (0.00 %) |
| immediate | 36.953 | 26.936 | 35.135 | 1.819 | 10.018 | 20.29 % | 72.088 | 48.225 | 280 | 0 (0.00 %) |
| hourly | 25.003 | 14.978 | 35.163 | -10.160 | 10.025 | 20.67 % | 60.166 | -25.933 | 280 | 0 (0.00 %) |

`MRE_dev` (replay) = max(1 bp, 0.10 x 15.244) = **1.524 bp**

Per fold (IS, bp):

| fold | episodes | twap | immediate | hourly |
|---:|---:|---:|---:|---:|
| 8 | 2 | 25.269 | 36.953 | 25.003 |

## H against F (exploratory, descriptive: no test, no effect size)

Pooled over the folds: D = IS(F) - IS(H) = 1.044 bp (cost part -0.019, timing part 1.063; doubled costs 1.025; equal-weight tape -1.062). IS: H 35.614, F 36.658.

Fortnightly units (section 5.3's unit; independence assumed, not proven): {"n": 1, "mean": 1.0442427660839684, "sd": NaN, "lower_one_sided": NaN, "ci95": [NaN, NaN]}

| fold | IS H | IS F | D | D cost | D timing | D costs x 2 | D equal-weight |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 35.614 | 36.658 | 1.044 | -0.019 | 1.063 | 1.025 | -1.062 |

Conditions of section 5.5, pooled (point values on development data; they decide nothing):

- n1_completion: True {"parts": {"all": true, "tercile0": true, "tercile1": true, "tercile2": true}, "h_unfilled": 0.20443439694485033, "twap_unfilled": 0.2282326874119762}
- n2_beats_controls: False {"h": 35.61406049990413, "controls": {"twap": 25.26857454453104, "immediate": 36.95349075868577, "hourly": 25.002912752995623}}
- n3_flat_competent: False {"f": 36.658303265988096, "bound": 26.792926886353005}
- n4_tail: False {"cvar95_h": 66.4287577102361, "cvar95_f": 64.46676622390466}
- n5_cost_not_timing: False {"mean_d_cost": -0.0191886310386451, "mean_d": 1.0442427660839684}
- mre_reached: False {"mean_d": 1.0442427660839684, "mre": 1.5243523418219647}

Decisions per day: {"H": 5784.0, "F": 5760.0}. Parameters: {"h_params": 141166, "f_params": 141454, "f_hidden": 77, "ratio": 1.0020401513112223}.

## Change parity (section 4.4)

| field | programme default | value | changed | H | F |
|---|---|---|---|---|---|
| `shared.inputs` | `feats` | `feats` | no | applied | applied (same value) |
| `shared.net` | `gru` | `gru` | no | applied | applied (same value) |
| `shared.reward_timing` | `1.0` | `1.0` | no | applied | applied (same value) |
| `shared.reward_scale` | `10000.0` | `10000.0` | no | applied | applied (same value) |
| `shared.lambda_speed` | `0.0` | `0.0` | no | applied | applied (same value) |
| `shared.lrs` | `[0.0001, 0.0003, 0.001]` | `[0.0001, 0.0003, 0.001]` | no | applied | applied (same value) |
| `shared.fit_hours` | `10000000` | `672` | yes | applied | applied (same value) |
| `shared.n_envs` | `128` | `2` | yes | applied | applied (same value) |
| `shared.slice_assets` | `0` | `0` | no | applied | applied (same value) |
| `shared.ppo` | `{'gamma': 0.9995, 'gae_lambda': 0.95, 'clip': 0.2, 'vf_coef': 0.5, 'ent_coef': 0.0, 'max_grad_norm': 0.5, 'epochs': 4, 'minibatches': 4, 'hidden': 64, 'reward_scale_portfolio': 100.0, 'reward_scale_execution': 1000.0}` | `{'gamma': 0.9995, 'gae_lambda': 0.95, 'clip': 0.2, 'vf_coef': 0.5, 'ent_coef': 0.0, 'max_grad_norm': 0.5, 'epochs': 1, 'minibatches': 2, 'hidden': 64, 'reward_scale_portfolio': 100.0, 'reward_scale_execution': 1000.0}` | yes | applied | applied (same value) |
| `h.cadences` | `[1]` | `[1]` | no | applied | not applicable: the hierarchy itself |
| `h.upper_hidden` | `[64]` | `[64]` | no | applied | not applicable: the hierarchy itself |
| `h.lower_hidden` | `64` | `64` | no | applied | not applicable: the hierarchy itself |
| `f.hidden` | `matched` | `77` | no | 141166 parameters | 141454 parameters (+0.2%) |
