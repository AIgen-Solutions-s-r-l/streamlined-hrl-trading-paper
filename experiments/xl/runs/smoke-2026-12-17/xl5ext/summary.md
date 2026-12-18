# SMOKE RUN: NOT A RESULT

Tiny budget on CPU: this only shows that the pipeline runs end to end. No number here is evidence about any method.

# XL xl5ext summary (smoke)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

Mean over units (seed x path set) of the per-unit mean over episodes (episode_cvar95: CVaR over the unit's episodes).

| arm | preset | cadence | condition | units | net_return | max_drawdown | episode_cvar95 | hourly_cvar95 | turnover | is_bps | opp_bps | orders_per_day | decisions_per_day | tracking_gap | gross | ruined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flat | l | 5min | base | 4 | 0.001618 | 0.01498 | 0.0184 | 0.004485 | 0.5276 | 7.778 | 0.8072 | 439.6 | 288 | 0.004157 | 0.4985 | 0 |
| hrl2@h64T24 | l | 5min | base | 4 | 0.001883 | 0.01484 | 0.01812 | 0.004456 | 0.5003 | 6.393 | 0.5401 | 72.62 | 2.88e+04 | 0.008923 | 0.4955 | 0 |
| hrl2_cap@h64T24 | l | 5min | base | 4 | 0.001879 | 0.01481 | 0.01808 | 0.004445 | 0.4991 | 6.377 | 0.5363 | 72.34 | 2.88e+04 | 0.008889 | 0.4942 | 0 |
| hrl2_ext@h64T24 | l | 5min | base | 2 | 0.001891 | 0.01486 | 0.01813 | 0.00446 | 0.5009 | 6.4 | 0.5451 | 72.94 | 2.88e+04 | 0.008945 | 0.496 | 0 |
| hrl3@h64T24 | l | 5min | base | 4 | 0.00183 | 0.01489 | 0.01818 | 0.004467 | 0.5093 | 6.448 | 0.5484 | 136.1 | 2.881e+04 | 0.006024 | 0.4964 | 0 |
| hrl3_ext@h64T24 | l | 5min | base | 2 | 0.001834 | 0.01491 | 0.0182 | 0.004474 | 0.51 | 6.499 | 0.5526 | 136.8 | 2.881e+04 | 0.006114 | 0.4972 | 0 |

## Pre-declared contrasts (paired by unit; 95 % t-interval, descriptive)

| a | b | condition | preset | metric | units | mean diff | 95 % interval |
|---|---|---|---|---|---|---|---|
| hrl3_ext@h64T24 | hrl2_ext@h64T24 | base | l | net_return | 2 | -5.7437e-05 | [-0.0002933, +0.00017842] |
| hrl3_ext@h64T24 | hrl2_ext@h64T24 | base | l | decisions_per_day | 2 | +6 | [+6, +6] |
| hrl3_ext@h64T24 | hrl2_ext@h64T24 | base | l | tracking_gap | 2 | -0.0028312 | [-0.0037878, -0.0018746] |
| hrl3_ext@h64T24 | hrl3@h64T24 | base | l | net_return | 2 | +2.55e-06 | [-0.00014262, +0.00014772] |
| hrl2_ext@h64T24 | hrl2@h64T24 | base | l | net_return | 2 | +2.3625e-06 | [-7.8798e-05, +8.3523e-05] |

## Decision latency (batch 1, ['cpu'], microseconds)

- hrl2_ext@h64T24 l/5min: eoa p50 51 / p99 110 (30,661 params), spa p50 16 / p99 42 (100,429 params)
- hrl3_ext@h64T24 l/5min: eoa p50 50 / p99 72 (30,661 params), spa p50 16 / p99 37 (100,429 params), taa p50 16 / p99 40 (106,891 params)

## Throughput (this run's device; rates exclude compilation)

- fit hrl3_ext@h64T24 l/5min: 192 ticks, 364 ticks/s, compile 4.3s
- fit hrl2_ext@h64T24 l/5min: 192 ticks, 396 ticks/s, compile 2.9s
- ELTRA cache train/base/l/h64T24_s0_vol: 19,200 windows, 14,445/s (incl. compile)
