# XL xl5ext summary (full)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

Mean over units (seed x path set) of the per-unit mean over episodes (episode_cvar95: CVaR over the unit's episodes).

| arm | preset | cadence | condition | units | net_return | max_drawdown | episode_cvar95 | hourly_cvar95 | turnover | is_bps | opp_bps | orders_per_day | decisions_per_day | tracking_gap | gross | ruined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flat | l | 5min | base | 15 | -6.849e-06 | 0.002688 | 0.004424 | 0.0001993 | 0.1133 | 0.9225 | 0.003088 | 9.718 | 288 | 0.002643 | 0.02024 | 0 |
| hrl2@h64T24 | l | 5min | base | 15 | 0.0008271 | 0.03444 | 0.05977 | 0.002587 | 0.4317 | 3.571 | 0.1078 | 33.97 | 2.88e+04 | 0.005669 | 0.263 | 0 |
| hrl2_cap@h64T24 | l | 5min | base | 15 | 0.0008732 | 0.0367 | 0.06359 | 0.002756 | 0.4541 | 3.784 | 0.124 | 37.43 | 2.88e+04 | 0.005811 | 0.2806 | 0 |
| hrl2_ext@h64T24 | l | 5min | base | 9 | 0.000284 | 0.008517 | 0.01487 | 0.0006399 | 0.1477 | 0.3158 | 0.05741 | 17.03 | 2.88e+04 | 0.004057 | 0.0631 | 0 |
| hrl3@h64T24 | l | 5min | base | 15 | 0.0007191 | 0.03263 | 0.05673 | 0.002449 | 0.4641 | 4.07 | 0.1528 | 47.05 | 2.881e+04 | 0.00409 | 0.2487 | 0 |
| hrl3_ext@h64T24 | l | 5min | base | 9 | 0.0002588 | 0.009295 | 0.01618 | 0.000694 | 0.2103 | 0.9561 | 0.06087 | 31.64 | 2.881e+04 | 0.003481 | 0.06951 | 0 |

## Pre-declared contrasts (paired by unit; 95 % t-interval, descriptive)

| a | b | condition | preset | metric | units | mean diff | 95 % interval |
|---|---|---|---|---|---|---|---|
| hrl3_ext@h64T24 | hrl2_ext@h64T24 | base | l | net_return | 9 | -2.5239e-05 | [-0.00031009, +0.00025961] |
| hrl3_ext@h64T24 | hrl2_ext@h64T24 | base | l | decisions_per_day | 9 | +6 | [+6, +6] |
| hrl3_ext@h64T24 | hrl2_ext@h64T24 | base | l | tracking_gap | 9 | -0.00057694 | [-0.00068249, -0.00047139] |
| hrl3_ext@h64T24 | hrl3@h64T24 | base | l | net_return | 9 | -0.00056938 | [-0.0023911, +0.0012523] |
| hrl2_ext@h64T24 | hrl2@h64T24 | base | l | net_return | 9 | -0.00059696 | [-0.0024576, +0.0012637] |

## Decision latency (batch 1, ['NVIDIA GeForce RTX 4090'], microseconds)

- hrl2_ext@h64T24 l/5min: eoa p50 121 / p99 137 (30,661 params), spa p50 121 / p99 159 (100,429 params)
- hrl3_ext@h64T24 l/5min: eoa p50 122 / p99 147 (30,661 params), spa p50 122 / p99 141 (100,429 params), taa p50 123 / p99 211 (106,891 params)

## Throughput (this run's device; rates exclude compilation)

- fit hrl3_ext@h64T24 l/5min: 10,045,440 ticks, 10,731 ticks/s, compile 24.0s
- fit hrl2_ext@h64T24 l/5min: 10,045,440 ticks, 10,912 ticks/s, compile 18.6s
- fit hrl3_ext@h64T24 l/5min: 10,045,440 ticks, 10,520 ticks/s, compile 22.9s
- fit hrl2_ext@h64T24 l/5min: 10,045,440 ticks, 10,727 ticks/s, compile 19.5s
- fit hrl3_ext@h64T24 l/5min: 10,045,440 ticks, 10,417 ticks/s, compile 21.1s
- fit hrl2_ext@h64T24 l/5min: 10,045,440 ticks, 10,572 ticks/s, compile 19.4s
- ELTRA cache train/base/l/h64T24_s0_vol: 340,992,000 windows, 3,123,824/s (incl. compile)
- ELTRA cache train/base/l/h64T24_s0_vol: 331,776,000 windows, 3,084,008/s (incl. compile)
- ELTRA cache train/base/l/h64T24_s0_vol: 331,776,000 windows, 2,875,721/s (incl. compile)
