# XL xl5 summary (full)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

Mean over units (seed x path set) of the per-unit mean over episodes (episode_cvar95: CVaR over the unit's episodes).

| arm | preset | cadence | condition | units | net_return | max_drawdown | episode_cvar95 | hourly_cvar95 | turnover | is_bps | opp_bps | orders_per_day | decisions_per_day | tracking_gap | gross | ruined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flat | l | 5min | base | 15 | -6.849e-06 | 0.002688 | 0.004424 | 0.0001993 | 0.1133 | 0.9225 | 0.003088 | 9.718 | 288 | 0.002643 | 0.02024 | 0 |
| hrl2@h64T24 | l | 5min | base | 15 | 0.0008271 | 0.03444 | 0.05977 | 0.002587 | 0.4317 | 3.571 | 0.1078 | 33.97 | 2.88e+04 | 0.005669 | 0.263 | 0 |
| hrl2_cap@h64T24 | l | 5min | base | 15 | 0.0008732 | 0.0367 | 0.06359 | 0.002756 | 0.4541 | 3.784 | 0.124 | 37.43 | 2.88e+04 | 0.005811 | 0.2806 | 0 |
| hrl3@h64T24 | l | 5min | base | 15 | 0.0007191 | 0.03263 | 0.05673 | 0.002449 | 0.4641 | 4.07 | 0.1528 | 47.05 | 2.881e+04 | 0.00409 | 0.2487 | 0 |

## Pre-declared contrasts (paired by unit; 95 % t-interval, descriptive)

| a | b | condition | preset | metric | units | mean diff | 95 % interval |
|---|---|---|---|---|---|---|---|
| hrl3@h64T24 | hrl2@h64T24 | base | l | net_return | 15 | -0.00010804 | [-0.00050624, +0.00029017] |
| hrl3@h64T24 | hrl2@h64T24 | base | l | decisions_per_day | 15 | +6 | [+6, +6] |
| hrl3@h64T24 | hrl2@h64T24 | base | l | tracking_gap | 15 | -0.0015786 | [-0.0017962, -0.0013611] |

## Decision latency (batch 1, ['NVIDIA GeForce RTX 4090'], microseconds)

- hrl2_cap@h64T24 l/5min: eoa p50 146 / p99 1995 (67,493 params), spa p50 135 / p99 168 (172,045 params)
- hrl3@h64T24 l/5min: eoa p50 138 / p99 422 (30,661 params), spa p50 133 / p99 155 (100,429 params), taa p50 131 / p99 158 (106,891 params)

## Throughput (this run's device; rates exclude compilation)

- fit hrl3@h64T24 l/5min: 9,953,280 ticks, 22,218 ticks/s, compile 22.8s
- fit hrl2_cap@h64T24 l/5min: 9,953,280 ticks, 19,888 ticks/s, compile 22.2s
- fit hrl3@h64T24 l/5min: 9,953,280 ticks, 22,031 ticks/s, compile 22.7s
- fit hrl2_cap@h64T24 l/5min: 9,953,280 ticks, 19,537 ticks/s, compile 26.2s
- fit hrl3@h64T24 l/5min: 4,976,640 ticks, 10,384 ticks/s, compile 22.6s
- fit hrl2_cap@h64T24 l/5min: 4,976,640 ticks, 10,522 ticks/s, compile 22.5s
