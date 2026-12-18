# SMOKE RUN: NOT A RESULT

Tiny budget on CPU: this only shows that the pipeline runs end to end. No number here is evidence about any method.

# XL xl5 summary (smoke)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

Mean over units (seed x path set) of the per-unit mean over episodes (episode_cvar95: CVaR over the unit's episodes).

| arm | preset | cadence | condition | units | net_return | max_drawdown | episode_cvar95 | hourly_cvar95 | turnover | is_bps | opp_bps | orders_per_day | decisions_per_day | tracking_gap | gross | ruined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flat | l | 5min | base | 4 | 0.001618 | 0.01498 | 0.0184 | 0.004485 | 0.5276 | 7.778 | 0.8072 | 439.6 | 288 | 0.004157 | 0.4985 | 0 |
| hrl2@h64T24 | l | 5min | base | 4 | 0.001883 | 0.01484 | 0.01812 | 0.004456 | 0.5003 | 6.393 | 0.5401 | 72.62 | 2.88e+04 | 0.008923 | 0.4955 | 0 |
| hrl2_cap@h64T24 | l | 5min | base | 4 | 0.001879 | 0.01481 | 0.01808 | 0.004445 | 0.4991 | 6.377 | 0.5363 | 72.34 | 2.88e+04 | 0.008889 | 0.4942 | 0 |
| hrl3@h64T24 | l | 5min | base | 4 | 0.00183 | 0.01489 | 0.01818 | 0.004467 | 0.5093 | 6.448 | 0.5484 | 136.1 | 2.881e+04 | 0.006024 | 0.4964 | 0 |

## Pre-declared contrasts (paired by unit; 95 % t-interval, descriptive)

| a | b | condition | preset | metric | units | mean diff | 95 % interval |
|---|---|---|---|---|---|---|---|
| hrl3@h64T24 | hrl2@h64T24 | base | l | net_return | 4 | -5.3675e-05 | [-0.00011674, +9.3927e-06] |
| hrl3@h64T24 | hrl2@h64T24 | base | l | decisions_per_day | 4 | +6 | [+6, +6] |
| hrl3@h64T24 | hrl2@h64T24 | base | l | tracking_gap | 4 | -0.0028991 | [-0.0030947, -0.0027034] |

## Decision latency (batch 1, ['cpu'], microseconds)

- hrl2_cap@h64T24 l/5min: eoa p50 90 / p99 259 (67,493 params), spa p50 21 / p99 44 (172,045 params)
- hrl3@h64T24 l/5min: eoa p50 49 / p99 81 (30,661 params), spa p50 15 / p99 36 (100,429 params), taa p50 16 / p99 43 (106,891 params)

## Throughput (this run's device; rates exclude compilation)

- fit hrl3@h64T24 l/5min: 768 ticks, 492 ticks/s, compile 3.9s
- fit hrl2_cap@h64T24 l/5min: 768 ticks, 331 ticks/s, compile 3.4s
