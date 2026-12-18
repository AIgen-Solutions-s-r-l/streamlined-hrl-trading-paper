# SMOKE RUN: NOT A RESULT

Tiny budget on CPU: this only shows that the pipeline runs end to end. No number here is evidence about any method.

# XL xl2 summary (smoke)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

Mean over units (seed x path set) of the per-unit mean over episodes (episode_cvar95: CVaR over the unit's episodes).

| arm | preset | cadence | condition | units | net_return | max_drawdown | episode_cvar95 | hourly_cvar95 | turnover | is_bps | opp_bps | orders_per_day | decisions_per_day | tracking_gap | gross | ruined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hrl2@h128T72 | m | hourly | base | 4 | 0.003289 | 0.01458 | 0.01575 | 0.00449 | 0.5051 | 8.886 | 0.2746 | 18.69 | 481 | 0.01671 | 0.488 | 0 |
| hrl2@h256T168 | m | hourly | base | 4 | 0.00329 | 0.01457 | 0.01574 | 0.004488 | 0.5048 | 8.872 | 0.2747 | 18.66 | 481 | 0.0167 | 0.4878 | 0 |
| hrl2@h64T24 | m | hourly | base | 4 | 0.003287 | 0.01457 | 0.01574 | 0.004488 | 0.5048 | 8.869 | 0.2745 | 18.69 | 481 | 0.01669 | 0.4877 | 0 |
| hrl2_filter@h64T24 | m | hourly | base | 4 | 0.003292 | 0.01458 | 0.01574 | 0.00449 | 0.505 | 8.875 | 0.2745 | 18.69 | 481 | 0.0167 | 0.4879 | 0 |
| hrl2_no_eltra | m | hourly | base | 4 | 0.003303 | 0.0146 | 0.01576 | 0.004496 | 0.5058 | 8.92 | 0.2757 | 18.62 | 481 | 0.01676 | 0.4888 | 0 |

## Pre-declared contrasts (paired by unit; 95 % t-interval, descriptive)

| a | b | condition | preset | metric | units | mean diff | 95 % interval |
|---|---|---|---|---|---|---|---|
| hrl2@h256T168 | hrl2@h64T24 | base | m | net_return | 4 | +2.5563e-06 | [-6.4239e-06, +1.1536e-05] |
| hrl2@h256T168 | hrl2@h64T24 | base | m | episode_cvar95 | 4 | +3.45e-06 | [-4.7881e-06, +1.1688e-05] |
| hrl2@h64T24 | hrl2_no_eltra | base | m | net_return | 4 | -1.5344e-05 | [-0.00010556, +7.4868e-05] |
| hrl2@h128T72 | hrl2_no_eltra | base | m | net_return | 4 | -1.3875e-05 | [-8.9688e-05, +6.1938e-05] |
| hrl2@h256T168 | hrl2_no_eltra | base | m | net_return | 4 | -1.2787e-05 | [-9.636e-05, +7.0785e-05] |

## Decision latency (batch 1, ['cpu'], microseconds)

- hrl2@h128T72 m/hourly: eoa p50 36 / p99 61 (30,339 params), spa p50 16 / p99 45 (43,949 params)
- hrl2@h256T168 m/hourly: eoa p50 20 / p99 41 (30,339 params), spa p50 13 / p99 38 (43,949 params)
- hrl2@h64T24 m/hourly: eoa p50 19 / p99 42 (30,339 params), spa p50 13 / p99 57 (43,949 params)
- hrl2_filter@h64T24 m/hourly: eoa p50 19 / p99 43 (30,339 params), spa p50 13 / p99 56 (43,949 params)
- hrl2_no_eltra m/hourly: eoa p50 20 / p99 44 (33,027 params), spa p50 16 / p99 44 (97,709 params)

## Throughput (this run's device; rates exclude compilation)

- fit hrl2@h64T24 m/hourly: 768 ticks, 11,584 ticks/s, compile 3.3s
- fit hrl2@h128T72 m/hourly: 768 ticks, 11,221 ticks/s, compile 2.6s
- fit hrl2@h256T168 m/hourly: 768 ticks, 11,672 ticks/s, compile 3.4s
- fit hrl2_no_eltra m/hourly: 768 ticks, 11,012 ticks/s, compile 2.6s
- fit hrl2_filter@h64T24 m/hourly: 768 ticks, 10,444 ticks/s, compile 3.4s
- ELTRA cache train/base/m/h64T24_s0_vol: 7,680 windows, 2,168/s (incl. compile)
- ELTRA cache val/base/m/h64T24_s0_vol: 3,840 windows, 69,040/s (incl. compile)
- ELTRA cache eval0/base/m/h64T24_s0_vol: 3,840 windows, 69,151/s (incl. compile)
- ELTRA cache eval1/base/m/h64T24_s0_vol: 3,840 windows, 69,285/s (incl. compile)
- ELTRA cache train/base/m/h128T72_s0_vol: 7,680 windows, 1,986/s (incl. compile)
- ELTRA cache val/base/m/h128T72_s0_vol: 3,840 windows, 15,611/s (incl. compile)
- ELTRA cache eval0/base/m/h128T72_s0_vol: 3,840 windows, 15,035/s (incl. compile)
- ELTRA cache eval1/base/m/h128T72_s0_vol: 3,840 windows, 17,246/s (incl. compile)
- ELTRA cache train/base/m/h256T168_s0_vol: 7,680 windows, 1,404/s (incl. compile)
- ELTRA cache val/base/m/h256T168_s0_vol: 3,840 windows, 3,816/s (incl. compile)
- ELTRA cache eval0/base/m/h256T168_s0_vol: 3,840 windows, 3,773/s (incl. compile)
- ELTRA cache eval1/base/m/h256T168_s0_vol: 3,840 windows, 3,720/s (incl. compile)
