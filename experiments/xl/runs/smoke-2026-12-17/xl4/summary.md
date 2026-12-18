# SMOKE RUN: NOT A RESULT

Tiny budget on CPU: this only shows that the pipeline runs end to end. No number here is evidence about any method.

# XL xl4 summary (smoke)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

Mean over units (seed x path set) of the per-unit mean over episodes (episode_cvar95: CVaR over the unit's episodes).

| arm | preset | cadence | condition | units | net_return | max_drawdown | episode_cvar95 | hourly_cvar95 | turnover | is_bps | opp_bps | orders_per_day | decisions_per_day | tracking_gap | gross | ruined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| buy_and_hold | l | 5min | base | 2 | 0.00372 | 0.02968 | 0.03674 | 0.008977 | 0.9995 | 13.24 | 2.251 | 88 | 0 | 0.00858 | 0.9947 | 0 |
| buy_and_hold | l | hourly | base | 2 | 0.003664 | 0.02975 | 0.03641 | 0.008978 | 0.9996 | 13.01 | 2.797 | 83 | 0 | 0.009107 | 0.9943 | 0 |
| buy_and_hold | m | 5min | base | 2 | 0.006537 | 0.02913 | 0.03279 | 0.008987 | 0.9979 | 18.45 | 2.839 | 23.19 | 0 | 0.01096 | 0.9923 | 0 |
| buy_and_hold | m | hourly | base | 2 | 0.0072 | 0.02911 | 0.03227 | 0.008989 | 0.9972 | 13.19 | 1.292 | 20.56 | 0 | 0.01112 | 0.9922 | 0 |
| buy_and_hold | s | 5min | base | 2 | 0.001635 | 0.03375 | 0.03238 | 0.009388 | 1 | 13.56 | -0.2973 | 3.438 | 0 | 0.003198 | 0.9992 | 0 |
| buy_and_hold | s | hourly | base | 2 | 0.002092 | 0.03373 | 0.03241 | 0.009393 | 1 | 9.302 | -0.7562 | 2.375 | 0 | 0.004045 | 0.999 | 0 |
| cash | l | 5min | base | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | l | hourly | base | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | 5min | base | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | hourly | base | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | s | 5min | base | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | s | hourly | base | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| equal_weight | l | 5min | base | 2 | 0.003668 | 0.0297 | 0.03674 | 0.00898 | 1.015 | 13.34 | 2.251 | 120 | 0 | 0.00858 | 0.9946 | 0 |
| equal_weight | l | hourly | base | 2 | 0.003609 | 0.02977 | 0.03641 | 0.008981 | 1.015 | 13.12 | 2.797 | 114.4 | 0 | 0.009107 | 0.9942 | 0 |
| equal_weight | m | 5min | base | 2 | 0.006451 | 0.02918 | 0.03287 | 0.008993 | 1.015 | 18.55 | 2.839 | 32 | 0 | 0.01096 | 0.9923 | 0 |
| equal_weight | m | hourly | base | 2 | 0.007123 | 0.02915 | 0.03233 | 0.008992 | 1.014 | 13.25 | 1.292 | 29.94 | 0 | 0.01112 | 0.9921 | 0 |
| equal_weight | s | 5min | base | 2 | 0.001624 | 0.03372 | 0.03238 | 0.009388 | 1.01 | 13.58 | -0.2972 | 5.125 | 0 | 0.003197 | 0.9992 | 0 |
| equal_weight | s | hourly | base | 2 | 0.00208 | 0.03369 | 0.0324 | 0.009389 | 1.011 | 9.315 | -0.7562 | 4.375 | 0 | 0.004044 | 0.9987 | 0 |
| flat | l | 5min | base | 4 | 0.001618 | 0.01498 | 0.0184 | 0.004485 | 0.5276 | 7.778 | 0.8072 | 439.6 | 288 | 0.004157 | 0.4985 | 0 |
| flat | l | hourly | base | 4 | 0.001882 | 0.01497 | 0.01813 | 0.004486 | 0.5239 | 5.621 | 0.452 | 164.9 | 24 | 0.005019 | 0.4985 | 0 |
| flat | m | 5min | base | 4 | 0.003193 | 0.01475 | 0.0168 | 0.004497 | 0.6309 | 7.976 | 1.668 | 613.2 | 288 | 0.002055 | 0.4979 | 0 |
| flat | m | hourly | base | 4 | 0.003548 | 0.01472 | 0.01637 | 0.004495 | 0.5689 | 5.565 | 0.4207 | 202.3 | 24 | 0.003265 | 0.498 | 0 |
| flat | s | 5min | base | 4 | 0.0006781 | 0.017 | 0.01665 | 0.004702 | 0.7215 | 6.911 | 0.6278 | 570.6 | 288 | 0.0004495 | 0.5001 | 0 |
| flat | s | hourly | base | 4 | 0.001204 | 0.01697 | 0.01592 | 0.004697 | 0.6015 | 2.906 | -0.3177 | 84.97 | 24 | 0.001726 | 0.5001 | 0 |
| hrl2@h64T24 | l | 5min | base | 4 | 0.001883 | 0.01484 | 0.01812 | 0.004456 | 0.5003 | 6.393 | 0.5401 | 72.62 | 2.88e+04 | 0.008923 | 0.4955 | 0 |
| hrl2@h64T24 | l | hourly | base | 4 | 0.001632 | 0.01467 | 0.01773 | 0.004441 | 0.4986 | 8.952 | 0.06643 | 74.88 | 2401 | 0.01867 | 0.4851 | 0 |
| hrl2@h64T24 | m | 5min | base | 4 | 0.003445 | 0.01471 | 0.01661 | 0.004504 | 0.5061 | 7.431 | 0.9704 | 18.69 | 5761 | 0.007455 | 0.4985 | 0 |
| hrl2@h64T24 | m | hourly | base | 4 | 0.003295 | 0.01459 | 0.01576 | 0.004495 | 0.5056 | 8.893 | 0.2742 | 18.66 | 481 | 0.01675 | 0.4886 | 0 |
| hrl2@h64T24 | s | 5min | base | 4 | 0.0008358 | 0.01703 | 0.01646 | 0.004705 | 0.5065 | 5.554 | 0.00612 | 3.938 | 1153 | 0.004612 | 0.5007 | 0 |
| hrl2@h64T24 | s | hourly | base | 4 | 0.001176 | 0.01683 | 0.01545 | 0.004693 | 0.5059 | 2.138 | -0.05359 | 3.938 | 97 | 0.01479 | 0.4901 | 0 |
| ma_10_50 | l | 5min | base | 2 | 0.000494 | 0.008389 | 0.009967 | 0.002509 | 3.704 | 30.41 | 1.453 | 1305 | 0 | 0.004075 | 0.2338 | 0 |
| ma_10_50 | l | hourly | base | 2 | 0.0007043 | 0.008357 | 0.009583 | 0.002456 | 3.659 | 28.63 | 1.469 | 1281 | 0 | 0.004817 | 0.2338 | 0 |
| ma_10_50 | m | 5min | base | 2 | 0.0009467 | 0.008966 | 0.01103 | 0.002653 | 3.532 | 32.73 | 1.744 | 289.1 | 0 | 0.00614 | 0.2584 | 0 |
| ma_10_50 | m | hourly | base | 2 | 0.001759 | 0.008836 | 0.01073 | 0.002646 | 3.504 | 26.37 | 0.08104 | 284.5 | 0 | 0.007237 | 0.2588 | 0 |
| ma_10_50 | s | 5min | base | 2 | -0.00158 | 0.01062 | 0.01478 | 0.002712 | 4.579 | 33.31 | 0.1005 | 49.88 | 0 | 0.001033 | 0.2251 | 0 |
| ma_10_50 | s | hourly | base | 2 | -0.000477 | 0.01043 | 0.01403 | 0.00262 | 4.318 | 22.5 | -0.147 | 49.12 | 0 | 0.002172 | 0.2243 | 0 |
| ma_5_20 | l | 5min | base | 2 | -0.002746 | 0.01011 | 0.01306 | 0.002757 | 5.739 | 47.9 | 1.636 | 1336 | 0 | 0.006905 | 0.2291 | 0 |
| ma_5_20 | l | hourly | base | 2 | -0.002672 | 0.01016 | 0.01263 | 0.002749 | 5.67 | 46.77 | 2.178 | 1293 | 0 | 0.008344 | 0.2293 | 0 |
| ma_5_20 | m | 5min | base | 2 | -0.002128 | 0.01074 | 0.01345 | 0.002862 | 5.439 | 41.64 | 0.4007 | 285 | 0 | 0.009421 | 0.2436 | 0 |
| ma_5_20 | m | hourly | base | 2 | -0.002247 | 0.01094 | 0.01279 | 0.002933 | 5.365 | 42.45 | 0.2965 | 276.4 | 0 | 0.01127 | 0.2436 | 0 |
| ma_5_20 | s | 5min | base | 2 | -0.004004 | 0.01157 | 0.01567 | 0.003142 | 6.986 | 37.57 | -0.1002 | 51.75 | 0 | 0.00112 | 0.2254 | 0 |
| ma_5_20 | s | hourly | base | 2 | -0.003779 | 0.01154 | 0.0145 | 0.003036 | 6.653 | 36.62 | -1.736 | 50.06 | 0 | 0.002731 | 0.2245 | 0 |
| mean_reversion_z2 | l | 5min | base | 2 | -0.001867 | 0.005863 | 0.008144 | 0.001697 | 0.8814 | 7.042 | -0.2083 | 170.7 | 0 | 0.001592 | 0.1568 | 0 |
| mean_reversion_z2 | l | hourly | base | 2 | -0.002011 | 0.005959 | 0.008208 | 0.001732 | 0.8864 | 8.496 | -0.3078 | 163.1 | 0 | 0.001879 | 0.1566 | 0 |
| mean_reversion_z2 | m | 5min | base | 2 | -0.0006618 | 0.005469 | 0.006127 | 0.001595 | 0.8614 | 3.322 | 0.1636 | 32.75 | 0 | 0.001661 | 0.1482 | 0 |
| mean_reversion_z2 | m | hourly | base | 2 | -0.001152 | 0.005732 | 0.007335 | 0.00162 | 0.845 | 6.83 | 0.5451 | 31.5 | 0 | 0.001955 | 0.1481 | 0 |
| mean_reversion_z2 | s | 5min | base | 2 | 0.0008038 | 0.006616 | 0.0057 | 0.001996 | 1.192 | 7.96 | 0.04059 | 7.5 | 0 | 0.0006458 | 0.1842 | 0 |
| mean_reversion_z2 | s | hourly | base | 2 | 0.0009517 | 0.006667 | 0.005445 | 0.002005 | 1.192 | 6.268 | 0.05843 | 7.125 | 0 | 0.0006588 | 0.1842 | 0 |
| momentum_12h | l | 5min | base | 2 | 0.00149 | 0.006114 | 0.006378 | 0.001885 | 1.541 | 13.16 | 0.2584 | 414.8 | 0 | 0.002235 | 0.1702 | 0 |
| momentum_12h | l | hourly | base | 2 | 0.001434 | 0.006329 | 0.006688 | 0.001914 | 1.531 | 13.6 | 0.381 | 403.7 | 0 | 0.002494 | 0.1704 | 0 |
| momentum_12h | m | 5min | base | 2 | 0.001283 | 0.006331 | 0.006645 | 0.001855 | 1.502 | 17.09 | -0.2934 | 85.19 | 0 | 0.003091 | 0.1757 | 0 |
| momentum_12h | m | hourly | base | 2 | 0.001918 | 0.006336 | 0.005789 | 0.001869 | 1.497 | 11.92 | -0.9131 | 82.81 | 0 | 0.003455 | 0.1747 | 0 |
| momentum_12h | s | 5min | base | 2 | -0.0006541 | 0.008106 | 0.01092 | 0.002238 | 1.688 | 11.3 | 0.007623 | 14.25 | 0 | 0.0005369 | 0.1576 | 0 |
| momentum_12h | s | hourly | base | 2 | -0.0004944 | 0.008002 | 0.01135 | 0.002202 | 1.625 | 8.331 | 0.05468 | 13.5 | 0 | 0.0007755 | 0.1578 | 0 |
| random | l | 5min | base | 2 | 0.0001326 | 0.003094 | 0.003644 | 0.0009441 | 0.23 | 1.496 | 0.01287 | 84.88 | 0 | 0.0004336 | 0.09619 | 0 |
| random | l | hourly | base | 2 | 8.661e-05 | 0.003133 | 0.00374 | 0.0009551 | 0.2287 | 1.926 | -0.0195 | 84.88 | 0 | 0.0004582 | 0.09564 | 0 |
| random | m | 5min | base | 2 | 0.0002292 | 0.003156 | 0.003534 | 0.0009188 | 0.2538 | 1.33 | 0.07401 | 18.62 | 0 | 0.0004167 | 0.09784 | 0 |
| random | m | hourly | base | 2 | 6.01e-05 | 0.003186 | 0.003515 | 0.0009116 | 0.2489 | 1.617 | 0.2096 | 18.62 | 0 | 0.0005205 | 0.09517 | 0 |
| random | s | 5min | base | 2 | -0.001813 | 0.007013 | 0.008743 | 0.001702 | 0.3552 | 1.064 | 0 | 5 | 0 | 0.0004827 | 0.132 | 0 |
| random | s | hourly | base | 2 | -0.001804 | 0.00713 | 0.009108 | 0.001712 | 0.3553 | 0.9816 | 0 | 5 | 0 | 0.0004812 | 0.132 | 0 |

## Pre-declared contrasts (paired by unit; 95 % t-interval, descriptive)

| a | b | condition | preset | metric | units | mean diff | 95 % interval |
|---|---|---|---|---|---|---|---|
| hrl2 5min | hrl2 hourly | base | s | is_bps | 4 | +3.416 | [-0.82685, +7.6589] |
| hrl2 5min | hrl2 hourly | base | s | net_return | 4 | -0.00033997 | [-0.00076165, +8.171e-05] |
| hrl2 5min | hrl2 hourly | base | m | is_bps | 4 | -1.4615 | [-4.2399, +1.3168] |
| hrl2 5min | hrl2 hourly | base | m | net_return | 4 | +0.00015028 | [-0.00015017, +0.00045073] |
| hrl2 5min | hrl2 hourly | base | l | is_bps | 4 | -2.5587 | [-3.4051, -1.7124] |
| hrl2 5min | hrl2 hourly | base | l | net_return | 4 | +0.00025129 | [+9.7413e-05, +0.00040516] |

## Decision latency (batch 1, ['cpu'], microseconds)

- flat l/5min: flat p50 26 / p99 46 (388,299 params)
- flat l/hourly: flat p50 25 / p99 42 (369,035 params)
- flat m/5min: flat p50 16 / p99 30 (101,419 params)
- flat m/hourly: flat p50 15 / p99 29 (97,515 params)
- flat s/5min: flat p50 13 / p99 34 (44,043 params)
- flat s/hourly: flat p50 14 / p99 27 (43,211 params)
- hrl2@h64T24 l/5min: eoa p50 49 / p99 74 (30,661 params), spa p50 16 / p99 30 (100,429 params)
- hrl2@h64T24 l/hourly: eoa p50 48 / p99 70 (30,339 params), spa p50 15 / p99 34 (100,429 params)
- hrl2@h64T24 m/5min: eoa p50 20 / p99 40 (30,661 params), spa p50 15 / p99 36 (43,949 params)
- hrl2@h64T24 m/hourly: eoa p50 19 / p99 37 (30,339 params), spa p50 13 / p99 27 (43,949 params)
- hrl2@h64T24 s/5min: eoa p50 14 / p99 34 (30,661 params), spa p50 13 / p99 27 (32,653 params)
- hrl2@h64T24 s/hourly: eoa p50 14 / p99 30 (30,339 params), spa p50 11 / p99 31 (32,653 params)

## Throughput (this run's device; rates exclude compilation)

- fit hrl2@h64T24 s/hourly: 768 ticks, 19,053 ticks/s, compile 3.4s
- fit flat s/hourly: 768 ticks, 26,924 ticks/s, compile 2.5s
- fit hrl2@h64T24 s/5min: 768 ticks, 2,504 ticks/s, compile 3.6s
- fit flat s/5min: 768 ticks, 4,770 ticks/s, compile 2.1s
- fit hrl2@h64T24 m/hourly: 768 ticks, 11,833 ticks/s, compile 2.7s
- fit flat m/hourly: 768 ticks, 18,737 ticks/s, compile 1.9s
- fit hrl2@h64T24 m/5min: 768 ticks, 1,360 ticks/s, compile 3.1s
- fit flat m/5min: 768 ticks, 4,102 ticks/s, compile 2.2s
- fit hrl2@h64T24 l/hourly: 768 ticks, 4,929 ticks/s, compile 3.8s
- fit flat l/hourly: 768 ticks, 10,300 ticks/s, compile 2.1s
- fit hrl2@h64T24 l/5min: 768 ticks, 489 ticks/s, compile 4.2s
- fit flat l/5min: 768 ticks, 2,818 ticks/s, compile 2.5s
- ELTRA cache train/base/s/h64T24_s0_vol: 768 windows, 37,897/s (incl. compile)
- ELTRA cache eval0/base/s/h64T24_s0_vol: 768 windows, 36,838/s (incl. compile)
- ELTRA cache eval1/base/s/h64T24_s0_vol: 768 windows, 39,472/s (incl. compile)
- ELTRA cache train/base/l/h64T24_s0_vol: 19,200 windows, 89,501/s (incl. compile)
- ELTRA cache eval0/base/l/h64T24_s0_vol: 19,200 windows, 88,855/s (incl. compile)
- ELTRA cache eval1/base/l/h64T24_s0_vol: 19,200 windows, 94,797/s (incl. compile)
