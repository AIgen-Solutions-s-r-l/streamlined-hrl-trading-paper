# XL xl4 summary (full)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

Mean over units (seed x path set) of the per-unit mean over episodes (episode_cvar95: CVaR over the unit's episodes).

| arm | preset | cadence | condition | units | net_return | max_drawdown | episode_cvar95 | hourly_cvar95 | turnover | is_bps | opp_bps | orders_per_day | decisions_per_day | tracking_gap | gross | ruined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| buy_and_hold | l | 5min | base | 3 | 0.002795 | 0.1251 | 0.2115 | 0.009776 | 1.002 | 11.53 | 0.8281 | 5.8 | 0 | 0.003734 | 0.9992 | 0 |
| buy_and_hold | l | hourly | base | 3 | 0.002671 | 0.1252 | 0.2119 | 0.009784 | 1.003 | 12.95 | 0.769 | 5.548 | 0 | 0.003782 | 0.9996 | 0 |
| buy_and_hold | m | 5min | base | 3 | 0.001352 | 0.1308 | 0.215 | 0.01011 | 1.003 | 11.29 | 1.274 | 1.493 | 0 | 0.003802 | 0.999 | 0 |
| buy_and_hold | m | hourly | base | 3 | 0.001236 | 0.1309 | 0.2153 | 0.01012 | 1.004 | 12.78 | 1.027 | 1.404 | 0 | 0.003874 | 0.9994 | 0 |
| buy_and_hold | s | 5min | base | 3 | 3.357e-05 | 0.1365 | 0.2254 | 0.01022 | 1.003 | 7.588 | 0.053 | 0.2042 | 0 | 0.002477 | 0.9994 | 0 |
| buy_and_hold | s | hourly | base | 3 | -0.0001285 | 0.1366 | 0.2259 | 0.01024 | 1.004 | 8.941 | 0.2527 | 0.167 | 0 | 0.002532 | 1 | 0 |
| cash | l | 5min | base | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | l | hourly | base | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | 5min | base | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | hourly | base | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | s | 5min | base | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | s | hourly | base | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| equal_weight | l | 5min | base | 3 | 0.002612 | 0.1252 | 0.2129 | 0.009778 | 1.455 | 14.56 | 0.8294 | 67.26 | 0 | 0.003735 | 0.9995 | 0 |
| equal_weight | l | hourly | base | 3 | 0.002483 | 0.1252 | 0.2132 | 0.009781 | 1.455 | 16 | 0.7691 | 67.02 | 0 | 0.003782 | 0.9995 | 0 |
| equal_weight | m | 5min | base | 3 | 0.001182 | 0.1309 | 0.2168 | 0.01011 | 1.486 | 13.37 | 1.277 | 19.3 | 0 | 0.003806 | 0.9994 | 0 |
| equal_weight | m | hourly | base | 3 | 0.001055 | 0.131 | 0.217 | 0.01012 | 1.486 | 14.92 | 1.027 | 19.22 | 0 | 0.003875 | 0.9994 | 0 |
| equal_weight | s | 5min | base | 3 | 0.0001322 | 0.1365 | 0.2264 | 0.01023 | 1.361 | 8.089 | 0.05654 | 3.982 | 0 | 0.00248 | 0.9999 | 0 |
| equal_weight | s | hourly | base | 3 | -3.618e-05 | 0.1366 | 0.2266 | 0.01023 | 1.362 | 9.454 | 0.2527 | 3.951 | 0 | 0.002533 | 0.9999 | 0 |
| flat | l | 5min | base | 15 | -6.849e-06 | 0.002688 | 0.004424 | 0.0001993 | 0.1133 | 0.9225 | 0.003088 | 9.718 | 288 | 0.002643 | 0.02024 | 0 |
| flat | l | hourly | base | 15 | 0.0003538 | 0.02042 | 0.03565 | 0.00152 | 0.3837 | 3.115 | 0.01161 | 28.44 | 24 | 0.003588 | 0.1553 | 0 |
| flat | m | 5min | base | 15 | -3.331e-05 | 0.002564 | 0.004419 | 0.000187 | 0.1161 | 0.8528 | 0.008096 | 5.238 | 288 | 0.000655 | 0.01834 | 0 |
| flat | m | hourly | base | 15 | 6.608e-05 | 0.01625 | 0.02773 | 0.001187 | 0.5147 | 2.574 | 0.01766 | 69.42 | 24 | 0.0009101 | 0.1169 | 0 |
| flat | s | 5min | base | 15 | -0.0003847 | 0.002929 | 0.005457 | 0.000203 | 1.632 | 3.967 | 0.03167 | 160.5 | 288 | 0.0001396 | 0.01842 | 0 |
| flat | s | hourly | base | 15 | -0.0001571 | 0.008473 | 0.01571 | 0.0006081 | 1.075 | 1.834 | 0.001406 | 67.56 | 24 | 0.0002453 | 0.05621 | 0 |
| hrl2@h64T24 | l | 5min | base | 15 | 0.0008271 | 0.03444 | 0.05977 | 0.002587 | 0.4317 | 3.571 | 0.1078 | 33.97 | 2.88e+04 | 0.005669 | 0.263 | 0 |
| hrl2@h64T24 | l | hourly | base | 15 | 0.0008187 | 0.03593 | 0.06247 | 0.002698 | 0.4619 | 4.149 | 0.0297 | 31.46 | 2401 | 0.005378 | 0.2744 | 0 |
| hrl2@h64T24 | m | 5min | base | 15 | 0.0005408 | 0.03978 | 0.0665 | 0.002947 | 0.6231 | 3.335 | 0.04043 | 17.53 | 5761 | 0.004134 | 0.291 | 0 |
| hrl2@h64T24 | m | hourly | base | 15 | 0.000299 | 0.02346 | 0.0398 | 0.001742 | 0.4395 | 2.668 | 0.02833 | 14.37 | 481 | 0.002544 | 0.1707 | 0 |
| hrl2@h64T24 | s | 5min | base | 15 | 0.000122 | 0.03511 | 0.05978 | 0.002502 | 0.642 | 1.392 | 0.0002269 | 3.916 | 1153 | 0.002943 | 0.2428 | 0 |
| hrl2@h64T24 | s | hourly | base | 15 | 0.0001078 | 0.03469 | 0.059 | 0.002472 | 0.5925 | 1.385 | 0.001971 | 3.902 | 97 | 0.002916 | 0.2395 | 0 |
| ma_10_50 | l | 5min | base | 3 | -0.02341 | 0.0453 | 0.07215 | 0.002675 | 35.4 | 264.8 | 5.296 | 1253 | 0 | 0.002831 | 0.2236 | 0 |
| ma_10_50 | l | hourly | base | 3 | -0.02395 | 0.04566 | 0.07306 | 0.002684 | 34.79 | 270.1 | 5.429 | 1230 | 0 | 0.003374 | 0.2236 | 0 |
| ma_10_50 | m | 5min | base | 3 | -0.01888 | 0.04461 | 0.07197 | 0.002826 | 32.39 | 214.1 | 6.883 | 250.9 | 0 | 0.003867 | 0.2226 | 0 |
| ma_10_50 | m | hourly | base | 3 | -0.02005 | 0.04538 | 0.07312 | 0.00284 | 31.54 | 226.3 | 6.228 | 246.2 | 0 | 0.004649 | 0.2226 | 0 |
| ma_10_50 | s | 5min | base | 3 | -0.01538 | 0.04717 | 0.07882 | 0.003122 | 40.81 | 185.4 | 0.2722 | 49.61 | 0 | 0.000896 | 0.2229 | 0 |
| ma_10_50 | s | hourly | base | 3 | -0.0164 | 0.04806 | 0.08213 | 0.003173 | 38.6 | 194.4 | 0.8319 | 48.78 | 0 | 0.001315 | 0.2228 | 0 |
| ma_5_20 | l | 5min | base | 3 | -0.04993 | 0.06413 | 0.101 | 0.002761 | 72.97 | 549.6 | 11.26 | 1337 | 0 | 0.005106 | 0.2273 | 0 |
| ma_5_20 | l | hourly | base | 3 | -0.0511 | 0.06516 | 0.1028 | 0.002781 | 71.74 | 561.2 | 11.03 | 1287 | 0 | 0.006273 | 0.2274 | 0 |
| ma_5_20 | m | 5min | base | 3 | -0.04032 | 0.05889 | 0.09478 | 0.002894 | 66.78 | 454 | 16.96 | 269.1 | 0 | 0.007439 | 0.2265 | 0 |
| ma_5_20 | m | hourly | base | 3 | -0.04267 | 0.06088 | 0.09851 | 0.00293 | 65.09 | 478.4 | 16.24 | 258.9 | 0 | 0.009162 | 0.2265 | 0 |
| ma_5_20 | s | 5min | base | 3 | -0.0348 | 0.05973 | 0.1 | 0.003219 | 83.95 | 399.9 | 0.2986 | 52.71 | 0 | 0.001134 | 0.2276 | 0 |
| ma_5_20 | s | hourly | base | 3 | -0.0364 | 0.06148 | 0.106 | 0.00333 | 79.49 | 413.7 | 0.5213 | 50.84 | 0 | 0.002085 | 0.2274 | 0 |
| mean_reversion_z2 | l | 5min | base | 3 | -0.009686 | 0.0333 | 0.06446 | 0.002269 | 11.45 | 105.8 | 1.928 | 174.8 | 0 | 0.001479 | 0.1946 | 0 |
| mean_reversion_z2 | l | hourly | base | 3 | -0.009996 | 0.0335 | 0.06492 | 0.002277 | 11.4 | 108.5 | 1.819 | 159 | 0 | 0.001673 | 0.1946 | 0 |
| mean_reversion_z2 | m | 5min | base | 3 | -0.007551 | 0.0344 | 0.06323 | 0.002409 | 10.94 | 87.19 | 2.745 | 35.44 | 0 | 0.001837 | 0.1945 | 0 |
| mean_reversion_z2 | m | hourly | base | 3 | -0.008122 | 0.03467 | 0.06416 | 0.002419 | 10.89 | 93.17 | 2.397 | 32.17 | 0 | 0.002118 | 0.1946 | 0 |
| mean_reversion_z2 | s | 5min | base | 3 | -0.005879 | 0.03802 | 0.06927 | 0.002758 | 12.41 | 56.33 | -0.008609 | 6.887 | 0 | 0.0006689 | 0.1968 | 0 |
| mean_reversion_z2 | s | hourly | base | 3 | -0.006236 | 0.03823 | 0.06896 | 0.002779 | 12.28 | 60.37 | -0.1547 | 6.261 | 0 | 0.0007421 | 0.1966 | 0 |
| momentum_12h | l | 5min | base | 3 | -0.01453 | 0.03795 | 0.06278 | 0.002477 | 20.52 | 172.2 | 3.488 | 427.4 | 0 | 0.002183 | 0.2137 | 0 |
| momentum_12h | l | hourly | base | 3 | -0.01507 | 0.0384 | 0.06333 | 0.002487 | 20.37 | 177.8 | 3.304 | 406.1 | 0 | 0.00254 | 0.2137 | 0 |
| momentum_12h | m | 5min | base | 3 | -0.01203 | 0.03834 | 0.06238 | 0.002615 | 18.69 | 145.4 | 5.848 | 86.1 | 0 | 0.003117 | 0.2118 | 0 |
| momentum_12h | m | hourly | base | 3 | -0.01314 | 0.03916 | 0.06299 | 0.002631 | 18.53 | 156 | 5.571 | 81.62 | 0 | 0.00368 | 0.2119 | 0 |
| momentum_12h | s | 5min | base | 3 | -0.006139 | 0.04 | 0.06297 | 0.002967 | 20.99 | 99.38 | 0.05454 | 15 | 0 | 0.0007503 | 0.2138 | 0 |
| momentum_12h | s | hourly | base | 3 | -0.006647 | 0.04046 | 0.06374 | 0.002997 | 20.48 | 103.2 | 0.1235 | 14.24 | 0 | 0.0009245 | 0.2136 | 0 |
| random | l | 5min | base | 3 | -0.001235 | 0.0452 | 0.07936 | 0.003377 | 3.149 | 23.86 | 0.01945 | 116.9 | 0 | 0.001298 | 0.3324 | 0 |
| random | l | hourly | base | 3 | -0.001262 | 0.04517 | 0.07929 | 0.003374 | 3.14 | 24.07 | 0.02421 | 116.9 | 0 | 0.001308 | 0.3319 | 0 |
| random | m | 5min | base | 3 | -0.001038 | 0.04703 | 0.08097 | 0.003493 | 3.147 | 17.48 | 0.02587 | 23.43 | 0 | 0.001281 | 0.3319 | 0 |
| random | m | hourly | base | 3 | -0.001084 | 0.04696 | 0.08092 | 0.003487 | 3.133 | 18.01 | 0.03271 | 23.43 | 0 | 0.001298 | 0.3311 | 0 |
| random | s | 5min | base | 3 | -0.000604 | 0.0496 | 0.08412 | 0.003606 | 3.18 | 6.733 | -2.94e-05 | 4.714 | 0 | 0.00107 | 0.3335 | 0 |
| random | s | hourly | base | 3 | -0.0006456 | 0.04964 | 0.08435 | 0.003608 | 3.18 | 7.127 | 0.0003071 | 4.714 | 0 | 0.00107 | 0.3335 | 0 |

## Pre-declared contrasts (paired by unit; 95 % t-interval, descriptive)

| a | b | condition | preset | metric | units | mean diff | 95 % interval |
|---|---|---|---|---|---|---|---|
| hrl2 5min | hrl2 hourly | base | s | is_bps | 15 | +0.0063969 | [-0.097384, +0.11018] |
| hrl2 5min | hrl2 hourly | base | s | net_return | 15 | +1.4211e-05 | [-2.9573e-05, +5.7996e-05] |
| hrl2 5min | hrl2 hourly | base | m | is_bps | 15 | +0.66666 | [+0.5571, +0.77622] |
| hrl2 5min | hrl2 hourly | base | m | net_return | 15 | +0.00024172 | [-0.00060435, +0.0010878] |
| hrl2 5min | hrl2 hourly | base | l | is_bps | 15 | -0.578 | [-0.80319, -0.35282] |
| hrl2 5min | hrl2 hourly | base | l | net_return | 15 | +8.4405e-06 | [-6.8136e-05, +8.5017e-05] |

## Decision latency (batch 1, ['NVIDIA GeForce RTX 4090'], microseconds)

- flat l/5min: flat p50 185 / p99 270 (388,299 params)
- flat l/hourly: flat p50 219 / p99 341 (369,035 params)
- flat m/5min: flat p50 207 / p99 245 (101,419 params)
- flat m/hourly: flat p50 187 / p99 323 (97,515 params)
- flat s/5min: flat p50 186 / p99 361 (44,043 params)
- flat s/hourly: flat p50 241 / p99 317 (43,211 params)
- hrl2@h64T24 l/5min: eoa p50 238 / p99 442 (30,661 params), spa p50 206 / p99 392 (100,429 params)
- hrl2@h64T24 l/hourly: eoa p50 168 / p99 301 (30,339 params), spa p50 218 / p99 401 (100,429 params)
- hrl2@h64T24 m/5min: eoa p50 199 / p99 327 (30,661 params), spa p50 186 / p99 212 (43,949 params)
- hrl2@h64T24 m/hourly: eoa p50 170 / p99 302 (30,339 params), spa p50 181 / p99 220 (43,949 params)
- hrl2@h64T24 s/5min: eoa p50 210 / p99 291 (30,661 params), spa p50 213 / p99 404 (32,653 params)
- hrl2@h64T24 s/hourly: eoa p50 260 / p99 411 (30,339 params), spa p50 200 / p99 247 (32,653 params)

## Throughput (this run's device; rates exclude compilation)

- fit hrl2@h64T24 s/hourly: 9,953,280 ticks, 230,609 ticks/s, compile 19.6s
- fit flat s/hourly: 9,953,280 ticks, 273,462 ticks/s, compile 13.0s
- fit hrl2@h64T24 s/5min: 9,953,280 ticks, 24,290 ticks/s, compile 20.9s
- fit flat s/5min: 9,953,280 ticks, 24,631 ticks/s, compile 19.4s
- fit hrl2@h64T24 m/hourly: 9,953,280 ticks, 147,365 ticks/s, compile 15.7s
- fit flat m/hourly: 9,953,280 ticks, 246,852 ticks/s, compile 11.9s
- fit hrl2@h64T24 m/5min: 9,953,280 ticks, 23,944 ticks/s, compile 20.3s
- fit flat m/5min: 9,953,280 ticks, 24,303 ticks/s, compile 16.8s
- fit hrl2@h64T24 l/hourly: 9,953,280 ticks, 138,888 ticks/s, compile 20.9s
- fit flat l/hourly: 9,953,280 ticks, 171,071 ticks/s, compile 16.1s
- fit hrl2@h64T24 l/5min: 9,953,280 ticks, 22,498 ticks/s, compile 19.0s
- fit flat l/5min: 9,953,280 ticks, 23,170 ticks/s, compile 17.7s
- fit hrl2@h64T24 s/hourly: 9,953,280 ticks, 229,422 ticks/s, compile 21.3s
- fit flat s/hourly: 9,953,280 ticks, 271,599 ticks/s, compile 16.2s
- fit hrl2@h64T24 s/5min: 9,953,280 ticks, 23,924 ticks/s, compile 20.7s
- fit flat s/5min: 9,953,280 ticks, 24,468 ticks/s, compile 16.4s
- fit hrl2@h64T24 m/hourly: 9,953,280 ticks, 148,875 ticks/s, compile 15.4s
- fit flat m/hourly: 9,953,280 ticks, 245,522 ticks/s, compile 11.8s
- fit hrl2@h64T24 m/5min: 9,953,280 ticks, 23,422 ticks/s, compile 18.9s
- fit flat m/5min: 9,953,280 ticks, 23,988 ticks/s, compile 16.2s
- fit hrl2@h64T24 l/hourly: 9,953,280 ticks, 134,620 ticks/s, compile 22.2s
- fit flat l/hourly: 9,953,280 ticks, 169,588 ticks/s, compile 17.6s
- fit hrl2@h64T24 l/5min: 9,953,280 ticks, 22,325 ticks/s, compile 20.9s
- fit flat l/5min: 9,953,280 ticks, 22,961 ticks/s, compile 17.3s
- fit hrl2@h64T24 s/hourly: 4,976,640 ticks, 124,641 ticks/s, compile 14.8s
- fit flat s/hourly: 4,976,640 ticks, 129,484 ticks/s, compile 11.5s
- fit hrl2@h64T24 s/5min: 4,976,640 ticks, 11,069 ticks/s, compile 18.2s
- fit flat s/5min: 4,976,640 ticks, 11,741 ticks/s, compile 13.2s
- fit hrl2@h64T24 m/hourly: 4,976,640 ticks, 86,081 ticks/s, compile 14.8s
- fit flat m/hourly: 4,976,640 ticks, 115,881 ticks/s, compile 10.6s
- fit hrl2@h64T24 m/5min: 4,976,640 ticks, 10,972 ticks/s, compile 19.2s
- fit flat m/5min: 4,976,640 ticks, 11,583 ticks/s, compile 14.5s
- fit hrl2@h64T24 l/hourly: 4,976,640 ticks, 82,567 ticks/s, compile 18.8s
- fit flat l/hourly: 4,976,640 ticks, 106,696 ticks/s, compile 14.6s
- fit hrl2@h64T24 l/5min: 4,976,640 ticks, 10,561 ticks/s, compile 18.2s
- fit flat l/5min: 4,976,640 ticks, 11,235 ticks/s, compile 14.5s
- ELTRA cache train/base/s/h64T24_s0_vol: 5,160,960 windows, 2,112,164/s (incl. compile)
- ELTRA cache eval0/base/s/h64T24_s0_vol: 288,000 windows, 23,689/s (incl. compile)
- ELTRA cache eval1/base/s/h64T24_s0_vol: 288,000 windows, 156,339/s (incl. compile)
- ELTRA cache eval2/base/s/h64T24_s0_vol: 288,000 windows, 156,880/s (incl. compile)
- ELTRA cache train/base/l/h64T24_s0_vol: 129,024,000 windows, 3,372,188/s (incl. compile)
- ELTRA cache eval0/base/l/h64T24_s0_vol: 7,200,000 windows, 571,342/s (incl. compile)
- ELTRA cache eval1/base/l/h64T24_s0_vol: 7,200,000 windows, 1,823,476/s (incl. compile)
- ELTRA cache eval2/base/l/h64T24_s0_vol: 7,200,000 windows, 1,490,946/s (incl. compile)
- ELTRA cache train/base/s/h64T24_s0_vol: 5,160,960 windows, 2,039,514/s (incl. compile)
- ELTRA cache eval0/base/s/h64T24_s0_vol: 144,000 windows, 12,068/s (incl. compile)
- ELTRA cache eval1/base/s/h64T24_s0_vol: 144,000 windows, 152,980/s (incl. compile)
- ELTRA cache eval2/base/s/h64T24_s0_vol: 144,000 windows, 153,113/s (incl. compile)
- ELTRA cache train/base/l/h64T24_s0_vol: 129,024,000 windows, 3,322,800/s (incl. compile)
- ELTRA cache eval0/base/l/h64T24_s0_vol: 3,600,000 windows, 345,052/s (incl. compile)
- ELTRA cache eval1/base/l/h64T24_s0_vol: 3,600,000 windows, 1,795,702/s (incl. compile)
- ELTRA cache eval2/base/l/h64T24_s0_vol: 3,600,000 windows, 1,783,460/s (incl. compile)
- ELTRA cache train/base/s/h64T24_s0_vol: 5,529,600 windows, 2,055,942/s (incl. compile)
- ELTRA cache eval0/base/s/h64T24_s0_vol: 144,000 windows, 12,090/s (incl. compile)
- ELTRA cache eval1/base/s/h64T24_s0_vol: 144,000 windows, 148,860/s (incl. compile)
- ELTRA cache eval2/base/s/h64T24_s0_vol: 144,000 windows, 148,896/s (incl. compile)
- ELTRA cache train/base/l/h64T24_s0_vol: 138,240,000 windows, 3,149,476/s (incl. compile)
- ELTRA cache eval0/base/l/h64T24_s0_vol: 3,600,000 windows, 346,085/s (incl. compile)
- ELTRA cache eval1/base/l/h64T24_s0_vol: 3,600,000 windows, 1,766,178/s (incl. compile)
- ELTRA cache eval2/base/l/h64T24_s0_vol: 3,600,000 windows, 1,770,944/s (incl. compile)
