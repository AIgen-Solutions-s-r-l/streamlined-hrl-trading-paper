# XL xl2 summary (full)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

Mean over units (seed x path set) of the per-unit mean over episodes (episode_cvar95: CVaR over the unit's episodes).

| arm | preset | cadence | condition | units | net_return | max_drawdown | episode_cvar95 | hourly_cvar95 | turnover | is_bps | opp_bps | orders_per_day | decisions_per_day | tracking_gap | gross | ruined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hrl2@h128T72 | m | hourly | base | 15 | 0.000308 | 0.02341 | 0.03968 | 0.001738 | 0.4382 | 2.655 | 0.02746 | 14.37 | 481 | 0.002537 | 0.1703 | 0 |
| hrl2@h256T168 | m | hourly | base | 15 | 0.0002977 | 0.02331 | 0.03954 | 0.00173 | 0.4349 | 2.637 | 0.02725 | 14.26 | 481 | 0.00253 | 0.1697 | 0 |
| hrl2@h64T24 | m | hourly | base | 15 | 0.000299 | 0.02346 | 0.0398 | 0.001742 | 0.4395 | 2.668 | 0.02833 | 14.37 | 481 | 0.002544 | 0.1707 | 0 |
| hrl2_filter@h64T24 | m | hourly | base | 15 | 0.0002954 | 0.02344 | 0.03978 | 0.001741 | 0.4591 | 2.77 | 0.02975 | 14.87 | 481 | 0.002537 | 0.1705 | 0 |
| hrl2_no_eltra | m | hourly | base | 15 | 0.0002961 | 0.02597 | 0.04419 | 0.001932 | 0.5698 | 3.205 | 0.02403 | 16.68 | 481 | 0.002824 | 0.1888 | 0 |

## Pre-declared contrasts (paired by unit; 95 % t-interval, descriptive)

| a | b | condition | preset | metric | units | mean diff | 95 % interval |
|---|---|---|---|---|---|---|---|
| hrl2@h256T168 | hrl2@h64T24 | base | m | net_return | 15 | -1.3609e-06 | [-2.1814e-05, +1.9092e-05] |
| hrl2@h256T168 | hrl2@h64T24 | base | m | episode_cvar95 | 15 | -0.00025902 | [-0.00061625, +9.8213e-05] |
| hrl2@h64T24 | hrl2_no_eltra | base | m | net_return | 15 | +2.9596e-06 | [-0.00014088, +0.0001468] |
| hrl2@h128T72 | hrl2_no_eltra | base | m | net_return | 15 | +1.1888e-05 | [-0.00013597, +0.00015975] |
| hrl2@h256T168 | hrl2_no_eltra | base | m | net_return | 15 | +1.5987e-06 | [-0.00014413, +0.00014733] |

## Decision latency (batch 1, ['NVIDIA GeForce RTX 4090'], microseconds)

- hrl2@h128T72 m/hourly: eoa p50 177 / p99 364 (30,339 params), spa p50 144 / p99 357 (43,949 params)
- hrl2@h256T168 m/hourly: eoa p50 137 / p99 158 (30,339 params), spa p50 134 / p99 599 (43,949 params)
- hrl2@h64T24 m/hourly: eoa p50 137 / p99 161 (30,339 params), spa p50 154 / p99 455 (43,949 params)
- hrl2_filter@h64T24 m/hourly: eoa p50 130 / p99 160 (30,339 params), spa p50 129 / p99 154 (43,949 params)
- hrl2_no_eltra m/hourly: eoa p50 135 / p99 253 (33,027 params), spa p50 133 / p99 164 (97,709 params)

## Throughput (this run's device; rates exclude compilation)

- fit hrl2@h64T24 m/hourly: 9,953,280 ticks, 147,180 ticks/s, compile 19.1s
- fit hrl2@h128T72 m/hourly: 9,953,280 ticks, 147,399 ticks/s, compile 15.5s
- fit hrl2@h256T168 m/hourly: 9,953,280 ticks, 147,368 ticks/s, compile 15.1s
- fit hrl2_no_eltra m/hourly: 9,953,280 ticks, 139,614 ticks/s, compile 17.1s
- fit hrl2_filter@h64T24 m/hourly: 9,953,280 ticks, 147,694 ticks/s, compile 16.1s
- fit hrl2@h64T24 m/hourly: 9,953,280 ticks, 149,217 ticks/s, compile 19.9s
- fit hrl2@h128T72 m/hourly: 9,953,280 ticks, 149,507 ticks/s, compile 14.9s
- fit hrl2@h256T168 m/hourly: 9,953,280 ticks, 149,116 ticks/s, compile 15.2s
- fit hrl2_no_eltra m/hourly: 9,953,280 ticks, 143,959 ticks/s, compile 16.7s
- fit hrl2_filter@h64T24 m/hourly: 9,953,280 ticks, 149,271 ticks/s, compile 15.3s
- fit hrl2@h64T24 m/hourly: 4,976,640 ticks, 85,789 ticks/s, compile 18.1s
- fit hrl2@h128T72 m/hourly: 4,976,640 ticks, 86,244 ticks/s, compile 13.9s
- fit hrl2@h256T168 m/hourly: 4,976,640 ticks, 86,120 ticks/s, compile 14.4s
- fit hrl2_no_eltra m/hourly: 4,976,640 ticks, 84,576 ticks/s, compile 15.5s
- fit hrl2_filter@h64T24 m/hourly: 4,976,640 ticks, 86,308 ticks/s, compile 14.2s
- ELTRA cache train/base/m/h64T24_s0_vol: 33,177,600 windows, 1,774,616/s (incl. compile)
- ELTRA cache val/base/m/h64T24_s0_vol: 460,800 windows, 58,932/s (incl. compile)
- ELTRA cache eval0/base/m/h64T24_s0_vol: 1,440,000 windows, 112,099/s (incl. compile)
- ELTRA cache eval1/base/m/h64T24_s0_vol: 1,440,000 windows, 663,000/s (incl. compile)
- ELTRA cache eval2/base/m/h64T24_s0_vol: 1,440,000 windows, 662,065/s (incl. compile)
- ELTRA cache train/base/m/h128T72_s0_vol: 33,177,600 windows, 563,376/s (incl. compile)
- ELTRA cache val/base/m/h128T72_s0_vol: 460,800 windows, 48,275/s (incl. compile)
- ELTRA cache eval0/base/m/h128T72_s0_vol: 1,440,000 windows, 100,629/s (incl. compile)
- ELTRA cache eval1/base/m/h128T72_s0_vol: 1,440,000 windows, 375,748/s (incl. compile)
- ELTRA cache eval2/base/m/h128T72_s0_vol: 1,440,000 windows, 358,665/s (incl. compile)
- ELTRA cache train/base/m/h256T168_s0_vol: 33,177,600 windows, 124,946/s (incl. compile)
- ELTRA cache val/base/m/h256T168_s0_vol: 460,800 windows, 39,307/s (incl. compile)
- ELTRA cache eval0/base/m/h256T168_s0_vol: 1,440,000 windows, 60,924/s (incl. compile)
- ELTRA cache eval1/base/m/h256T168_s0_vol: 1,440,000 windows, 110,824/s (incl. compile)
- ELTRA cache eval2/base/m/h256T168_s0_vol: 1,440,000 windows, 110,744/s (incl. compile)
- ELTRA cache train/base/m/h64T24_s0_vol: 33,177,600 windows, 1,781,007/s (incl. compile)
- ELTRA cache val/base/m/h64T24_s0_vol: 460,800 windows, 55,569/s (incl. compile)
- ELTRA cache eval0/base/m/h64T24_s0_vol: 720,000 windows, 57,469/s (incl. compile)
- ELTRA cache eval1/base/m/h64T24_s0_vol: 720,000 windows, 645,575/s (incl. compile)
- ELTRA cache eval2/base/m/h64T24_s0_vol: 720,000 windows, 646,887/s (incl. compile)
- ELTRA cache train/base/m/h128T72_s0_vol: 33,177,600 windows, 567,042/s (incl. compile)
- ELTRA cache val/base/m/h128T72_s0_vol: 460,800 windows, 47,986/s (incl. compile)
- ELTRA cache eval0/base/m/h128T72_s0_vol: 720,000 windows, 57,156/s (incl. compile)
- ELTRA cache eval1/base/m/h128T72_s0_vol: 720,000 windows, 365,044/s (incl. compile)
- ELTRA cache eval2/base/m/h128T72_s0_vol: 720,000 windows, 369,360/s (incl. compile)
- ELTRA cache train/base/m/h256T168_s0_vol: 33,177,600 windows, 124,535/s (incl. compile)
- ELTRA cache val/base/m/h256T168_s0_vol: 460,800 windows, 37,283/s (incl. compile)
- ELTRA cache eval0/base/m/h256T168_s0_vol: 720,000 windows, 41,234/s (incl. compile)
- ELTRA cache eval1/base/m/h256T168_s0_vol: 720,000 windows, 112,113/s (incl. compile)
- ELTRA cache eval2/base/m/h256T168_s0_vol: 720,000 windows, 112,001/s (incl. compile)
- ELTRA cache train/base/m/h64T24_s0_vol: 33,177,600 windows, 1,802,514/s (incl. compile)
- ELTRA cache eval0/base/m/h64T24_s0_vol: 720,000 windows, 59,956/s (incl. compile)
- ELTRA cache eval1/base/m/h64T24_s0_vol: 720,000 windows, 625,780/s (incl. compile)
- ELTRA cache eval2/base/m/h64T24_s0_vol: 720,000 windows, 622,975/s (incl. compile)
- ELTRA cache train/base/m/h128T72_s0_vol: 33,177,600 windows, 554,918/s (incl. compile)
- ELTRA cache eval0/base/m/h128T72_s0_vol: 720,000 windows, 57,426/s (incl. compile)
- ELTRA cache eval1/base/m/h128T72_s0_vol: 720,000 windows, 332,186/s (incl. compile)
- ELTRA cache eval2/base/m/h128T72_s0_vol: 720,000 windows, 345,328/s (incl. compile)
- ELTRA cache train/base/m/h256T168_s0_vol: 33,177,600 windows, 122,705/s (incl. compile)
- ELTRA cache eval0/base/m/h256T168_s0_vol: 720,000 windows, 42,907/s (incl. compile)
- ELTRA cache eval1/base/m/h256T168_s0_vol: 720,000 windows, 109,240/s (incl. compile)
- ELTRA cache eval2/base/m/h256T168_s0_vol: 720,000 windows, 109,742/s (incl. compile)
