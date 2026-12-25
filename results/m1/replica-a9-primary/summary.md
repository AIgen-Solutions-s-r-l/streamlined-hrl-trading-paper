# M1 campaign summary (full)

**Bar convention `consistent`: replication under amendment A9 of docs/protocol-m1.md, a sensitivity analysis decided after the original outcomes were known. It does not replace the preregistered campaigns.**

- run: `replica-a9-primary`, commit `49dc92734c7d67ced2e1498c95d931338bb277cd` (dirty: False)
- devices: ['NVIDIA GeForce RTX 4090'] x 1
- seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]; test episodes per seed: 5120
- horizon 720 h; env-steps per run 20,000,000; tuning configs per learned arm: 3

Mean over seeds (sd over seeds) of the per-seed mean over test episodes.

| method | net return % | max DD % | episode CVaR95 % | hourly CVaR95 % | mean weight | turnover x | IS bps | orders/day | decisions/day | tracking gap | params | train s/run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| buy_and_hold | -0.21 (0.00) | 10.17 (0.00) | 21.27 | 0.75 (0.00) | 1.00 (0.00) | 1.01 (0.00) | 40.70 (0.00) | 0.03 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| cash | 0.00 (0.00) | 0.00 (0.00) | 0.00 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| flat | -0.07 (0.07) | 3.55 (4.93) | 7.43 | 0.26 (0.36) | 0.35 (0.49) | 0.43 (0.44) | 14.46 (16.91) | 1.94 (2.51) | 24.00 (0.00) | 0.00 (0.00) | 32,899 | 50.4 |
| hrl2 | -0.03 (0.03) | 0.78 (0.75) | 2.44 | 0.06 (0.06) | 0.06 (0.06) | 0.19 (0.16) | 3.89 (3.36) | 0.94 (0.06) | 25.00 (0.00) | 0.00 (0.00) | 140,880 | 57.6 |
| hrl2_no_eltra | -0.04 (0.04) | 0.32 (0.40) | 1.46 | 0.02 (0.03) | 0.02 (0.02) | 0.19 (0.16) | 4.29 (4.03) | 0.77 (0.13) | 25.00 (0.00) | 0.00 (0.00) | 66,120 | 52.3 |
| hrl2_no_skb | -0.03 (0.03) | 0.69 (0.60) | 2.06 | 0.05 (0.05) | 0.05 (0.05) | 0.18 (0.15) | 3.57 (3.09) | 0.93 (0.09) | 25.00 (0.00) | 0.00 (0.00) | 140,368 | 57.4 |
| hrl3 | -0.07 (0.05) | 1.75 (1.30) | 4.19 | 0.13 (0.10) | 0.15 (0.11) | 0.44 (0.25) | 8.35 (5.06) | 5.05 (0.57) | 31.00 (0.00) | 0.00 (0.00) | 171,477 | 70.8 |
| ma_10_50 | -12.12 (0.00) | 12.90 (0.00) | 24.43 | 0.35 (0.00) | 0.23 (0.00) | 42.12 (0.00) | 1219.36 (0.00) | 11.12 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| ma_5_20 | -23.37 (0.00) | 23.64 (0.00) | 37.27 | 0.42 (0.00) | 0.23 (0.00) | 86.70 (0.00) | 2346.77 (0.00) | 12.37 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| mean_reversion_z2 | -3.78 (0.00) | 4.98 (0.00) | 10.72 | 0.27 (0.00) | 0.19 (0.00) | 12.47 (0.00) | 377.47 (0.00) | 1.54 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| momentum_12h | -3.42 (0.00) | 4.92 (0.00) | 15.22 | 0.25 (0.00) | 0.16 (0.00) | 9.09 (0.00) | 352.40 (0.00) | 1.39 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| random | -0.67 (0.01) | 3.99 (0.01) | 8.57 | 0.28 (0.00) | 0.33 (0.00) | 3.15 (0.01) | 73.41 (0.16) | 1.17 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |

## Declared comparisons (primary endpoint, paired by seed)

| comparison | kind | mean diff (pp) | 95% CI (t, seeds) | 95% CI (bootstrap, seeds x episodes) | p | p (Holm) | mean weight A / B | turnover A / B |
|---|---|---|---|---|---|---|---|---|
| hrl2 vs flat | superiority | 0.044 | [0.017, 0.071] | [-0.031, 0.132] | 0.003 | 0.009 | 0.061 / 0.349 | 0.19 / 0.43 |
| hrl2 vs hrl3 | noninferiority | 0.040 | [0.014, 0.066] | [0.009, 0.079] | 0.000 | 0.000 | 0.061 / 0.147 | 0.19 / 0.44 |
| hrl2 vs hrl2_no_eltra | superiority | 0.007 | [-0.016, 0.031] | [-0.020, 0.034] | 0.519 | 0.871 | 0.061 / 0.017 | 0.19 / 0.19 |
| hrl2 vs hrl2_no_skb | superiority | -0.002 | [-0.009, 0.004] | [-0.012, 0.003] | 0.435 | 0.871 | 0.061 / 0.055 | 0.19 / 0.18 |
| hrl2 vs buy_and_hold | superiority | 0.175 | [0.160, 0.190] | [-0.080, 0.410] | 0.000 | 0.000 | 0.061 / 1.004 | 0.19 / 1.01 |

Mean weight and turnover (mean over seeds) are reported next to every comparison: a near-cash policy can be non-inferior or indistinguishable without meaning much.


## Compute

| method | env-steps/s (training, excl. compile) | train FLOPs/run (analytic) | latency p50 per level (us, batch 1) |
|---|---|---|---|
| hrl2 | 347,359 | 8.4e+13 | spa 113, eoa 113 |
| hrl3 | 282,388 | 8.79e+13 | spa 109, taa 118, eoa 127 |
| flat | 396,657 | 1.68e+13 | flat 117 |
| hrl2_no_eltra | 382,428 | 1.76e+13 | spa 113, eoa 118 |
| hrl2_no_skb | 348,509 | 8.37e+13 | spa 129, eoa 125 |

## ELTRA diagnostics by scenario (validation windows)

Mean over 20 encoders, one per seed; the windows are the same for all. R2 cal.: after the best affine recalibration within the row's windows (squared correlation).

| scenario | windows | return R2 | return corr | return R2 cal. | vol R2 | vol corr | vol R2 cal. | regime accuracy | majority class |
|---|---|---|---|---|---|---|---|---|---|
| base | 805 | -0.218 | 0.012 | 0.002 | -0.027 | 0.034 | 0.002 | 0.434 | 0.323 |
| bull | 827 | -0.011 | -0.003 | 0.002 | -0.308 | 0.014 | 0.000 | 0.441 | 0.317 |
| bear | 865 | -0.040 | -0.008 | 0.001 | -0.248 | 0.089 | 0.008 | 0.438 | 0.317 |
| sideways | 775 | -0.010 | 0.001 | 0.001 | -0.109 | 0.101 | 0.011 | 0.472 | 0.339 |
| high_vol | 824 | -0.087 | -0.004 | 0.001 | -0.148 | 0.008 | 0.001 | 0.442 | 0.348 |
| all | 4096 | -0.131 | 0.005 | 0.001 | 0.691 | 0.831 | 0.691 | 0.445 | 0.322 |
