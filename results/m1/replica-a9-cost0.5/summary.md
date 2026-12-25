# M1 campaign summary (full)

**Cost sensitivity: every cost component x 0.5. Secondary analysis, outside the Holm family of the primary campaign (docs/protocol-m1.md Sec. 8); its p-values are descriptive.**

**Bar convention `consistent`: replication under amendment A9 of docs/protocol-m1.md, a sensitivity analysis decided after the original outcomes were known. It does not replace the preregistered campaigns.**

- run: `replica-a9-cost0.5`, commit `49dc92734c7d67ced2e1498c95d931338bb277cd` (dirty: False)
- devices: ['NVIDIA GeForce RTX 4090'] x 1
- seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]; test episodes per seed: 5120
- horizon 720 h; env-steps per run 20,000,000; tuning configs per learned arm: 3

Mean over seeds (sd over seeds) of the per-seed mean over test episodes.

| method | net return % | max DD % | episode CVaR95 % | hourly CVaR95 % | mean weight | turnover x | IS bps | orders/day | decisions/day | tracking gap | params | train s/run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| buy_and_hold | -0.00 (0.00) | 10.13 (0.00) | 21.00 | 0.74 (0.00) | 1.00 (0.00) | 1.00 (0.00) | 20.34 (0.00) | 0.03 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| cash | 0.00 (0.00) | 0.00 (0.00) | 0.00 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| flat | -0.00 (0.02) | 5.04 (5.14) | 10.47 | 0.37 (0.38) | 0.50 (0.51) | 0.62 (0.44) | 10.15 (8.11) | 4.15 (5.23) | 24.00 (0.00) | 0.00 (0.00) | 32,899 | 50.7 |
| hrl2 | -0.02 (0.02) | 0.79 (0.90) | 2.13 | 0.06 (0.07) | 0.06 (0.08) | 0.22 (0.19) | 2.25 (1.98) | 0.94 (0.10) | 25.00 (0.00) | 0.00 (0.00) | 140,880 | 57.8 |
| hrl2_no_eltra | -0.01 (0.01) | 3.66 (0.76) | 7.25 | 0.26 (0.05) | 0.37 (0.07) | 0.78 (0.09) | 8.72 (0.85) | 0.99 (0.00) | 25.00 (0.00) | 0.00 (0.00) | 66,120 | 52.6 |
| hrl2_no_skb | -0.01 (0.02) | 0.77 (0.88) | 2.05 | 0.06 (0.07) | 0.06 (0.08) | 0.22 (0.17) | 2.19 (1.77) | 0.95 (0.06) | 25.00 (0.00) | 0.00 (0.00) | 140,368 | 57.6 |
| hrl3 | -0.02 (0.02) | 0.85 (1.12) | 2.30 | 0.06 (0.08) | 0.07 (0.10) | 0.27 (0.26) | 2.63 (2.71) | 4.11 (1.34) | 31.00 (0.00) | 0.00 (0.00) | 171,477 | 71.1 |
| ma_10_50 | -6.27 (0.00) | 7.68 (0.00) | 15.87 | 0.30 (0.00) | 0.23 (0.00) | 41.93 (0.00) | 634.48 (0.00) | 11.15 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| ma_5_20 | -12.64 (0.00) | 13.28 (0.00) | 23.61 | 0.34 (0.00) | 0.23 (0.00) | 86.35 (0.00) | 1274.48 (0.00) | 12.39 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| mean_reversion_z2 | -1.91 (0.00) | 3.81 (0.00) | 8.67 | 0.25 (0.00) | 0.19 (0.00) | 12.45 (0.00) | 190.93 (0.00) | 1.54 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| momentum_12h | -1.70 (0.00) | 3.70 (0.00) | 10.67 | 0.24 (0.00) | 0.16 (0.00) | 9.06 (0.00) | 180.03 (0.00) | 1.39 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| random | -0.31 (0.01) | 3.85 (0.01) | 8.17 | 0.27 (0.00) | 0.33 (0.00) | 3.14 (0.01) | 36.79 (0.08) | 1.17 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |

## Declared comparisons (primary endpoint, paired by seed)

| comparison | kind | mean diff (pp) | 95% CI (t, seeds) | 95% CI (bootstrap, seeds x episodes) | p | p (Holm) | mean weight A / B | turnover A / B |
|---|---|---|---|---|---|---|---|---|
| hrl2 vs flat | superiority | -0.014 | [-0.029, 0.001] | [-0.134, 0.097] | 0.062 | 0.187 | 0.064 / 0.497 | 0.22 / 0.62 |
| hrl2 vs hrl3 | noninferiority | 0.006 | [-0.007, 0.018] | [-0.010, 0.023] | 0.000 | 0.000 | 0.064 / 0.067 | 0.22 / 0.27 |
| hrl2 vs hrl2_no_eltra | superiority | -0.008 | [-0.018, 0.001] | [-0.081, 0.065] | 0.086 | 0.187 | 0.064 / 0.368 | 0.22 / 0.78 |
| hrl2 vs hrl2_no_skb | superiority | -0.001 | [-0.003, 0.002] | [-0.004, 0.002] | 0.617 | 0.617 | 0.064 / 0.063 | 0.22 / 0.22 |
| hrl2 vs buy_and_hold | superiority | -0.014 | [-0.021, -0.006] | [-0.269, 0.222] | 0.001 | 0.006 | 0.064 / 1.002 | 0.22 / 1.00 |

Mean weight and turnover (mean over seeds) are reported next to every comparison: a near-cash policy can be non-inferior or indistinguishable without meaning much.


## Compute

| method | env-steps/s (training, excl. compile) | train FLOPs/run (analytic) | latency p50 per level (us, batch 1) |
|---|---|---|---|
| hrl2 | 345,931 | 8.4e+13 | spa 253, eoa 254 |
| hrl3 | 281,451 | 8.79e+13 | spa 235, taa 241, eoa 245 |
| flat | 394,577 | 1.68e+13 | flat 245 |
| hrl2_no_eltra | 380,345 | 1.76e+13 | spa 250, eoa 245 |
| hrl2_no_skb | 347,017 | 8.37e+13 | spa 187, eoa 244 |

## ELTRA diagnostics by scenario (validation windows)

Mean over 20 encoders, one per seed; the windows are the same for all. R2 cal.: after the best affine recalibration within the row's windows (squared correlation).

| scenario | windows | return R2 | return corr | return R2 cal. | vol R2 | vol corr | vol R2 cal. | regime accuracy | majority class |
|---|---|---|---|---|---|---|---|---|---|
| base | 805 | -0.233 | 0.007 | 0.001 | -0.028 | 0.033 | 0.002 | 0.434 | 0.323 |
| bull | 827 | -0.011 | -0.004 | 0.002 | -0.302 | 0.014 | 0.000 | 0.440 | 0.317 |
| bear | 865 | -0.044 | -0.014 | 0.002 | -0.250 | 0.089 | 0.008 | 0.437 | 0.317 |
| sideways | 775 | -0.009 | 0.004 | 0.001 | -0.111 | 0.103 | 0.011 | 0.471 | 0.339 |
| high_vol | 824 | -0.087 | 0.001 | 0.001 | -0.147 | 0.011 | 0.001 | 0.443 | 0.348 |
| all | 4096 | -0.138 | 0.004 | 0.001 | 0.691 | 0.831 | 0.691 | 0.445 | 0.322 |
