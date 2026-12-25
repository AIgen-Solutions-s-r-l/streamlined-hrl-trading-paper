# M1 campaign summary (full)

**Cost sensitivity: every cost component x 2. Secondary analysis, outside the Holm family of the primary campaign (docs/protocol-m1.md Sec. 8); its p-values are descriptive.**

**Bar convention `consistent`: replication under amendment A9 of docs/protocol-m1.md, a sensitivity analysis decided after the original outcomes were known. It does not replace the preregistered campaigns.**

- run: `replica-a9-cost2`, commit `49dc92734c7d67ced2e1498c95d931338bb277cd` (dirty: False)
- devices: ['NVIDIA GeForce RTX 4090'] x 1
- seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]; test episodes per seed: 5120
- horizon 720 h; env-steps per run 20,000,000; tuning configs per learned arm: 3

Mean over seeds (sd over seeds) of the per-seed mean over test episodes.

| method | net return % | max DD % | episode CVaR95 % | hourly CVaR95 % | mean weight | turnover x | IS bps | orders/day | decisions/day | tracking gap | params | train s/run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| buy_and_hold | -0.61 (0.00) | 10.26 (0.00) | 21.81 | 0.76 (0.00) | 1.01 (0.00) | 1.01 (0.00) | 81.47 (0.00) | 0.03 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| cash | 0.00 (0.00) | 0.00 (0.00) | 0.00 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| flat | -0.24 (0.27) | 4.07 (5.09) | 8.64 | 0.30 (0.38) | 0.40 (0.50) | 0.44 (0.49) | 31.63 (37.23) | 1.62 (2.54) | 24.00 (0.00) | 0.00 (0.00) | 32,899 | 50.6 |
| hrl2 | -0.00 (0.00) | 0.02 (0.02) | 0.06 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.01) | 0.15 (0.19) | 0.30 (0.18) | 25.00 (0.00) | 0.00 (0.00) | 140,880 | 57.6 |
| hrl2_no_eltra | -0.01 (0.02) | 0.08 (0.08) | 0.34 | 0.01 (0.01) | 0.00 (0.00) | 0.04 (0.04) | 1.45 (1.77) | 0.61 (0.12) | 25.00 (0.00) | 0.00 (0.00) | 66,120 | 52.3 |
| hrl2_no_skb | -0.00 (0.00) | 0.02 (0.03) | 0.07 | 0.00 (0.00) | 0.00 (0.00) | 0.01 (0.01) | 0.17 (0.25) | 0.30 (0.19) | 25.00 (0.00) | 0.00 (0.00) | 140,368 | 57.5 |
| hrl3 | -0.05 (0.12) | 1.12 (2.74) | 2.34 | 0.08 (0.20) | 0.11 (0.26) | 0.16 (0.37) | 6.61 (15.85) | 1.09 (1.91) | 31.00 (0.00) | 0.00 (0.00) | 171,477 | 70.8 |
| ma_10_50 | -22.52 (0.00) | 22.91 (0.00) | 38.90 | 0.50 (0.00) | 0.23 (0.00) | 42.52 (0.00) | 2259.35 (0.00) | 11.04 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| ma_5_20 | -40.26 (0.00) | 40.38 (0.00) | 56.87 | 0.62 (0.00) | 0.23 (0.00) | 87.41 (0.00) | 4035.30 (0.00) | 12.32 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| mean_reversion_z2 | -7.38 (0.00) | 7.98 (0.00) | 15.04 | 0.33 (0.00) | 0.19 (0.00) | 12.51 (0.00) | 737.89 (0.00) | 1.54 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| momentum_12h | -6.66 (0.00) | 7.61 (0.00) | 24.02 | 0.31 (0.00) | 0.16 (0.00) | 9.14 (0.00) | 675.97 (0.00) | 1.39 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| random | -1.40 (0.01) | 4.31 (0.01) | 9.37 | 0.28 (0.00) | 0.33 (0.00) | 3.15 (0.01) | 146.19 (0.32) | 1.17 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |

## Declared comparisons (primary endpoint, paired by seed)

| comparison | kind | mean diff (pp) | 95% CI (t, seeds) | 95% CI (bootstrap, seeds x episodes) | p | p (Holm) | mean weight A / B | turnover A / B |
|---|---|---|---|---|---|---|---|---|
| hrl2 vs flat | superiority | 0.235 | [0.108, 0.362] | [0.096, 0.405] | 0.001 | 0.003 | 0.001 / 0.399 | 0.00 / 0.44 |
| hrl2 vs hrl3 | noninferiority | 0.050 | [-0.008, 0.108] | [0.000, 0.124] | 0.000 | 0.000 | 0.001 / 0.106 | 0.00 / 0.16 |
| hrl2 vs hrl2_no_eltra | superiority | 0.013 | [0.004, 0.021] | [0.006, 0.021] | 0.005 | 0.010 | 0.001 / 0.004 | 0.00 / 0.04 |
| hrl2 vs hrl2_no_skb | superiority | 0.000 | [-0.000, 0.000] | [0.000, 0.001] | 0.143 | 0.143 | 0.001 / 0.001 | 0.00 / 0.01 |
| hrl2 vs buy_and_hold | superiority | 0.612 | [0.611, 0.613] | [0.338, 0.869] | 0.000 | 0.000 | 0.001 / 1.008 | 0.00 / 1.01 |

Mean weight and turnover (mean over seeds) are reported next to every comparison: a near-cash policy can be non-inferior or indistinguishable without meaning much.


## Compute

| method | env-steps/s (training, excl. compile) | train FLOPs/run (analytic) | latency p50 per level (us, batch 1) |
|---|---|---|---|
| hrl2 | 346,919 | 8.4e+13 | spa 199, eoa 188 |
| hrl3 | 282,314 | 8.79e+13 | spa 152, taa 214, eoa 221 |
| flat | 395,573 | 1.68e+13 | flat 185 |
| hrl2_no_eltra | 382,544 | 1.76e+13 | spa 215, eoa 214 |
| hrl2_no_skb | 347,528 | 8.37e+13 | spa 177, eoa 200 |

## ELTRA diagnostics by scenario (validation windows)

Mean over 20 encoders, one per seed; the windows are the same for all. R2 cal.: after the best affine recalibration within the row's windows (squared correlation).

| scenario | windows | return R2 | return corr | return R2 cal. | vol R2 | vol corr | vol R2 cal. | regime accuracy | majority class |
|---|---|---|---|---|---|---|---|---|---|
| base | 805 | -0.233 | 0.004 | 0.001 | -0.031 | 0.025 | 0.002 | 0.438 | 0.323 |
| bull | 827 | -0.011 | -0.006 | 0.002 | -0.310 | 0.011 | 0.000 | 0.438 | 0.317 |
| bear | 865 | -0.041 | -0.010 | 0.002 | -0.247 | 0.091 | 0.008 | 0.437 | 0.317 |
| sideways | 775 | -0.010 | -0.004 | 0.001 | -0.107 | 0.105 | 0.011 | 0.473 | 0.339 |
| high_vol | 824 | -0.084 | 0.001 | 0.001 | -0.147 | 0.009 | 0.001 | 0.443 | 0.348 |
| all | 4096 | -0.137 | 0.002 | 0.000 | 0.690 | 0.831 | 0.691 | 0.446 | 0.322 |
