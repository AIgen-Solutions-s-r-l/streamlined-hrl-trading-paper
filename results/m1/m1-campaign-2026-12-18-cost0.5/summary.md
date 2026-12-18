# M1 campaign summary (full)

**Cost sensitivity: every cost component x 0.5. Secondary analysis, outside the Holm family of the primary campaign (docs/protocol-m1.md Sec. 8); its p-values are descriptive.**

- run: `m1-campaign-2026-12-18-cost0.5`, commit `a171847b091bae8992c8cf44ba2a50a27477443d (recomputed, see PROVENANCE.md)` (dirty: False)
- devices: ['n/a: merge recomputed on CPU'] x 0
- seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]; test episodes per seed: 5120
- horizon 720 h; env-steps per run 20,000,000; tuning configs per learned arm: 3

Mean over seeds (sd over seeds) of the per-seed mean over test episodes.

| method | net return % | max DD % | episode CVaR95 % | hourly CVaR95 % | mean weight | turnover x | IS bps | orders/day | decisions/day | tracking gap | params | train s/run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| buy_and_hold | -0.00 (0.00) | 10.13 (0.00) | 21.00 | 0.74 (0.00) | 1.00 (0.00) | 1.00 (0.00) | 20.34 (0.00) | 0.03 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| cash | 0.00 (0.00) | 0.00 (0.00) | 0.00 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| flat | -0.00 (0.02) | 5.04 (5.14) | 10.47 | 0.37 (0.38) | 0.50 (0.51) | 0.62 (0.44) | 10.14 (8.10) | 4.14 (5.01) | 24.00 (0.00) | 0.00 (0.00) | 32,899 | 145.0 |
| hrl2 | -0.01 (0.02) | 0.75 (0.96) | 2.00 | 0.06 (0.07) | 0.06 (0.08) | 0.20 (0.19) | 2.05 (2.11) | 0.94 (0.09) | 25.00 (0.00) | 0.00 (0.00) | 140,880 | 171.5 |
| hrl2_no_eltra | -0.01 (0.01) | 3.66 (0.80) | 7.30 | 0.26 (0.06) | 0.37 (0.08) | 0.78 (0.09) | 8.65 (0.80) | 0.99 (0.00) | 25.00 (0.00) | 0.00 (0.00) | 66,120 | 149.2 |
| hrl2_no_skb | -0.01 (0.02) | 0.77 (0.93) | 2.11 | 0.06 (0.07) | 0.06 (0.08) | 0.21 (0.19) | 2.16 (2.01) | 0.94 (0.10) | 25.00 (0.00) | 0.00 (0.00) | 140,368 | 161.5 |
| hrl3 | -0.02 (0.03) | 0.83 (1.23) | 2.13 | 0.06 (0.09) | 0.07 (0.11) | 0.26 (0.29) | 2.51 (3.21) | 3.90 (1.43) | 31.00 (0.00) | 0.00 (0.00) | 171,477 | 209.7 |
| ma_10_50 | -6.27 (0.00) | 7.68 (0.00) | 15.87 | 0.30 (0.00) | 0.23 (0.00) | 41.93 (0.00) | 634.48 (0.00) | 11.15 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| ma_5_20 | -12.64 (0.00) | 13.28 (0.00) | 23.61 | 0.34 (0.00) | 0.23 (0.00) | 86.35 (0.00) | 1274.48 (0.00) | 12.39 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| mean_reversion_z2 | -1.91 (0.00) | 3.81 (0.00) | 8.67 | 0.25 (0.00) | 0.19 (0.00) | 12.45 (0.00) | 190.93 (0.00) | 1.54 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| momentum_12h | -1.70 (0.00) | 3.70 (0.00) | 10.67 | 0.24 (0.00) | 0.16 (0.00) | 9.06 (0.00) | 180.03 (0.00) | 1.39 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| random | -0.31 (0.01) | 3.85 (0.01) | 8.17 | 0.27 (0.00) | 0.33 (0.00) | 3.14 (0.01) | 36.79 (0.08) | 1.17 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |

## Declared comparisons (primary endpoint, paired by seed)

| comparison | kind | mean diff (pp) | 95% CI (t, seeds) | 95% CI (bootstrap, seeds x episodes) | p | p (Holm) | mean weight A / B | turnover A / B |
|---|---|---|---|---|---|---|---|---|
| hrl2 vs flat | superiority | -0.012 | [-0.026, 0.003] | [-0.132, 0.103] | 0.106 | 0.318 | 0.062 / 0.497 | 0.20 / 0.62 |
| hrl2 vs hrl3 | noninferiority | 0.007 | [-0.007, 0.022] | [-0.008, 0.027] | 0.000 | 0.000 | 0.062 / 0.066 | 0.20 / 0.26 |
| hrl2 vs hrl2_no_eltra | superiority | -0.006 | [-0.015, 0.004] | [-0.080, 0.068] | 0.213 | 0.425 | 0.062 / 0.367 | 0.20 / 0.78 |
| hrl2 vs hrl2_no_skb | superiority | 0.000 | [-0.004, 0.004] | [-0.005, 0.005] | 0.930 | 0.930 | 0.062 / 0.063 | 0.20 / 0.21 |
| hrl2 vs buy_and_hold | superiority | -0.011 | [-0.019, -0.004] | [-0.266, 0.224] | 0.005 | 0.022 | 0.062 / 1.002 | 0.20 / 1.00 |

Mean weight and turnover (mean over seeds) are reported next to every comparison: a near-cash policy can be non-inferior or indistinguishable without meaning much.


## Compute

| method | env-steps/s (training, excl. compile) | train FLOPs/run (analytic) | latency p50 per level (us, batch 1) |
|---|---|---|---|
| hrl2 | 116,579 | 8.4e+13 | spa nan, eoa nan |
| hrl3 | 95,364 | 8.79e+13 | spa nan, taa nan, eoa nan |
| flat | 137,969 | 1.68e+13 | flat nan |
| hrl2_no_eltra | 134,071 | 1.76e+13 | spa nan, eoa nan |
| hrl2_no_skb | 123,799 | 8.37e+13 | spa nan, eoa nan |
