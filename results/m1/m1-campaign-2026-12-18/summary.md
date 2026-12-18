# M1 campaign summary (full)

- run: `m1-campaign-2026-12-18`, commit `a171847b091bae8992c8cf44ba2a50a27477443d (recomputed, see PROVENANCE.md)` (dirty: False)
- devices: ['n/a: merge recomputed on CPU'] x 0
- seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]; test episodes per seed: 5120
- horizon 720 h; env-steps per run 20,000,000; tuning configs per learned arm: 3

Mean over seeds (sd over seeds) of the per-seed mean over test episodes.

| method | net return % | max DD % | episode CVaR95 % | hourly CVaR95 % | mean weight | turnover x | IS bps | orders/day | decisions/day | tracking gap | params | train s/run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| buy_and_hold | -0.21 (0.00) | 10.17 (0.00) | 21.27 | 0.75 (0.00) | 1.00 (0.00) | 1.01 (0.00) | 40.70 (0.00) | 0.03 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| cash | 0.00 (0.00) | 0.00 (0.00) | 0.00 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| flat | -0.07 (0.07) | 3.55 (4.93) | 7.43 | 0.26 (0.36) | 0.35 (0.49) | 0.43 (0.45) | 14.41 (17.00) | 2.29 (3.10) | 24.00 (0.00) | 0.00 (0.00) | 32,899 | 54.4 |
| hrl2 | -0.03 (0.04) | 0.81 (0.96) | 2.33 | 0.06 (0.07) | 0.07 (0.09) | 0.21 (0.19) | 4.09 (3.80) | 0.93 (0.09) | 25.00 (0.00) | 0.00 (0.00) | 140,880 | 61.8 |
| hrl2_no_eltra | -0.04 (0.04) | 0.38 (0.53) | 1.68 | 0.03 (0.04) | 0.02 (0.03) | 0.21 (0.18) | 4.77 (4.49) | 0.74 (0.12) | 25.00 (0.00) | 0.00 (0.00) | 66,120 | 56.6 |
| hrl2_no_skb | -0.03 (0.03) | 0.73 (0.88) | 1.95 | 0.05 (0.07) | 0.06 (0.08) | 0.18 (0.17) | 3.48 (3.34) | 0.93 (0.08) | 25.00 (0.00) | 0.00 (0.00) | 140,368 | 61.6 |
| hrl3 | -0.07 (0.06) | 1.67 (1.27) | 3.97 | 0.12 (0.10) | 0.14 (0.11) | 0.42 (0.28) | 8.03 (5.74) | 5.00 (0.57) | 31.00 (0.00) | 0.00 (0.00) | 171,477 | 76.1 |
| ma_10_50 | -12.12 (0.00) | 12.90 (0.00) | 24.43 | 0.35 (0.00) | 0.23 (0.00) | 42.12 (0.00) | 1219.36 (0.00) | 11.12 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| ma_5_20 | -23.37 (0.00) | 23.64 (0.00) | 37.27 | 0.42 (0.00) | 0.23 (0.00) | 86.70 (0.00) | 2346.77 (0.00) | 12.37 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| mean_reversion_z2 | -3.78 (0.00) | 4.98 (0.00) | 10.72 | 0.27 (0.00) | 0.19 (0.00) | 12.47 (0.00) | 377.47 (0.00) | 1.54 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| momentum_12h | -3.42 (0.00) | 4.92 (0.00) | 15.22 | 0.25 (0.00) | 0.16 (0.00) | 9.09 (0.00) | 352.40 (0.00) | 1.39 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| random | -0.67 (0.01) | 3.99 (0.01) | 8.57 | 0.28 (0.00) | 0.33 (0.00) | 3.15 (0.01) | 73.41 (0.16) | 1.17 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |

## Declared comparisons (primary endpoint, paired by seed)

| comparison | kind | mean diff (pp) | 95% CI (t, seeds) | 95% CI (bootstrap, seeds x episodes) | p | p (Holm) | mean weight A / B | turnover A / B |
|---|---|---|---|---|---|---|---|---|
| hrl2 vs flat | superiority | 0.041 | [0.008, 0.074] | [-0.034, 0.132] | 0.018 | 0.053 | 0.065 / 0.349 | 0.21 / 0.43 |
| hrl2 vs hrl3 | noninferiority | 0.037 | [0.006, 0.068] | [0.005, 0.080] | 0.000 | 0.000 | 0.065 / 0.140 | 0.21 / 0.42 |
| hrl2 vs hrl2_no_eltra | superiority | 0.007 | [-0.018, 0.031] | [-0.023, 0.032] | 0.565 | 0.565 | 0.065 / 0.020 | 0.21 / 0.21 |
| hrl2 vs hrl2_no_skb | superiority | -0.006 | [-0.011, -0.000] | [-0.013, -0.000] | 0.041 | 0.081 | 0.065 / 0.060 | 0.21 / 0.18 |
| hrl2 vs buy_and_hold | superiority | 0.172 | [0.156, 0.189] | [-0.082, 0.410] | 0.000 | 0.000 | 0.065 / 1.004 | 0.21 / 1.01 |

Mean weight and turnover (mean over seeds) are reported next to every comparison: a near-cash policy can be non-inferior or indistinguishable without meaning much.


## Compute

| method | env-steps/s (training, excl. compile) | train FLOPs/run (analytic) | latency p50 per level (us, batch 1) |
|---|---|---|---|
| hrl2 | 323,506 | 8.4e+13 | spa nan, eoa nan |
| hrl3 | 262,923 | 8.79e+13 | spa nan, taa nan, eoa nan |
| flat | 367,318 | 1.68e+13 | flat nan |
| hrl2_no_eltra | 353,540 | 1.76e+13 | spa nan, eoa nan |
| hrl2_no_skb | 324,704 | 8.37e+13 | spa nan, eoa nan |
