# M1 campaign summary (full)

**Cost sensitivity: every cost component x 2. Secondary analysis, outside the Holm family of the primary campaign (docs/protocol-m1.md Sec. 8); its p-values are descriptive.**

- run: `m1-campaign-2026-12-18-cost2`, commit `a171847b091bae8992c8cf44ba2a50a27477443d (recomputed, see PROVENANCE.md)` (dirty: False)
- devices: ['n/a: merge recomputed on CPU'] x 0
- seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]; test episodes per seed: 5120
- horizon 720 h; env-steps per run 20,000,000; tuning configs per learned arm: 3

Mean over seeds (sd over seeds) of the per-seed mean over test episodes.

| method | net return % | max DD % | episode CVaR95 % | hourly CVaR95 % | mean weight | turnover x | IS bps | orders/day | decisions/day | tracking gap | params | train s/run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| buy_and_hold | -0.61 (0.00) | 10.26 (0.00) | 21.81 | 0.76 (0.00) | 1.01 (0.00) | 1.01 (0.00) | 81.47 (0.00) | 0.03 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| cash | 0.00 (0.00) | 0.00 (0.00) | 0.00 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| flat | -0.21 (0.26) | 3.57 (4.95) | 7.57 | 0.26 (0.37) | 0.35 (0.49) | 0.39 (0.47) | 27.91 (36.10) | 1.18 (1.83) | 24.00 (0.00) | 0.00 (0.00) | 32,899 | 147.3 |
| hrl2 | -0.00 (0.00) | 0.02 (0.02) | 0.07 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.01) | 0.17 (0.25) | 0.30 (0.19) | 25.00 (0.00) | 0.00 (0.00) | 140,880 | 176.3 |
| hrl2_no_eltra | -0.01 (0.02) | 0.08 (0.09) | 0.32 | 0.01 (0.01) | 0.00 (0.00) | 0.04 (0.04) | 1.42 (1.86) | 0.58 (0.11) | 25.00 (0.00) | 0.00 (0.00) | 66,120 | 151.8 |
| hrl2_no_skb | -0.00 (0.00) | 0.02 (0.02) | 0.06 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.01) | 0.14 (0.21) | 0.28 (0.19) | 25.00 (0.00) | 0.00 (0.00) | 140,368 | 168.7 |
| hrl3 | -0.05 (0.12) | 1.09 (2.68) | 2.28 | 0.08 (0.20) | 0.10 (0.26) | 0.15 (0.37) | 6.51 (15.67) | 1.07 (1.91) | 31.00 (0.00) | 0.00 (0.00) | 171,477 | 214.7 |
| ma_10_50 | -22.52 (0.00) | 22.91 (0.00) | 38.90 | 0.50 (0.00) | 0.23 (0.00) | 42.52 (0.00) | 2259.35 (0.00) | 11.04 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| ma_5_20 | -40.26 (0.00) | 40.38 (0.00) | 56.87 | 0.62 (0.00) | 0.23 (0.00) | 87.41 (0.00) | 4035.30 (0.00) | 12.32 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| mean_reversion_z2 | -7.38 (0.00) | 7.98 (0.00) | 15.04 | 0.33 (0.00) | 0.19 (0.00) | 12.51 (0.00) | 737.89 (0.00) | 1.54 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| momentum_12h | -6.66 (0.00) | 7.61 (0.00) | 24.02 | 0.31 (0.00) | 0.16 (0.00) | 9.14 (0.00) | 675.97 (0.00) | 1.39 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| random | -1.40 (0.01) | 4.31 (0.01) | 9.37 | 0.28 (0.00) | 0.33 (0.00) | 3.15 (0.01) | 146.19 (0.32) | 1.17 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |

## Declared comparisons (primary endpoint, paired by seed)

| comparison | kind | mean diff (pp) | 95% CI (t, seeds) | 95% CI (bootstrap, seeds x episodes) | p | p (Holm) | mean weight A / B | turnover A / B |
|---|---|---|---|---|---|---|---|---|
| hrl2 vs flat | superiority | 0.208 | [0.085, 0.330] | [0.078, 0.369] | 0.002 | 0.007 | 0.001 / 0.349 | 0.00 / 0.39 |
| hrl2 vs hrl3 | noninferiority | 0.050 | [-0.008, 0.108] | [0.000, 0.123] | 0.000 | 0.000 | 0.001 / 0.103 | 0.00 / 0.15 |
| hrl2 vs hrl2_no_eltra | superiority | 0.012 | [0.003, 0.020] | [0.005, 0.021] | 0.009 | 0.019 | 0.001 / 0.004 | 0.00 / 0.04 |
| hrl2 vs hrl2_no_skb | superiority | -0.000 | [-0.000, -0.000] | [-0.001, -0.000] | 0.043 | 0.043 | 0.001 / 0.001 | 0.00 / 0.00 |
| hrl2 vs buy_and_hold | superiority | 0.612 | [0.611, 0.613] | [0.339, 0.869] | 0.000 | 0.000 | 0.001 / 1.008 | 0.00 / 1.01 |

Mean weight and turnover (mean over seeds) are reported next to every comparison: a near-cash policy can be non-inferior or indistinguishable without meaning much.


## Compute

| method | env-steps/s (training, excl. compile) | train FLOPs/run (analytic) | latency p50 per level (us, batch 1) |
|---|---|---|---|
| hrl2 | 113,466 | 8.4e+13 | spa nan, eoa nan |
| hrl3 | 93,142 | 8.79e+13 | spa nan, taa nan, eoa nan |
| flat | 135,743 | 1.68e+13 | flat nan |
| hrl2_no_eltra | 131,768 | 1.76e+13 | spa nan, eoa nan |
| hrl2_no_skb | 118,571 | 8.37e+13 | spa nan, eoa nan |
