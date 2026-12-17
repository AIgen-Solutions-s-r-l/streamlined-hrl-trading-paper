# SMOKE RUN: NOT A RESULT

This output only shows that the pipeline runs end to end on a tiny budget. Its numbers are not evidence about any method and must not be cited.

- run: `smoke-2026-12-17-recurrent-eoa`, commit `e4f3069e2e50dac5ff48ff9044c3e7e596c80de1` (dirty: False)
- devices: ['cpu'] x 1
- seeds: [0, 1]; test episodes per seed: 40
- horizon 168 h; env-steps per run 8,064; tuning configs per learned arm: 1

Mean over seeds (sd over seeds) of the per-seed mean over test episodes.

| method | net return % | max DD % | episode CVaR95 % | hourly CVaR95 % | turnover x | IS bps | orders/day | decisions/day | tracking gap | params | train s/run |
|---|---|---|---|---|---|---|---|---|---|---|
| buy_and_hold | -0.58 (0.00) | 4.84 (0.00) | 13.44 | 0.72 (0.00) | 1.00 (0.00) | 40.68 (0.00) | 0.14 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| cash | 0.00 (0.00) | 0.00 (0.00) | 0.00 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| flat | -0.27 (0.00) | 2.44 (0.00) | 6.82 | 0.36 (0.00) | 0.60 (0.00) | 18.13 (0.05) | 21.05 (0.06) | 24.00 (0.00) | 0.00 (0.00) | 32,899 | 0.2 |
| hrl2 | -0.23 (0.00) | 2.41 (0.01) | 6.71 | 0.35 (0.00) | 0.52 (0.00) | 14.45 (0.01) | 0.99 (0.00) | 25.00 (0.00) | 0.01 (0.00) | 140,880 | 0.3 |
| hrl2_no_eltra | -0.23 (0.00) | 2.41 (0.00) | 6.71 | 0.35 (0.00) | 0.52 (0.00) | 14.52 (0.09) | 0.97 (0.00) | 25.00 (0.00) | 0.01 (0.00) | 66,120 | 0.2 |
| hrl2_no_skb | -0.23 (0.00) | 2.41 (0.01) | 6.71 | 0.35 (0.00) | 0.52 (0.00) | 14.45 (0.01) | 0.99 (0.00) | 25.00 (0.00) | 0.01 (0.00) | 140,368 | 0.3 |
| hrl3 | -0.24 (0.00) | 2.43 (0.00) | 6.82 | 0.35 (0.00) | 0.55 (0.00) | 15.52 (0.13) | 5.58 (0.01) | 31.00 (0.00) | 0.00 (0.00) | 171,477 | 0.4 |
| ma_10_50 | -3.25 (0.00) | 3.74 (0.00) | 10.00 | 0.34 (0.00) | 10.15 (0.00) | 320.88 (0.00) | 11.45 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| ma_5_20 | -6.40 (0.00) | 6.60 (0.00) | 10.49 | 0.41 (0.00) | 20.80 (0.00) | 640.49 (0.00) | 12.50 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| mean_reversion_z2 | -0.84 (0.00) | 1.74 (0.00) | 4.67 | 0.26 (0.00) | 3.00 (0.00) | 95.40 (0.00) | 1.40 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| momentum_12h | -0.76 (0.00) | 1.42 (0.00) | 4.48 | 0.21 (0.00) | 2.14 (0.00) | 85.81 (0.00) | 1.34 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |
| random | -0.24 (0.10) | 1.42 (0.12) | 3.60 | 0.22 (0.01) | 0.83 (0.09) | 20.49 (2.21) | 1.12 (0.11) | 0.00 (0.00) | 0.00 (0.00) | 0 | 0 |

## Declared comparisons (primary endpoint, paired by seed)

Smoke run: the p-values and intervals below only exercise the analysis code (2 seeds, a few PPO iterations); they are not tests of the hypotheses.

| comparison | kind | mean diff (pp) | 95% CI (t, seeds) | 95% CI (bootstrap, seeds x episodes) | p | p (Holm) |
|---|---|---|---|---|---|---|
| hrl2 vs flat | superiority | 0.037 | [0.019, 0.055] | [0.011, 0.065] | 0.025 | 0.074 |
| hrl2 vs hrl3 | noninferiority | 0.012 | [-0.008, 0.033] | [-0.002, 0.027] | 0.002 | 0.008 |
| hrl2 vs hrl2_no_eltra | superiority | 0.001 | [-0.007, 0.009] | [-0.001, 0.003] | 0.399 | 0.797 |
| hrl2 vs hrl2_no_skb | superiority | -0.000 | [-0.000, 0.000] | [-0.000, 0.000] | 0.711 | 0.797 |
| hrl2 vs buy_and_hold | superiority | 0.350 | [0.343, 0.357] | [-0.360, 1.102] | 0.001 | 0.005 |

## Compute

| method | env-steps/s (training, excl. compile) | train FLOPs/run (analytic) | latency p50 per level (us, batch 1) |
|---|---|---|---|
| hrl2 | 23,617 | 3.08e+10 | spa 14, eoa 19 |
| hrl3 | 22,878 | 3.17e+10 | spa 43, taa 36, eoa 14 |
| flat | 33,620 | 3.66e+09 | flat 13 |
| hrl2_no_eltra | 43,003 | 3.82e+09 | spa 17, eoa 13 |
| hrl2_no_skb | 30,587 | 3.08e+10 | spa 13, eoa 16 |
