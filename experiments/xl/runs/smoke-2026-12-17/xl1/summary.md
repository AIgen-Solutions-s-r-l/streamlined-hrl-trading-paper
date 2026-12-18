# SMOKE RUN: NOT A RESULT

Tiny budget on CPU: this only shows that the pipeline runs end to end. No number here is evidence about any method.

# XL xl1 summary (smoke)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

| ELTRA | inputs | seed | params | epochs | log-loss | bal. acc | macro-F1 | Brier | ECE | delay h | log-loss / filter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64/24 | novol | 0 | 80,136 | 2 | 1.3252 | 0.281 | 0.199 | 0.6894 | 0.0398 | 0.00 | 2.98 |
| 128/72 | novol | 0 | 291,336 | 2 | 1.3618 | 0.257 | 0.156 | 0.7190 | 0.1176 | 2.00 | 3.06 |
| 256/168 | novol | 0 | 1,106,952 | 2 | 1.2950 | 0.284 | 0.208 | 0.6709 | 0.0676 | 1.67 | 2.91 |
| 64/24 | vol | 0 | 80,136 | 2 | 1.2603 | 0.316 | 0.260 | 0.6500 | 0.0841 | 3.00 | 41.05 |
| 64/24 | vol | 1 | 80,136 | 2 | 1.1828 | 0.348 | 0.303 | 0.6107 | 0.1043 | 2.15 | 38.53 |
| 64/72 | vol | 0 | 80,136 | 2 | 1.2956 | 0.320 | 0.259 | 0.6610 | 0.0872 | 4.00 | 42.20 |
| 64/168 | vol | 0 | 80,136 | 2 | 1.3193 | 0.279 | 0.194 | 0.6798 | 0.0338 | nan | 42.98 |
| 128/24 | vol | 0 | 291,336 | 2 | 1.2487 | 0.308 | 0.261 | 0.6570 | 0.1644 | 1.44 | 40.68 |
| 128/72 | vol | 0 | 291,336 | 2 | 1.2273 | 0.311 | 0.268 | 0.6406 | 0.0556 | 2.00 | 39.98 |
| 128/72 | vol | 1 | 291,336 | 2 | 1.2625 | 0.309 | 0.261 | 0.6565 | 0.0778 | 1.40 | 41.13 |
| 128/168 | vol | 0 | 291,336 | 2 | 1.2412 | 0.340 | 0.291 | 0.6311 | 0.0951 | 1.80 | 40.43 |
| 256/24 | vol | 0 | 1,106,952 | 2 | 1.3825 | 0.279 | 0.229 | 0.7380 | 0.1878 | 1.57 | 45.04 |
| 256/72 | vol | 0 | 1,106,952 | 2 | 1.2643 | 0.297 | 0.252 | 0.6631 | 0.1136 | 1.00 | 41.19 |
| 256/168 | vol | 0 | 1,106,952 | 2 | 1.2581 | 0.347 | 0.302 | 0.6467 | 0.1604 | nan | 40.98 |
| 256/168 | vol | 1 | 1,106,952 | 2 | 1.3224 | 0.303 | 0.239 | 0.6805 | 0.0779 | 0.00 | 43.08 |
| filter | novol | - | - | - | 0.4452 | 0.753 | 0.710 | 0.2530 | 0.1007 | 1.00 | 1.00 |
| filter | vol | - | - | - | 0.0307 | 0.983 | 0.991 | 0.0156 | 0.0170 | 0.10 | 1.00 |

Primary contrast: test log-loss, ELTRA 256/168 - 64/24 (diagonal seeds, paired by seed): mean +0.0687, 95 % t-interval [-0.8323, +0.9697] over 2 seeds (descriptive).

## Throughput (this run's device; rates exclude compilation)

- ELTRA h64T24_s0_vol: 8,000 samples, phase-1 5,784/s
- ELTRA h64T24_s1_vol: 8,000 samples, phase-1 5,990/s
- ELTRA h64T72_s0_vol: 8,000 samples, phase-1 2,991/s
- ELTRA h64T168_s0_vol: 8,000 samples, phase-1 1,459/s
- ELTRA h128T24_s0_vol: 8,000 samples, phase-1 3,558/s
- ELTRA h128T72_s0_vol: 8,000 samples, phase-1 1,474/s
- ELTRA h128T72_s1_vol: 8,000 samples, phase-1 1,467/s
- ELTRA h128T168_s0_vol: 8,000 samples, phase-1 655/s
- ELTRA h256T24_s0_vol: 8,000 samples, phase-1 2,155/s
- ELTRA h256T72_s0_vol: 8,000 samples, phase-1 845/s
- ELTRA h256T168_s0_vol: 8,000 samples, phase-1 359/s
- ELTRA h256T168_s1_vol: 8,000 samples, phase-1 364/s
- ELTRA h64T24_s0_novol: 8,000 samples, phase-1 5,929/s
- ELTRA h128T72_s0_novol: 8,000 samples, phase-1 1,468/s
- ELTRA h256T168_s0_novol: 8,000 samples, phase-1 368/s
