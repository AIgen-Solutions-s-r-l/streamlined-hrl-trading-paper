# XL xl1 summary (full)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

| ELTRA | inputs | seed | params | epochs | log-loss | bal. acc | macro-F1 | Brier | ECE | delay h | log-loss / filter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64/24 | novol | 0 | 80,136 | 4 | 0.9633 | 0.505 | 0.529 | 0.5426 | 0.0090 | 1.32 | 1.34 |
| 128/72 | novol | 0 | 291,336 | 3 | 0.9595 | 0.514 | 0.535 | 0.5414 | 0.0066 | 1.27 | 1.34 |
| 256/168 | novol | 0 | 1,106,952 | 3 | 0.9437 | 0.520 | 0.540 | 0.5314 | 0.0102 | 1.26 | 1.32 |
| 64/24 | vol | 0 | 80,136 | 4 | 0.8162 | 0.585 | 0.607 | 0.4680 | 0.0072 | 1.04 | 6.41 |
| 64/24 | vol | 1 | 80,136 | 6 | 0.8198 | 0.578 | 0.603 | 0.4699 | 0.0080 | 1.03 | 6.44 |
| 64/24 | vol | 2 | 80,136 | 5 | 0.8154 | 0.584 | 0.606 | 0.4677 | 0.0134 | 1.05 | 6.40 |
| 64/72 | vol | 0 | 80,136 | 4 | 0.8077 | 0.603 | 0.620 | 0.4615 | 0.0029 | 1.01 | 6.34 |
| 64/168 | vol | 0 | 80,136 | 6 | 0.7904 | 0.610 | 0.626 | 0.4532 | 0.0094 | 1.03 | 6.21 |
| 128/24 | vol | 0 | 291,336 | 4 | 0.8305 | 0.592 | 0.610 | 0.4758 | 0.0138 | 1.07 | 6.52 |
| 128/72 | vol | 0 | 291,336 | 3 | 0.8166 | 0.574 | 0.598 | 0.4674 | 0.0066 | 1.05 | 6.41 |
| 128/72 | vol | 1 | 291,336 | 3 | 0.8106 | 0.586 | 0.609 | 0.4647 | 0.0118 | 1.01 | 6.36 |
| 128/72 | vol | 2 | 291,336 | 3 | 0.8150 | 0.583 | 0.605 | 0.4666 | 0.0058 | 1.04 | 6.40 |
| 128/168 | vol | 0 | 291,336 | 4 | 0.8002 | 0.604 | 0.618 | 0.4591 | 0.0186 | 1.01 | 6.28 |
| 256/24 | vol | 0 | 1,106,952 | 3 | 0.8327 | 0.567 | 0.591 | 0.4774 | 0.0165 | 1.04 | 6.54 |
| 256/72 | vol | 0 | 1,106,952 | 3 | 0.8174 | 0.570 | 0.595 | 0.4679 | 0.0206 | 1.04 | 6.42 |
| 256/168 | vol | 0 | 1,106,952 | 3 | 0.7990 | 0.592 | 0.614 | 0.4569 | 0.0070 | 1.02 | 6.27 |
| 256/168 | vol | 1 | 1,106,952 | 3 | 0.8010 | 0.587 | 0.611 | 0.4581 | 0.0035 | 1.03 | 6.29 |
| 256/168 | vol | 2 | 1,106,952 | 3 | 0.7966 | 0.594 | 0.616 | 0.4567 | 0.0068 | 1.01 | 6.25 |
| filter | novol | - | - | - | 0.7169 | 0.728 | 0.731 | 0.3758 | 0.0127 | 0.82 | 1.00 |
| filter | vol | - | - | - | 0.1274 | 0.955 | 0.954 | 0.0578 | 0.0067 | 0.09 | 1.00 |

Primary contrast: test log-loss, ELTRA 256/168 - 64/24 (diagonal seeds, paired by seed): mean -0.0183, 95 % t-interval [-0.0205, -0.0160] over 3 seeds (descriptive).

## Throughput (this run's device; rates exclude compilation)

- ELTRA h256T168_s0_vol: 5,257,216 samples, phase-1 14,768/s
- ELTRA h256T168_s0_novol: 5,257,216 samples, phase-1 15,001/s
- ELTRA h64T24_s2_vol: 8,079,360 samples, phase-1 178,440/s
- ELTRA h64T72_s0_vol: 6,668,288 samples, phase-1 71,936/s
- ELTRA h128T24_s0_vol: 6,668,288 samples, phase-1 129,515/s
- ELTRA h128T72_s1_vol: 5,257,216 samples, phase-1 51,820/s
- ELTRA h256T72_s0_vol: 5,257,216 samples, phase-1 34,164/s
- ELTRA h256T168_s1_vol: 5,257,216 samples, phase-1 14,664/s
- ELTRA h128T72_s0_novol: 5,257,216 samples, phase-1 53,180/s
- ELTRA h64T24_s0_vol: 6,668,288 samples, phase-1 170,223/s
- ELTRA h64T24_s1_vol: 9,490,432 samples, phase-1 199,558/s
- ELTRA h64T168_s0_vol: 9,490,432 samples, phase-1 31,054/s
- ELTRA h128T72_s0_vol: 5,257,216 samples, phase-1 48,719/s
- ELTRA h128T72_s2_vol: 5,257,216 samples, phase-1 51,869/s
- ELTRA h128T168_s0_vol: 6,668,288 samples, phase-1 21,866/s
- ELTRA h256T24_s0_vol: 5,257,216 samples, phase-1 89,709/s
- ELTRA h256T168_s2_vol: 5,257,216 samples, phase-1 14,557/s
- ELTRA h64T24_s0_novol: 6,668,288 samples, phase-1 193,110/s
