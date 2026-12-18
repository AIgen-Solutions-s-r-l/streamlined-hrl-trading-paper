# SMOKE RUN: NOT A RESULT

Tiny budget on CPU: this only shows that the pipeline runs end to end. No number here is evidence about any method.

# XL xl0 summary (smoke)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

- ELTRA h=64 T=24: 13,378 samples/s
- ELTRA h=64 T=72: 4,023 samples/s
- ELTRA h=64 T=168: 1,687 samples/s
- ELTRA h=128 T=24: 4,648 samples/s
- ELTRA h=128 T=72: 1,670 samples/s
- ELTRA h=128 T=168: 699 samples/s
- ELTRA h=256 T=24: 2,573 samples/s
- ELTRA h=256 T=72: 867 samples/s
- ELTRA h=256 T=168: 380 samples/s
- hrl2 s/hourly: 16,430 ticks/s (market pass 47,641/s)
- flat s/hourly: 16,786 ticks/s (market pass 35,898/s)
- hrl2 s/5min: 3,416 ticks/s (market pass 45,931/s)
- flat s/5min: 5,468 ticks/s (market pass 35,983/s)
- hrl2 m/hourly: 9,150 ticks/s (market pass 18,827/s)
- flat m/hourly: 14,748 ticks/s (market pass 14,210/s)
- hrl2_no_eltra m/hourly: 8,669 ticks/s (market pass 13,100/s)
- hrl2_filter m/hourly: 8,629 ticks/s (market pass 16,892/s)
- hrl2 m/5min: 1,462 ticks/s (market pass 19,237/s)
- flat m/5min: 4,184 ticks/s (market pass 14,308/s)
- hrl2 l/hourly: 3,371 ticks/s (market pass 10,530/s)
- flat l/hourly: 6,740 ticks/s (market pass 5,035/s)
- hrl2 l/5min: 362 ticks/s (market pass 10,396/s)
- flat l/5min: 2,681 ticks/s (market pass 5,167/s)
- hrl3 l/5min: 377 ticks/s (market pass 11,273/s)
- hrl2_cap l/5min: 236 ticks/s (market pass 10,539/s)
