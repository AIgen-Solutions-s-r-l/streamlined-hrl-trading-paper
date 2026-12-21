# XL xl4lr summary (full)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

- flat|l|5min: lr 0.0003 (validation net return {'0.0001': -0.003133720312499994, '0.0003': -0.0023567968750000095, '0.001': -0.005082773437500002})
- flat|l|hourly: lr 0.0001 (validation net return {'0.0001': -0.003548837499999997, '0.0003': -0.003580514062500005, '0.001': -0.004217560937499998})
- flat|m|5min: lr 0.0003 (validation net return {'0.0001': -0.0060423937499999875, '0.0003': -0.005933751562499994, '0.001': -0.007988457812499997})
- flat|m|hourly: lr 0.0003 (validation net return {'0.0001': -0.005497418749999997, '0.0003': -0.005293885937499996, '0.001': -0.0066798203125000045})
- flat|s|5min: lr 0.0003 (validation net return {'0.0001': -0.0095478859375, '0.0003': -0.009346446874999999, '0.001': -0.011708681250000002})
- flat|s|hourly: lr 0.0003 (validation net return {'0.0001': -0.007640109374999999, '0.0003': -0.0065391843750000015, '0.001': -0.007836192187499997})
- hrl2|l|5min: lr 0.0003 (validation net return {'0.0001': -0.0036889171874999946, '0.0003': -0.003572953124999995, '0.001': -0.003578395312500003})
- hrl2|l|hourly: lr 0.0003 (validation net return {'0.0001': -0.003548701562499994, '0.0003': -0.0034949421875000095, '0.001': -0.003555040625000002})
- hrl2|m|5min: lr 0.001 (validation net return {'0.0001': -0.006072609375000001, '0.0003': -0.005566051562499999, '0.001': -0.005511325000000001})
- hrl2|m|hourly: lr 0.0003 (validation net return {'0.0001': -0.0059772296874999985, '0.0003': -0.005504864062499998, '0.001': -0.005516139062499996})
- hrl2|s|5min: lr 0.001 (validation net return {'0.0001': -0.00908726406249999, '0.0003': -0.0084122375, '0.001': -0.007893954687500012})
- hrl2|s|hourly: lr 0.001 (validation net return {'0.0001': -0.008831517187500006, '0.0003': -0.008449340625000003, '0.001': -0.007942628125000009})

## Throughput (this run's device; rates exclude compilation)

- fit hrl2@lr0.001 s/hourly: 1,013,760 ticks, 126,758 ticks/s, compile 20.5s
- fit flat@lr0.001 s/hourly: 1,013,760 ticks, 134,504 ticks/s, compile 13.7s
- fit hrl2@lr0.001 s/5min: 1,013,760 ticks, 11,435 ticks/s, compile 21.7s
- fit flat@lr0.001 s/5min: 1,013,760 ticks, 12,331 ticks/s, compile 17.0s
- fit hrl2@lr0.001 m/hourly: 1,013,760 ticks, 85,923 ticks/s, compile 19.5s
- fit flat@lr0.001 m/hourly: 1,013,760 ticks, 120,618 ticks/s, compile 12.3s
- fit hrl2@lr0.001 m/5min: 1,013,760 ticks, 11,329 ticks/s, compile 19.0s
- fit flat@lr0.001 m/5min: 1,013,760 ticks, 12,098 ticks/s, compile 16.1s
- fit hrl2@lr0.001 l/hourly: 1,013,760 ticks, 85,168 ticks/s, compile 22.6s
- fit flat@lr0.001 l/hourly: 1,013,760 ticks, 111,059 ticks/s, compile 14.4s
- fit hrl2@lr0.001 l/5min: 1,013,760 ticks, 10,867 ticks/s, compile 20.7s
- fit flat@lr0.001 l/5min: 1,013,760 ticks, 11,724 ticks/s, compile 18.3s
- fit hrl2@lr0.0001 s/hourly: 1,013,760 ticks, 128,845 ticks/s, compile 20.7s
- fit flat@lr0.0001 s/hourly: 1,013,760 ticks, 132,703 ticks/s, compile 13.4s
- fit hrl2@lr0.0001 s/5min: 1,013,760 ticks, 11,208 ticks/s, compile 22.1s
- fit flat@lr0.0001 s/5min: 1,013,760 ticks, 11,951 ticks/s, compile 18.3s
- fit hrl2@lr0.0001 m/hourly: 1,013,760 ticks, 87,885 ticks/s, compile 21.6s
- fit flat@lr0.0001 m/hourly: 1,013,760 ticks, 118,748 ticks/s, compile 12.3s
- fit hrl2@lr0.0001 m/5min: 1,013,760 ticks, 11,074 ticks/s, compile 19.3s
- fit flat@lr0.0001 m/5min: 1,013,760 ticks, 11,827 ticks/s, compile 16.9s
- fit hrl2@lr0.0001 l/hourly: 1,013,760 ticks, 84,503 ticks/s, compile 22.9s
- fit flat@lr0.0001 l/hourly: 1,013,760 ticks, 110,756 ticks/s, compile 15.3s
- fit hrl2@lr0.0001 l/5min: 1,013,760 ticks, 10,705 ticks/s, compile 21.2s
- fit flat@lr0.0001 l/5min: 1,013,760 ticks, 11,411 ticks/s, compile 18.1s
- fit hrl2@lr0.0003 s/hourly: 1,013,760 ticks, 124,221 ticks/s, compile 18.2s
- fit flat@lr0.0003 s/hourly: 1,013,760 ticks, 130,545 ticks/s, compile 13.0s
- fit hrl2@lr0.0003 s/5min: 1,013,760 ticks, 11,052 ticks/s, compile 21.1s
- fit flat@lr0.0003 s/5min: 1,013,760 ticks, 11,694 ticks/s, compile 15.9s
- fit hrl2@lr0.0003 m/hourly: 1,013,760 ticks, 84,281 ticks/s, compile 15.9s
- fit flat@lr0.0003 m/hourly: 1,013,760 ticks, 115,898 ticks/s, compile 11.3s
- fit hrl2@lr0.0003 m/5min: 1,013,760 ticks, 10,967 ticks/s, compile 19.7s
- fit flat@lr0.0003 m/5min: 1,013,760 ticks, 11,589 ticks/s, compile 16.5s
- fit hrl2@lr0.0003 l/hourly: 1,013,760 ticks, 81,197 ticks/s, compile 20.2s
- fit flat@lr0.0003 l/hourly: 1,013,760 ticks, 106,127 ticks/s, compile 14.4s
- fit hrl2@lr0.0003 l/5min: 1,013,760 ticks, 10,540 ticks/s, compile 20.9s
- fit flat@lr0.0003 l/5min: 1,013,760 ticks, 11,218 ticks/s, compile 18.5s
- ELTRA cache train/base/s/h64T24_s0_vol: 1,474,560 windows, 184,207/s (incl. compile)
- ELTRA cache val/base/s/h64T24_s0_vol: 92,160 windows, 13,432/s (incl. compile)
- ELTRA cache train/base/l/h64T24_s0_vol: 36,864,000 windows, 1,918,461/s (incl. compile)
- ELTRA cache val/base/l/h64T24_s0_vol: 2,304,000 windows, 287,929/s (incl. compile)
- ELTRA cache train/base/s/h64T24_s0_vol: 1,474,560 windows, 181,359/s (incl. compile)
- ELTRA cache val/base/s/h64T24_s0_vol: 92,160 windows, 13,404/s (incl. compile)
- ELTRA cache train/base/l/h64T24_s0_vol: 36,864,000 windows, 1,945,424/s (incl. compile)
- ELTRA cache val/base/l/h64T24_s0_vol: 2,304,000 windows, 295,982/s (incl. compile)
- ELTRA cache train/base/s/h64T24_s0_vol: 1,105,920 windows, 134,831/s (incl. compile)
- ELTRA cache train/base/l/h64T24_s0_vol: 27,648,000 windows, 1,625,822/s (incl. compile)
