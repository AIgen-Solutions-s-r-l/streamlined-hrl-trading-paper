# SMOKE RUN: NOT A RESULT

Tiny budget on CPU: this only shows that the pipeline runs end to end. No number here is evidence about any method.

# XL xl4lr summary (smoke)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

- flat|l|5min: lr 0.0001 (validation net return {'0.0001': 0.01054882500000004, '0.0003': 0.010501000000000038, '0.001': 0.01039049999999997})
- flat|l|hourly: lr 0.0001 (validation net return {'0.0001': 0.010892824999999995, '0.0003': 0.010871049999999993, '0.001': 0.010832324999999976})
- flat|m|5min: lr 0.0001 (validation net return {'0.0001': 0.009616299999999967, '0.0003': 0.009614574999999959, '0.001': 0.009582399999999963})
- flat|m|hourly: lr 0.0001 (validation net return {'0.0001': 0.009939849999999972, '0.0003': 0.00993415000000003, '0.001': 0.009917349999999964})
- flat|s|5min: lr 0.0001 (validation net return {'0.0001': 0.005200724999999989, '0.0003': 0.0051761499999999905, '0.001': 0.005087549999999941})
- flat|s|hourly: lr 0.001 (validation net return {'0.0001': 0.005665249999999983, '0.0003': 0.005666274999999971, '0.001': 0.005671499999999996})
- hrl2|l|5min: lr 0.0001 (validation net return {'0.0001': 0.010612324999999978, '0.0003': 0.01060762500000001, '0.001': 0.01059547500000002})
- hrl2|l|hourly: lr 0.0001 (validation net return {'0.0001': 0.010765150000000001, '0.0003': 0.010764475000000051, '0.001': 0.01074942499999998})
- hrl2|m|5min: lr 0.0001 (validation net return {'0.0001': 0.009822149999999974, '0.0003': 0.009816575000000022, '0.001': 0.009800100000000006})
- hrl2|m|hourly: lr 0.0001 (validation net return {'0.0001': 0.00994654999999997, '0.0003': 0.009939875000000015, '0.001': 0.009917449999999994})
- hrl2|s|5min: lr 0.0001 (validation net return {'0.0001': 0.00542292499999994, '0.0003': 0.0054220250000000525, '0.001': 0.005418800000000001})
- hrl2|s|hourly: lr 0.0001 (validation net return {'0.0001': 0.0056830500000000506, '0.0003': 0.005680174999999982, '0.001': 0.005670274999999975})

## Throughput (this run's device; rates exclude compilation)

- fit hrl2@lr0.0001 s/hourly: 192 ticks, 16,513 ticks/s, compile 3.3s
- fit hrl2@lr0.0003 s/hourly: 192 ticks, 16,935 ticks/s, compile 3.2s
- fit hrl2@lr0.001 s/hourly: 192 ticks, 16,765 ticks/s, compile 2.5s
- fit flat@lr0.0001 s/hourly: 192 ticks, 18,003 ticks/s, compile 1.5s
- fit flat@lr0.0003 s/hourly: 192 ticks, 17,754 ticks/s, compile 2.2s
- fit flat@lr0.001 s/hourly: 192 ticks, 16,772 ticks/s, compile 1.5s
- fit hrl2@lr0.0001 s/5min: 192 ticks, 3,063 ticks/s, compile 3.6s
- fit hrl2@lr0.0003 s/5min: 192 ticks, 3,366 ticks/s, compile 2.9s
- fit hrl2@lr0.001 s/5min: 192 ticks, 3,123 ticks/s, compile 2.9s
- fit flat@lr0.0001 s/5min: 192 ticks, 6,247 ticks/s, compile 2.1s
- fit flat@lr0.0003 s/5min: 192 ticks, 6,467 ticks/s, compile 2.7s
- fit flat@lr0.001 s/5min: 192 ticks, 5,721 ticks/s, compile 2.1s
- fit hrl2@lr0.0001 m/hourly: 192 ticks, 8,348 ticks/s, compile 2.6s
- fit hrl2@lr0.0003 m/hourly: 192 ticks, 10,000 ticks/s, compile 2.6s
- fit hrl2@lr0.001 m/hourly: 192 ticks, 9,832 ticks/s, compile 2.6s
- fit flat@lr0.0001 m/hourly: 192 ticks, 13,969 ticks/s, compile 2.3s
- fit flat@lr0.0003 m/hourly: 192 ticks, 13,634 ticks/s, compile 1.7s
- fit flat@lr0.001 m/hourly: 192 ticks, 13,072 ticks/s, compile 1.6s
- fit hrl2@lr0.0001 m/5min: 192 ticks, 1,500 ticks/s, compile 3.9s
- fit hrl2@lr0.0003 m/5min: 192 ticks, 1,467 ticks/s, compile 3.9s
- fit hrl2@lr0.001 m/5min: 192 ticks, 1,424 ticks/s, compile 3.8s
- fit flat@lr0.0001 m/5min: 192 ticks, 4,480 ticks/s, compile 3.0s
- fit flat@lr0.0003 m/5min: 192 ticks, 4,479 ticks/s, compile 2.4s
- fit flat@lr0.001 m/5min: 192 ticks, 4,083 ticks/s, compile 2.3s
- fit hrl2@lr0.0001 l/hourly: 192 ticks, 3,735 ticks/s, compile 2.8s
- fit hrl2@lr0.0003 l/hourly: 192 ticks, 3,452 ticks/s, compile 2.6s
- fit hrl2@lr0.001 l/hourly: 192 ticks, 3,407 ticks/s, compile 3.3s
- fit flat@lr0.0001 l/hourly: 192 ticks, 6,937 ticks/s, compile 2.3s
- fit flat@lr0.0003 l/hourly: 192 ticks, 7,002 ticks/s, compile 1.7s
- fit flat@lr0.001 l/hourly: 192 ticks, 6,526 ticks/s, compile 2.3s
- fit hrl2@lr0.0001 l/5min: 192 ticks, 390 ticks/s, compile 3.1s
- fit hrl2@lr0.0003 l/5min: 192 ticks, 389 ticks/s, compile 3.8s
- fit hrl2@lr0.001 l/5min: 192 ticks, 387 ticks/s, compile 3.8s
- fit flat@lr0.0001 l/5min: 192 ticks, 2,792 ticks/s, compile 2.2s
- fit flat@lr0.0003 l/5min: 192 ticks, 2,687 ticks/s, compile 2.2s
- fit flat@lr0.001 l/5min: 192 ticks, 2,906 ticks/s, compile 2.8s
- ELTRA cache train/base/s/h64T24_s0_vol: 768 windows, 298/s (incl. compile)
- ELTRA cache val/base/s/h64T24_s0_vol: 768 windows, 39,126/s (incl. compile)
- ELTRA cache train/base/l/h64T24_s0_vol: 19,200 windows, 13,636/s (incl. compile)
- ELTRA cache val/base/l/h64T24_s0_vol: 19,200 windows, 92,528/s (incl. compile)
