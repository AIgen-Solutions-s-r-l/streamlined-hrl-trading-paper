# M1 validation pilot with the recurrent (GRU) EOA, 2026-12-17

Code: `c7a3a2b27d481c51a929a445491bfd010b982068` (`origin/v2` after PR #30). RunPod RTX 4090 24 GB, one per seed.
Phase A of `run_campaign.py --scale full` (training + validation, **no test evaluation**), seeds 0-4, all five learned arms.

- Seeds 0, 2, 3, 4: one batch of five pods, about 18-19 min each.
- Seed 1: its first pod was far slower (no arm finished in 35 min, `timeout` exit 124, nothing written). Rerun alone on a fresh pod, same commit: 18.7 min. No output of the failed attempt exists.
- GPU rates with the recurrent EOA: hrl2 ~0.34M, hrl3 ~0.27M, flat ~0.38M env-steps/s (feed-forward EOA: hrl2 1.65M, hrl3 0.80M).
- `baselines_val.json` (added afterwards, on CPU, 2026-12-18): the v1 rules and `cash` on the same **validation** episodes (`experiments/m1/tools/pilot_val_baselines.py`); identical to `../pilot-val-2026-12-17/baselines_val.json` (the rules do not involve the EOA). Analysis: `checks/m1_power.py` -> `checks/m1_power_eoa_gru.out`.
