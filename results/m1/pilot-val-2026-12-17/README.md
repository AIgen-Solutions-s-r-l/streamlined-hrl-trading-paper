# M1 GPU pilots, 2026-12-17 (validation only)

Code: `846889346f914c16d1a0dbf30b5bd7a86a505c7e` (`origin/v2`). Hardware: RunPod RTX 4090 24 GB, one per seed.

- `raw/`, `logs/`: phase A of `run_campaign.py --scale full` (training + validation, **no test evaluation**) for seeds 0-4, all five learned arms, one GPU per seed. 7-10 min per GPU.
- `bench-4090.json`, `sizing-4090.txt`, `mem-4090.log`: `bench.py --envs 1152,3840` and `tools/sizing.py` on one 4090; GPU memory sampled every 5 s (peak 7,652 MiB).
- `partial-timing-only/`: timing of `run_campaign.py --scale full --seeds 1 --arms hrl2,flat`. This run also evaluated on the frozen **test** split by mistake. Its test outputs (summary, per-seed, analysis, raw, selection, accounting) were deleted **unread**; only config, logs and throughput are kept. To be recorded as a protocol amendment.
- `baselines_val.json` (added afterwards, on CPU): the v1 rules and `cash` on the same **validation** episodes as phase A (`experiments/m1/tools/pilot_val_baselines.py`), needed for H5 and the cash check. Analysis: `checks/m1_power.py` -> `checks/m1_power.out`.
