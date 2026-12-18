# Run artifacts kept in the repository (NOT RESULTS)

- `smoke-2026-12-17/<experiment>/`: `run_xl.py --experiment all --scale smoke` on CPU (2 seeds,
  4 environments, 48-hour episodes, 2 PPO iterations per fit, tiny ELTRA banks). Summaries,
  manifests, configuration (commit, devices) and throughput. **NOT A RESULT**: it shows that every
  experiment runs end to end; no number in it is evidence about any method. Code: commit
  `d6c756d` (xl0 ran on the same files before they were committed, hence `dirty`; xl4, xl5 and
  xl5ext are `dirty` only because the README was being edited). The final commit changes the
  EOA's PPO batch budget, which does not bind at smoke scale (all assets are kept).
- `bench-cpu-2026-12-17/`: `run_xl.py --experiment xl0 --scale full --bench-envs 128
  --bench-horizon 168 --bench-updates 2 --bench-eltra-steps 10 --bench-infer-windows 16384` on CPU,
  the input of `tools/xl_sizing.py` and `docs/xl-sizing.md`. `uptime.txt`: host load at start
  and end.
- `bench-cpu-2026-12-17-eoa-budget-8M.txt`: the log of an earlier, interrupted run of the same
  benchmark with the first EOA batch budget (8M decisions per update), the source of the memory
  figures in `docs/decisions/XL.md` that motivated the 2M budget.
