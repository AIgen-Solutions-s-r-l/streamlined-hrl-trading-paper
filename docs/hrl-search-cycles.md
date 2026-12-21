# HRL search: plans of the exploration cycles

Each cycle of the HRL search's exploration phase (`docs/hrl-search.md`, section 2.1) is a set of
runs launched under one written plan, committed before the cycle runs. Its identifier is the
`cycle` field of its ledger rows (`results/hrl-search/ledger.jsonl`). Outcomes of exploration
cycles are exploratory: they are counted and listed, never reported as findings or effect sizes.

## Cycle `mandate-build` (2026-12-21): building the mandate task in the simulator

**Plan** (section 8.2, row 2, CPU part; section 8.4, step 3). Committed before any of its runs.

- **What is built.** The simulator's mandate task of section 4.3 (execution account, settlement,
  shortfall and its cost/timing parts), the arms H and F of section 4.4, the mandatory controls,
  the campaign script `experiments/xl/run_mandate.py` and the ledger wiring of section 6.
- **What runs, on CPU only** (nothing billed, no GPU):
  1. a smoke run of the campaign script end to end (4 environments, 2 PPO iterations per fit,
     4 evaluation episodes): it checks the code path; its numbers are not results;
  2. the non-RL controls (TWAP to the deadline, immediate, hourly slice, passive-first) on the
     development evaluation set at full scale (`eval` sub-stream 0, 256 episodes of 168 hours),
     with the doubled-cost check and the equal-weight tape, giving `MRE_dev`;
  3. a learning check of the training loop on a deliberately easy variant (preset s, 48-hour
     episodes, volatility x 0.1, no jumps, temporary impact x 10, no participation cap), where
     immediate execution is expensive and waiting is nearly free: the learned executors must
     beat immediate execution there;
  4. CPU throughput of one PPO iteration of H and F at the full scale's shapes, for the GPU
     estimate of one simulator cycle (section 8.2, row 3).
- **What is varied.** Nothing: H and F have the programme's defaults (`xl/marms.py`), and no
  learned arm is trained at full scale.
- **What it can show.** That the code runs, that the controls' costs on the development set are
  what they are (fixed rules, not arms), and that PPO lowers the shortfall of both arms on a task
  where that is easy. It cannot show anything about H against F on the programme's task.

**As run** (2026-12-21, commit `c102ec6`, CPU, nothing billed): 5 runs, 0 failed, 0 abandoned,
0 GPU-hours (`mandate-build-smoke`, `-controls`, `-learn`, `-bench`, `-bench-alone`; the
throughput measurement was repeated alone on the host because the first shared it with two other
jobs, with the same rates). Outcomes: `docs/decisions/XL.md` (2026-12-21) and
`results/hrl-search/cpu-*-2026-12-21/`.
