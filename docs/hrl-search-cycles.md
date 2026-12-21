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

## Cycle `mandate-rates` (2026-12-21): GPU rates of the mandate arms

**Plan** (section 8.2, row 2, GPU pilot). Committed before its run.

- **Why.** On CPU the mandate arms run at 145 (H) and 124 (F) simulated hours per second with 64
  environments (`mandate-build`). Two scalings of that rate put one simulator cycle of section 8.2
  row 3 between 63 and 234 GPU-hours, 11 to 42 times the 5.6 GPU-hours planned. No simulator cycle
  is reserved before the rate is measured on the GPU.
- **What runs.** One pod with one RTX 4090: `run_mandate.py --scale full --stage bench` with 32,
  64, 128, 192 and 256 environments per program, each in its own process and output directory, so
  that a size that runs out of memory is recorded and does not stop the others. Three timed PPO
  iterations per arm after compilation.
- **What is varied.** The number of environments per program only. No arm is trained beyond the
  timed updates, nothing is evaluated, and no shortfall is computed.
- **What it decides.** The rate and the memory of H and F as a function of the number of
  environments. From them, an amendment to section 8.2 fixes the size of a simulator cycle the
  budget can pay (hours per fit, seeds, environments per program), the same for both arms.
- **Reservation.** Estimate 1.5 USD (reserved 3 USD), run `mandate-rates-gpu`.

## Infrastructure runs (2026-12-21): the launcher's own tests

Not a cycle: these pods ran no experiment code. They are entered in the ledger by hand because
they were billed against the programme's 1,000 USD.

- `launcher-test`: one RTX 4090 pod for 12 minutes, to check `tools/runpod_job.py` (detached
  start, periodic sync, the pod removing itself at its watchdog delay).
- `launcher-deadline-test`: two RTX 4090 pods, to check a deadline that needs no ssh. The
  provider's `terminateAfter` field was accepted but not enforced (the pod was still there 8
  minutes after it, and the test terminated it). A timer in the container's start command removed
  the second pod on time. The launcher uses the second mechanism.
