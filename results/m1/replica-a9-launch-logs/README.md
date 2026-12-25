# Launch record of the three replications under amendment A9

Replications of the three M1 campaigns with `--bars consistent` (`docs/protocol-m1.md`, amendment A9), run on
2026-12-24 and 25 (UTC) on RunPod, one RTX 4090 per job, code at commit `49dc927` (git tree of
`experiments/m1/`: `8b2ef8ae0654638ac9bf2fd0b89489a1d4c55ec0`).

- `replica_all.log`: the driver's log, in order: every attempt of every seed and phase, the selection, the
  integrity check of A9 item 4 and the merge, for the three campaigns.
- `replica.sh`, `replica_all.sh`: the driver (operator paths replaced by `<operator>`). It adds one thing to the
  commands of A9 item 8: before the program starts, a pod must report JAX's GPU backend, otherwise the attempt
  ends there. A pod whose CUDA does not initialise would otherwise run the program on its CPU until the time limit.
- `a9_integrity.py`: the integrity check (the seven rule methods, value by value against the original); its
  output is `a9_integrity.txt` in each campaign's folder. All three passed: 1,680 arrays compared, none different.
- `a9_read.py` and `a9_*_read.txt`: a first reading of each replica next to its original by A9 item 5, made by the
  operator from the merged files. The committed check of the write-up replaces it.
- `launcher/`: the launcher's log of every attempt. `no-result/`: the pod's output of the attempts that wrote
  no result, where a pod existed. Nothing from such an attempt was read for outcomes or reused.
- `aborted-launch/`: a first launch of the primary replica at 23:01 UTC was stopped by the operator after about
  three minutes, before any pod had finished its set-up, because the launch command carried a ten-minute limit.
  Its pods were removed and it was relaunched at 23:05.

## Attempts that wrote no result (28), with their causes

None was rerun because of an outcome: in every case the program had not started, or no pod existed.

| Campaign | Phase | Seed | Attempt | Cause |
|---|---|---:|---:|---|
| primary | A | 4 | 1 | pod hung during set-up, before the program started; stopped by the time limit |
| primary | A | 16 | 1 | pod hung during set-up, before the program started; stopped by the time limit |
| primary | B | 9 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 11 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 14 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 12 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 0 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 8 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 5 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 13 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 3 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 7 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 4 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 1 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 10 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 2 | 1 | launcher: concurrent `git fetch` failed on the operator machine; no pod was created |
| primary | B | 14 | 2 | pod never answered on ssh (10 minutes), removed |
| cost0.5 | A | 5 | 1 | pod without a usable GPU (CUDA initialisation failed); stopped by the backend check before the program started |
| cost0.5 | A | 8 | 1 | pod without a usable GPU (CUDA initialisation failed); stopped by the backend check before the program started |
| cost0.5 | B | 12 | 1 | pod without a usable GPU (CUDA initialisation failed); stopped by the backend check before the program started |
| cost0.5 | B | 1 | 1 | pod hung during set-up, before the program started; stopped by the time limit |
| cost2 | A | 14 | 1 | pod without a usable GPU (CUDA initialisation failed); stopped by the backend check before the program started |
| cost2 | A | 2 | 1 | pod without a usable GPU (CUDA initialisation failed); stopped by the backend check before the program started |
| cost2 | A | 12 | 1 | pod without a usable GPU (CUDA initialisation failed); stopped by the backend check before the program started |
| cost2 | A | 10 | 1 | pod without a usable GPU (CUDA initialisation failed); stopped by the backend check before the program started |
| cost2 | A | 4 | 1 | pod hung during set-up, before the program started; stopped by the time limit |
| cost2 | A | 8 | 1 | pod hung during set-up, before the program started; stopped by the time limit |
| cost2 | A | 19 | 1 | pod hung during set-up, before the program started; stopped by the time limit |

No run was impossible in the sense of A9 item 8, and no value was imputed.

## Cost

About 25 USD of pod time spent on commands (primary 8.2, cost 0.5x 7.6, cost 2x 8.9, from the launcher logs at
0.89 USD per GPU-hour on 130 pods and 0.34 on 7), plus the pods' start-up time, which the logs do not time: roughly 28 to 30 USD
billed. The account was recharged during the runs, so the balance does not give the exact figure.

## Raw files

`raw/` of each campaign (ELTRA states, parameters, training curves, validation and test episodes) is in the
GitHub release `m1-replica-a9-2026-12-25`; checksums in `results/m1/m1-replica-a9-raw-SHA256SUMS`.
