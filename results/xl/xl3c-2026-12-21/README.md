# XL-3 (c) on the real-data replay, 2026-12-21 (EXPLORATORY)

`run_xl.py --experiment xl3c --scale full` on CPU (host s01, commit `57b1cdd`, nothing billed),
from the campaign `xl-2026-12-21`: XL-1, XL-2 and XL-3 directories rebuilt from the release of
that name (archives checked against `../xl-2026-12-21/raw-SHA256SUMS`, then made read-only), and
the development-only copy of the panel (`envs_real/dev_copy.py`, checked with `--verify` before
the run) with `HRL_DEV_ONLY=1`. Plan: `docs/hrl-search-cycles.md`; ledger run
`xl3c-cpu-2026-12-21`; write-up: `docs/xl-results.md`, Section 4 (c). No claim of the paper may
rest on it (`docs/protocol-xl.md`).

- `summary.json`, `summary.md`: per-unit (seed x fold) summaries of every arm on the replay, the
  source's description and the 54 episode starts.
- `manifest.json`, `config_shard0.json`, `logs/`, `run.log` (with `/usr/bin/time -v`),
  `uptime.txt` (host load at start and end).
- `raw-SHA256SUMS`: the per-episode file `raw/xl3c_shard0.pkl`, not committed.

Paths in the committed text files write the home directory as `~` and the repository as
`<repo>`; the run used the absolute paths, so `--stage merge` in this directory would need them
restored.
