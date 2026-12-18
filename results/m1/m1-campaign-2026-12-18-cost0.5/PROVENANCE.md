# Provenance of `results/m1/m1-campaign-2026-12-18-cost0.5/`

M1 campaign (secondary), cost scale 0.5, seeds 0-19. It was run on 2026-12-18 from tag
`m1-protocol-frozen` (commit `a171847`; `config.json` records the tag object `325a846`, which
resolves to it) on an RTX 4090 with `tools/campaign_packed.sh (three seeds per pod)` (`docs/protocol-m1.md`, amendments A6 and A7).

- **These are the campaign's original files**: `config.json`, `selection.json`, `per_seed.json`,
  `analysis.json`, `accounting.json`, `throughput.json`, `summary.md` and `logs/`. They were first
  left out of the repository by `results/.gitignore` and restored from branch `data/m1-campaign`
  (commit `90d88e8`). An earlier version of this file said they were lost and recomputed; that
  was wrong.
- **Raw outputs** (training, validation and test pickles, ELTRA states, throughput): asset
  `m1-campaign-2026-12-18-cost0.5-raw.tar.gz` of the GitHub release
  [`m1-campaign-2026-12-18`](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/releases/tag/m1-campaign-2026-12-18),
  checked against the release's `SHA256SUMS` (also `results/m1/m1-campaign-raw-SHA256SUMS`). Not committed.
- **Independent recomputation:** `checks/m1_results.py` recomputes `selection.json` and the merge from
  the raw files (nothing is trained or evaluated) into another directory and compares. `analysis.json`,
  `per_seed.json`, `selection.json` and `throughput.json` are byte-identical to it. `accounting.json`
  differs only in the latency fields, and `summary.md` in the `commit` and `devices` lines and the
  latency column, which the recomputation cannot reproduce (it needs the GPU).
- **Reruns of jobs with no output** (launcher logs in `results/m1/campaign-launch-logs/`): phase A reruns: seeds 15, 16, 17 (1 pod); phase B reruns: seed 3 (1 pod).
  Phase-A reruns are fresh training draws (A3). Incidents and Section 12: protocol A7 and
  `results/m1/CAMPAIGN-2026-12-18.md`.
- Results and interpretation: `docs/m1-results.md`.
