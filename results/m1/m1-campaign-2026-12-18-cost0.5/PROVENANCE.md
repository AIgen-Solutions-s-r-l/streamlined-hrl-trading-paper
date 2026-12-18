# Provenance of `results/m1/m1-campaign-2026-12-18-cost0.5/`

M1 campaign, cost scale 0.5, seeds 0-19. It was run on 2026-12-18 from tag `m1-protocol-frozen`
(commit `a171847`) with `tools/campaign.sh` or `tools/campaign_packed.sh`
(`docs/protocol-m1.md`, amendment A6).

- **Raw outputs** (training, validation and test pickles, ELTRA states, throughput): asset
  `m1-campaign-2026-12-18-cost0.5-raw.tar.gz` of the GitHub release
  [`m1-campaign-2026-12-18`](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/releases/tag/m1-campaign-2026-12-18),
  checked against the release's `SHA256SUMS`. Not committed.
- **The files in this directory are recomputed, not the campaign's originals.** The campaign's
  merge outputs, `config.json`, logs and record were never committed and are not available.
  `checks/m1_results.py` recomputes `selection.json` with the frozen `select_configs` (validation
  rows only) and the other files with the frozen `merge_and_summarize`, applied to the stored test
  outputs. Nothing is trained or evaluated, and the merge is deterministic.
- **Latency is not reported.** The batch-1 latency microbenchmark per level needs the campaign
  GPU and is not reproducible elsewhere, so its fields are NaN.
- The `commit` and `devices` lines in `summary.md` describe this recomputation, not the
  campaign. There is no `config.json`.
- Results and interpretation: `docs/m1-results.md`.
