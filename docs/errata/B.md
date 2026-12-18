# Errata v1 → v2, review item B (leakage and real data)

Page numbers refer to `v1/paper_overleaf_safe.pdf`. Evidence: `docs/b-leakage-audit.md` and
`checks/leakage_audit.out`.

| Item | v1 location | Problem | v2 resolution | Status |
|---|---|---|---|---|
| B | p. 12, §5.1 | Event-time alignment, as-of joins, survivorship handling, synchronization and feature lineage listed without saying they are not implemented. The code behind the results has none of them as described. | Each marked planned, with what the experiments actually do. | fixed (implementation: open) |
| B | p. 13, §5.3 and validation techniques | Walk-forward and out-of-sample testing described as part of the method. | Marked planned / not done. | fixed (evaluation: open) |
| B | p. 8, confidence head | Separate validation set "to avoid data leakage"; the prototype does not train this head. | Marked planned. | fixed |
| B | p. 10, notes on targets | Return targets presented as reducing leakage; in the prototype LSTM the target is contained in its input. | Text says so. The code is outside this repository. | fixed (code: open) |
| B | p. 14, §6.1 | "Rigorous statistical principles" with no statement of scope. | Scope stated: synthetic, one instrument, no split. | fixed |
| B | p. 16, regime detection | HMM accuracy 78.4% / 71.2% and persistence figures: no artifact. "All regime [detections] use only historical data up to t-1": the experiments have no regime detector. | Figures marked unverified; look-ahead statement turned into a planned requirement. | unverified |
| B | pp. 17-18 | Adverse selection figures, LUNA/FTX/COVID loss table and VaR validation read as real-data results: no artifact. | Marked unverified. | unverified |
| B | p. 24, §9.1-9.2 | No statement that results are synthetic-only; ELTRA/SPA/EOA listed as the validation framework; "realistic bid-ask spreads" although no strategy uses them. | Scope paragraph added; components labelled design; microstructure bullet corrected. | fixed |
| B | p. 24, p. 28 onwards | 12 scenarios treated as diverse samples. The four conditions of a horizon are linear rescalings of one seeded path. | Stated in §9 and limitations; robustness and consistency claims withdrawn. | claim withdrawn |
| B | pp. 28-30, §9.5 | "Outperformed all others in 11 out of 12 scenarios (91.7%)". The result file gives 8 of 12. | Replaced with 8 of 12. | fixed |
| B | pp. 30-31, §9.6 | "Statistically significant results with confidence intervals" (none computed); regime detection and hierarchical risk control "confirmed" or "demonstrated" (neither used). | Claims withdrawn or restated as untested. | claim withdrawn |
| B | pp. 31-32, limitations | "Simplified transaction cost models"; "market impact models are linear". The runs charge no cost at all. No mention of leakage controls. | Limitations corrected and completed. | fixed |
| B | p. 28, "Performance by Market Condition" and the bullets quoting it | Values do not match per-condition means in the result file (e.g. +8.56% is one 90-day run). | Not changed here: belongs to the table rebuild (M5), which added the run horizon per row and the per-condition means (`docs/errata/M5.md`). | fixed |
| B | p. 12, §5.1 (second pass) | v2 still described every control as planned, although the real-data pipeline has since implemented most of them. | Each item now separates the baseline study from the real-data pipeline, and names what is missing there: spot-perpetual matching on the whole overlap, no ingestion delay, no feature store, three arrays not hashed in E4's post-hoc run. | fixed; contract matching open |
| B | pp. 31–32 (limitations, future work); v2 M1 limitations, conclusion and abstract | v2 said that an evaluation on real data was pending. | New section "Search for an Edge on Real Data: a Negative Result" reports batches E1, E4 and E5 (17 trials, all negative), the post-hoc Sharpe of 6.27 against zero next to −4.42 in excess of T-bills, and the limits found by the external review. Abstract, contributions, limitations, future work and conclusion agree with it. Numbers: `checks/e1_stats.out`, `checks/e4_stats.out`, `checks/e5_stats.out`, `checks/e5_prereg.out`. | fixed; HRL on real data and final test open |
| B | p. 18, flash-crash table | v2 said that no reported experiment uses real data, which is no longer true. | Says that the real-data search does not reproduce the table. | unverified |
| B | p. 13, §5.3 (second pass) | v2 said that the reported experiments have no walk-forward evaluation. | Says what exists (nine consecutive blocks of development data, simple rules) and what does not (final test; HRL). | fixed |
