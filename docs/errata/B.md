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
| B | p. 28, "Performance by Market Condition" and the bullets quoting it | Values do not match per-condition means in the result file (e.g. +8.56% is one 90-day run). | Not changed here: belongs to the table rebuild (M5). | open |
