# Decisions, review item G (reproducibility)

| Date | Decision | Reason |
|---|---|---|
| 2026-12-18 | One command, `checks/run_all.sh`, re-runs the checks that need only committed files, with pinned versions, and compares the outputs with Git. | The plan asks for an end-to-end command. Training and backtests need a GPU campaign or 10 GB of market data, so they stay separate steps in the README. |
| 2026-12-18 | The README maps tables to scripts, data and commits by hand. | The LaTeX is not generated from the register; a generated map would have suggested that it is. |
| 2026-12-18 | The AI-use statement is a draft in `docs/`, not a paragraph of the paper. | It commits the author, who has not approved it. It states only what commits and pull requests show. |
| 2026-12-18 | The basis audit is three rows of headline numbers in `metrics/metrics.yaml`; the excess is "illustrative". | It is arithmetic on quotes, not the return of a simulated book. |
| 2026-12-18 | The release is called not ready. | No human approval, unverified figures still printed, private repository. `docs/release-checklist.md` gives the status of each gate. |
