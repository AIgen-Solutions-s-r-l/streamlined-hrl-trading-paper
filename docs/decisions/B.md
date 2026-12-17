# Decisions, review item B

| Date | Decision | Reason |
|---|---|---|
| 2026-12-17 | The v1 pipeline is AlphaPulse `7e29554d`; code added later is reported separately and not credited to the paper's results. | Regenerated prices match the committed result file; later code produced none of its numbers. |
| 2026-12-17 | A copy of `market_simulator.py` from that commit is kept in `checks/data/`. | The check runs without access to AlphaPulse, as for the result file (item E). |
| 2026-12-17 | "11 out of 12" is replaced by 8 of 12 here, although the ranking tables belong to other items. | The sentence sits in passages this item rewrites and the result file contradicts it. |
| 2026-12-17 | Abstract and conclusion are not edited. | Parallel review tasks; the needed changes are listed in the pull request. |
| 2026-12-17 | The evaluation plan proposes a prospective final test (calendar 2027). | Later AlphaPulse scripts already use data up to mid-2026, so no past period is certifiably unseen. |
