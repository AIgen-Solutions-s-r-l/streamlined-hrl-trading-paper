# Decisions, edge search (issues #1, #8)

Scope: predeclared, non-RL strategy batches on the Binance replay (`experiments/edge/`,
`docs/protocol-real-e1.md`). Nothing here changes the paper. Results are development evidence only.

## Batch E1

| Date | Decision | Reason |
|---|---|---|
| 2026-12-17 | Grid of exactly ten selectable trials: Codex's eight (four scores × {ungated, BTC 90-day gate}) and Gemini's two (volatility-managed BTC/ETH trend-to-cash; ridge + convex cost-aware optimizer with a no-trade band). Controls and matched benchmarks are reported but cannot be selected. K = 10. | Task specification. Merges both reviews' E1 proposals into one family, so multiplicity is counted once. |
| 2026-12-17 | Gemini's two trials use the same 21-day cycle, execution, costs and exits as Codex's eight. Their unspecified constants were set without looking at any E1 data: per-sleeve target volatility 50% a year, trend = `ret_90d` > 0, λ = 2 on weekly variance, linear cost at a 20% trade, position cap 0.2, no-trade band 0.02. | The reviews do not fix these values. Using a common clock makes the ten trials comparable, and the matched benchmarks and stress cells identical. |
| 2026-12-17 | Hold between decisions is implemented in the runner as a parent of −q for compulsory sales and 0 elsewhere, not as `decide(target = current weights)`. | Re-deriving units from float32 weights creates tiny spurious trades. Compulsory exits must still run every hour. |
| 2026-12-17 | Threshold for a credible 1.5 is SR* = 2.716 (one-sided 5% Bonferroni over K = 10 against SR ≤ 1.5, iid Gaussian planning SE over 1642 days). It is fixed before results and does not depend on outcomes. | The debiased-point alternative (2.24) depends on cross-trial dispersion, which is an outcome. Of the two quantities the reviews proposed, the stricter one also fits a "credible claim". |
| 2026-12-17 | PBO uses CSCV over the nine test blocks (4/5 splits in both directions, 252 splits) as specified by the task. The 18-quarter version Codex proposed is a sensitivity. | Nine is odd, so equal halves are impossible. Using both directions keeps the split symmetric. |
| 2026-12-17 | Validation segments are not used. | No E1 trial has a parameter to select. Ridge is fitted on train with a fixed penalty. |
| 2026-12-17 | The runner truncates host arrays at 2026-07-01 00:00 UTC. | Guarantees that 2026-H2 is never in memory during E1. |
| 2026-12-17 | The preregistration commit was made locally before any strategy was computed on market returns. It was not pushed by the author: the session's harness pushes the branch at the end. Its hash, and the git history showing that it precedes the runner and results commits, are the evidence. | The harness instruction for this session forbids pushing. |
| 2026-12-17 | Attempt 1 of the full run (runner `cbed2c0`) failed when it wrote the ledger (`gzip.open` has no `mtime` argument), after computing every batch. Nothing was written and no return was displayed. The writer was fixed (`a86cef2`, no other change) and the run repeated identically. Both logs are in `results/edge/e1/run_attempt{1,2}.log`. | The protocol says to rerun infrastructure failures identically and record them. |
| 2026-12-17 | After the results, the only change to `checks/e1_stats.py` was to print PBO with its counts and five decimals. | The nine-block and 18-quarter PBO agreed to four decimals (113/252 against 21,800/48,620). The counts show that this is a coincidence and that the two computations are separate. A brute-force recomputation of one split matched. |
| 2026-12-17 | **E1 is negative** under the fixed rule: no trial meets any of its four conditions (best net SR 0.56 against SR* 2.716; best DSR 0.55; PBO 0.448; best SR at cost ×2 0.46). No runner-up is promoted, and nothing in the grid or the rule is changed. The cumulative trial count for the edge search is now K = 10. | `docs/e1-results.md`, `checks/e1_stats.out`. |
