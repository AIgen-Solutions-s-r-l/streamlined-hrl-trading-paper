# Release checklist for v2

Compiled on 2026-12-18 against the release gates and the Definition of Done of
[`docs/review/2026-12-17-revision-plan-v2.md`](review/2026-12-17-revision-plan-v2.md).

**Verdict: not ready for release.** Of the eight gates, none is met, 7 are partly met and 1 is not met. Of the six
Definition of Done items, 2 are met, 2 are partly met and 2 are not met.

Status words: **met** = evidence in the repository; **partly met** = the missing part is stated;
**not met**. A review by a model is never counted as a human review.

## What blocks the release

**Only the author can do these**

1. **Approve the manuscript and the errata** (`docs/errata.md`, `docs/errata/`). No approval is on
   record (DoD 6, gate 7).
2. **Decide on the AI-use statement.** Answer the four questions in
   `docs/ai-use-statement-draft.md`, fix the text and have it added to the paper.
3. **Decide what to do with the unverified v1 figures** (list below). The Definition of Done asks
   that every number lead to an artifact, and these do not. Either remove them or accept them, marked,
   as an exception and record the decision.
4. **Make the evidence accessible**, or say in the paper that it is not. The repository, its release
   and AlphaPulse are private, there is no licence file, and the M1 release is a pre-release. Anyone
   outside the organization can reproduce nothing.
5. **Accept the scope**: a proposal with two negative studies, no HRL on real data and no final
   out-of-sample test. If that is not acceptable, the experiments below come first.
6. **Close issues #1, #4, #5, #8, #12 and #13**, or say what is missing.
7. **Fix the release**: date (the source prints the day of the build), commit, tag, PDF with scalable
   fonts, and the SSRN upload.

**Only a new experiment can do these** (none is needed if the author accepts the scope in point 5)

- **Final out-of-sample test on real data.** Calendar 2027 is reserved and starts in January. No rule
  qualified for it, so there is nothing to test yet.
- **HRL on real data**, under its own preregistered protocol. Code for it exists
  (`experiments/xl/`), with smoke runs only.
- **Net return of the v1 baselines.** It needs a rerun with costs and stored trade counts. The
  comparison on the same simulator with costs (Table 8) answers the same question on another setup.
- **The oracle bound of +0.078 pp.** A script that solves the stated Bellman problem would verify or
  refute it. Until then it stays "not verified".

**Work that needs neither**

- Regime shares of the v1 runs: they can be recounted from the committed simulator copy with seed 42,
  as `checks/leakage_audit.py` already does for prices.
- An audit of the whole manuscript by someone who did not write it (gate 5).
- Citation numbers are typed by hand. They match the list today; `\cite` would keep them so.

## Release gates

| # | Gate | Status | Evidence | What is missing |
|---|---|---|---|---|
| 1 | Archive v1, its code and results; branch and one issue per item; do not overwrite | **partly met** | `v1/` unchanged since tag `v1-ssrn-5458097` (`git diff v1-ssrn-5458097 HEAD -- v1` is empty); branch `v2`; issues #1–#13; result file, simulator and strategies copied from AlphaPulse `7e29554d` | The script that ran the v1 study is only in the private AlphaPulse repository |
| 2 | Correct mathematics, simulator and units; regression tests | **partly met** | M2, M3, C, D, E, M6 in the errata; `checks/run_all.sh` (13 jobs, outputs identical on 2026-12-18); tests in `experiments/*/tests` | The regime shares of the v1 runs were not regenerated (M2). No CI runs the tests: they run by hand |
| 3 | Freeze protocol, splits, comparators and analysis before outcomes; dated amendments | **partly met** | M1: tag `m1-protocol-frozen`, amendments A1–A8 with dates. Edge search: `1133bb2`, `823c2dd`, `b89bc9f`. Basis audit: `f5ac560` | Disclosed exceptions: E5's returns against zero were known before its protocol; the basis audit was amended twice after results; M1's rerun rule was met only in part (A7) |
| 4 | Run baselines, HRL, ablations and out-of-sample validation; keep failures and negatives | **partly met** | M1 campaigns (`results/m1/`), 17 trials (`results/edge/trials.json`), failed attempts and their logs kept | No out-of-sample validation on real data; HRL never run on real data |
| 5 | Regenerate metrics and manuscript; consistency audit independent of the authors of the changes | **partly met** | `checks/economics.py` checks 34 registered values against source and text, and rebuilds the ranking table | Tables and text are not generated from the register; most M1 and real-data table cells are not compared by a script; no independent audit by a person |
| 6 | Adversarial review: mathematical, statistical, bibliographic, empirical; every P0 resolved or withdrawn; residual P1/P2 recorded | **partly met** | Reviews in `docs/edge-review-*.md`, `docs/autoresearch-review-1.md`, `docs/m1-gpu-sizing-review-codex.md` and in the pull requests; `docs/bibliography-check.md`; P0 table below | All by models. The bibliography was checked on metadata and abstracts, not on full texts |
| 7 | Re-run the artifacts in a clean environment; final human review | **partly met** | 2026-12-18, clean clone: checks, M1 statistics from the release, basis audit from the archive, test suites (`README.md`, "Reproduce") | M1 training, E1/E4/E5 backtests and the panel build were not re-run. No human review |
| 8 | Publish with changelog, corrections and new results | **not met** | Errata and decisions are written | Points 1–7 above |

## Definition of Done

| # | Item | Status | Evidence and gap |
|---|---|---|---|
| 1 | No open P0 that compromises a retained claim | **partly met** | On the evidence, every P0 claim is corrected, withdrawn or marked (table below). Issues #1, #4 and #5 are still open, and the author has not accepted the resolution |
| 2 | Every number and figure leads to a verifiable artifact | **not met** | The map is in `README.md`. The figures listed below have no artifact, and they are still printed, marked unverified |
| 3 | Every mathematical result has assumptions and a derivation or source | **partly met** | `docs/claims.md`, Appendix C, `checks/m6_theory.py`. Gaps: the capacity heuristic has no derivation (stated, not evaluated); the attention layer is assumed (stated); the oracle bound is not verified (stated) |
| 4 | No equivalence, superiority or significance from absence of evidence; no exploratory endpoint promoted | **met** | H1, H3 and H4 reported as not supported; H2 limited to near-cash policies; the post-hoc 6.27 labelled as not a test; the basis audit not counted as a trial and disclosed |
| 5 | Negative results kept; conclusions in proportion | **met** | Abstract, §§10–12; 17 of 17 trials reported; the logs of failed runs are kept, their partial outputs are not |
| 6 | Human approval of manuscript and errata | **not met** | None on record |

## Review items

| Item | Acceptance criterion | Status | Gap |
|---|---|---|---|
| M1 (P0) | Comparison table with results per seed and intervals; no HRL claim from baselines | **met**, issue #1 open | Per-seed results are in `results/m1/*/per_seed.json`, not in the paper. Coordination overhead between levels was not measured as such |
| M2 (P0) | One configuration or a formal mapping; tests on the generator; regime statistics regenerated | **partly met**, issue closed | The regime shares of the v1 runs are still v1's, marked unverified |
| M3 (P0) | Derivation and solver agree within a stated tolerance | **met** | – |
| M4 (P0/P1) | Every inferential claim has a test or interval; no pseudo-replication | **met**, issue #4 open | The real-data search has no power analysis (stated) |
| M5 (P0) | No obsolete value; automatic audit; every estimate traceable | **partly met**, issue #5 open | Net return, alpha, capacity and operating costs are not estimated (stated) |
| M6 (P1) | Register of claims, theorems, assumptions and sources | **met** | – |
| A (P1) | Related work compared; references verified | **met** | Abstracts only for citation support |
| B (P1) | Leakage controls shown, real data, frozen final test | **partly met**, issue #8 open | Contract matching uses later prices; costs not calibrated; HRL not run on real data; final test not run |
| C (P1) | Risk and portfolio conventions | **met** | – |
| D (P2) | Complexity; measured latency with hardware, batch, precision, percentiles | **met** for single networks | The latency of a complete decision was not measured |
| E (P1) | Metric consistency | **partly met**, issue closed | The 18 daggered values of Table 4 are v1's and do not match the result file |
| F (P2) | Global editing | **met** as far as listed in `docs/errata/F.md`, issue #12 open | Hand-typed citation numbers. §§5–8 still describe generic practice at length; cutting them is an author's choice |
| G (P1) | Commit, manifests, seeds, dependencies, logs, scripts, one command; AI-use statement | **partly met**, issue #13 open | Private access, no licence, statement not approved |

## Figures printed without an artifact

All are marked in the text. "Remove" is the recommendation unless the author has a source.

| Where | Figure | Recommendation |
|---|---|---|
| §6.3 | Crypto spreads; impact parameters $\lambda\approx0.1$, $\gamma\approx0.6$; cost rates of the \$10M example | Remove, or cite a source |
| §6.4 | Regime detection accuracy 78.4% and 71.2% | Remove |
| §6.5 | $\sigma=15.2\%$, IR $=1.87$ (inputs of v1's withdrawn capacity) | Keep as a record of the withdrawal, or remove |
| §6.6 | Adverse selection figures; fill-rate decay; Table 2; VaR 15.2% and 28.7% | Remove |
| §6.7 | Power, bandwidth and co-location figures | Remove |
| §7.1 | Regulatory statements (MiCA, SEC), without a source | Cite or remove |
| §7 | Compliance costs, adaptation frequency, online-learning overhead, defensive-strategy costs | Remove |
| §9.2 | Regime shares of the v1 runs; 17,424 data points (quoted as v1's error) | Regenerate the shares; keep the second |
| §9.4, Table 4 | 18 daggered values (the file's values are given in the text) | Replace the 12 that the file holds; remove the six worst drawdowns, which it does not hold |
| §9.7 | v1's list of ten seeds; runtime of 5–10 minutes | Keep as a record, or remove |
| §11.4 | Excess of the two ideas rejected without an audit: at most 0.76% and −0.95% a year | Add a script for the arithmetic, or remove |
| Abstract, §§10.4, 12 | Oracle bound of +0.078 pp, and the statement that the simulator leaves no relevant edge | Verify with a script, or remove |
