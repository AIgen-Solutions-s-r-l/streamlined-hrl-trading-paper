# Release checklist for v2

Compiled on 2026-12-18 against the release gates and the Definition of Done of
[`docs/review/2026-12-17-revision-plan-v2.md`](review/2026-12-17-revision-plan-v2.md). Updated on
2026-12-21 after the author's decisions of that day (`docs/decisions.md`): the unsourced v1 figures
are removed or recomputed, the AI-use statement is in the paper without its pending sentences, the
venues are SSRN and arXiv (`docs/arxiv-submission.md`), and the public release is prepared, not
performed (`docs/public-release-audit.md`). Updated on 2026-12-22: the HRL search has ended
(`docs/hrl-search-results.md`), so the release no longer waits for it. Updated on 2026-12-25: the
execution study stopped for futility. Updated on 2026-12-29: the author approved the paper and the errata (last amendment below).

**Verdict: approved by the author, not released yet.** On 2026-12-29 the author approved the paper and the errata and authorised the
operator to make the repository public. The operator switched the visibility and published the pre-releases the same day (point 4 below). Still open: the scope, the issues, the date, the tag, the uploads, the question of the
appendix and the arXiv endorsement (points 5, 6, 7, 10 and 11 below). Of the eight gates, none is met in full, 7 are partly met and 1 is not
met. Of the six Definition of Done items, 3 are met and 3 are partly met.

Status words: **met** = evidence in the repository; **partly met** = the missing part is stated;
**not met**. A review by a model is never counted as a human review.

## What blocks the release

**Only the author can do these**

1. ~~Approve the manuscript and the errata.~~ Done on 2026-12-29: "Letto tutto, approvo" ("I have read everything, I approve"), on `v2` at commit
   `a183a75` (`docs/decisions.md`, entry of that date, which also lists what changed in the paper afterwards).
2. ~~Complete the AI-use statement.~~ Done on 2026-12-29: the two sentences on the author's reading, approval and responsibility are in the
   paper with the date, and the sentence on human review is corrected (`docs/ai-use-statement-draft.md`).
3. ~~Decide what to do with the unverified v1 figures.~~ Decided on 2026-12-21 (remove; recompute
   what committed files hold) and applied: table below, last column.
4. **Make the evidence accessible.** Decided and authorised, not performed yet. The repository is opened as it is (2026-12-22), and on 2026-12-29 the author
   authorised the operator to do it now. The licences and the notices are in place, and the paper and the README say the public state. **Done on 2026-12-29, 21:40 UTC, by the operator:** the repository is public and the fourteen pre-releases are published as releases; the README, the paper's source and a release asset were then fetched without logging in (HTTP 200 each). Before the switch the operator scanned all refs (381 commits), the five archives of the two newest releases and the text of issues, pull requests, comments and releases for credentials: nothing but the known false positive.
   Scan for credentials, repeated on 2026-12-29 with gitleaks 8.30.1 because the last one (2026-12-22, `docs/public-release-audit.md`) came before
   pull requests #90 to #126 and the two releases of 2026-12-25: all refs of a fresh mirror clone (381 commits), the working tree and the five archives of
   those two releases. One hit, the false positive already known (a cache key in `experiments/xl/runs/real-smoke-2026-12-21/report.json`). Not
   repeated: the GitHub text of the newer pull requests and the logs of GitHub Actions.
5. **Accept the scope**: a proposal with two negative studies, a search for an advantage of the hierarchy
   that ended without a confirmed result (§12 of the paper), a preregistered execution study stopped for futility
   (§13), no full-scale comparison of hierarchical
   and flat agents on real data, and no final out-of-sample test. The search was the author's decision of
   2026-12-21 and stopped by the author's decision of 2026-12-22 (amendment A7). Nothing in it is
   pending. *Open: the author approved the paper on 2026-12-29 and was not asked about the scope separately.*
6. **Close issues #1, #4, #5, #8, #12 and #13**, or say what is missing. *Open: not asked on 2026-12-29.* On GitHub #13 is
   already closed, by the orchestrator, since 2026-12-22, although the release that it covers is not done. The other five are open.
7. **Fix the release**: the date in `\date{}` (fixed to "December 2026" in the source, to be set to
   the release date), commit, tag, PDF with scalable fonts, and the uploads to SSRN and arXiv: "The day of the release" below. *Open: the date is
   set on the day of the upload (the author's decision of 2026-12-29).*
8. ~~Decide the licence of the two new releases and of `results/exec-study/`.~~ Decided on 2026-12-29: "CC BY 4.0 come le altre" ("CC BY 4.0 like the
   others"), published with the others. `m1-replica-a9-2026-12-25`, `exec-study-2026-12-25` and `results/exec-study/` are in the README's map, and the two
   releases in `NOTICE`. Both files now count fourteen data releases. Every tracked file matches a row of the map.
9. ~~Decide whether §11 (the search on real data) moves to an appendix.~~ Decided on 2026-12-26: it stays in the body.
10. **Decide whether the extended reconstruction of v1 and the infrastructure notes move to an appendix**, as the second review of 2026-12-26 proposed
   (pull request #124). They are where they were. *Open: not asked on 2026-12-29.*
11. **Obtain the arXiv endorsement** for q-fin.TR, the primary category chosen on 2026-12-29. The author has none yet and will ask for one:
   `docs/arxiv-endorsement-request.md`.

## The day of the release: the author's steps, in this order

**Changed on 2026-12-29.** The repository is opened before the day of the uploads, so steps 5 and 6 come first. The paper (§9.7) and the README
already say that the repository is public: step 5 was done the same day (2026-12-29, 21:40 UTC), so they say what is true. Do not
circulate a PDF built from it before step 5.

1. **Read and approve** the paper, the errata (`docs/errata.md`, `docs/errata/`) and the AI-use statement. *Done on 2026-12-29 for the paper and
   the errata at commit `a183a75`, and for the two sentences of the statement (`docs/decisions.md`).* The few sentences changed afterwards are listed there; no reading of them by the author
   is on record, so look at them before the upload. Not done: write there that you accept the scope (point 5 above), and close the issues of point 6, or say what is missing.
2. **Settle the one open point on Binance.** *Done on 2026-12-24: the author declared the use non-commercial on the three points below (`docs/decisions.md`).* Its terms, and the licence of the results, allow non-commercial use only. Write next to
   the approval: (a) which purpose permitted by the terms applies (§4.1: "academic research" or "non-commercial open-source data science
   evaluations", for example); (b) that the data and the results serve no product, client or sale; (c) that the places of publication are free,
   without advertising, paywall or subscription, and not meant to bring clients (Binance's FAQ 15). If one of these does not hold, stop: commercial
   use needs a written agreement with Binance.
3. **Bring the text to the public state.** *Done on 2026-12-29:* the two sentences and the corrected sentence on human review in "Use of AI Tools",
   `\releasedtrue` in `manuscript/paper.tex`, the README. **Left for the day of the upload:** set `\date{}`, run `checks/run_all.sh`, build with
   `latexmk -pdf` where `lmodern` or `cm-super` is installed (node s02 has `lmodern`: the build of 2026-12-29 gave 75 pages, Type 1 fonts only, no
   error, no undefined reference and no overfull box). Merge into `v2`.
4. **Tag the release commit**, and keep its PDF for step 7.
5. **Switch the visibility to public** (GitHub: Settings, General, Danger Zone). *Done by the operator on 2026-12-29, 21:40 UTC, on the author's authorisation of that day.* It cannot be undone in practice: others can copy everything
   at once. The fourteen pre-releases become readable at this moment. Then open the README and one release asset in a private
   browser window, without logging in.
6. **Publish the fourteen pre-releases as releases** (*done by the operator on 2026-12-29, after step 5*): `m1-campaign-2026-12-18`, `m1-replica-a9-2026-12-25`,
   `xl-2026-12-21`, `exec-study-2026-12-25` and the ten `hrl-search-mandate-sim-*`. On
   each release page, "Edit", untick "Set as a pre-release"; or `gh release edit <tag> --prerelease=false`.
7. **Upload** (`docs/arxiv-submission.md`). First look up which licence v1 has on SSRN; the arXiv abstract
   names v1's number.
   - *arXiv:* the TeX source, with the **non-exclusive distribution licence 1.0**. The choice is final for that version.
   - *SSRN:* the PDF, with **no Creative Commons licence**. *Chosen on 2026-12-24:* a separate paper, grouped with v1 at your request, which keeps both PDFs
     ("Revise" would replace the v1 PDF).
8. **Record the release**: gate 8 and the verdict of this checklist, the SSRN and arXiv numbers in the README, and issue #13 (point 6 above).

**Only a new experiment can do these** (none is needed if the author accepts the scope in point 5)

- **Final out-of-sample test on real data.** Calendar 2027 is reserved and starts in January. No rule
  qualified for it, so there is nothing to test yet.
- **HRL against a flat agent on real data**, under a new protocol. The HRL search withdrew that venue
  (amendment A4): under the replay's cost model, the development data could not meet the minimum effect and
  the cost condition of a pass together. The code exists
  (`experiments/xl/`). It was run at smoke scale, and simulator-trained policies were replayed
  as exploration (XL-3 (c)).
- **Net return of the v1 baselines.** It needs a rerun with costs and stored trade counts. The
  comparison on the same simulator with costs (Table 8) answers the same question on another setup.
- ~~The oracle bound of +0.078 pp.~~ Removed from the paper on 2026-12-21 with the statements
  resting on it (`docs/decisions/M1.md`). A bound on the attainable edge in the simulator would need
  a new derivation for the M1 environment.

**Work that needs neither**

- ~~Regime shares of the v1 runs.~~ Recounted on 2026-12-21 (`checks/v1_regime_shares.py`).
- An audit of the whole manuscript by someone who did not write it (gate 5).
- Citation numbers are typed by hand. They match the list today; `\cite` would keep them so.

## Release gates

| # | Gate | Status | Evidence | What is missing |
|---|---|---|---|---|
| 1 | Archive v1, its code and results; branch and one issue per item; do not overwrite | **partly met** | `v1/` unchanged since tag `v1-ssrn-5458097` (`git diff v1-ssrn-5458097 HEAD -- v1` is empty); branch `v2`; issues #1–#13; result file, simulator and strategies copied from AlphaPulse `7e29554d` | The script that ran the v1 study is only in the private AlphaPulse repository |
| 2 | Correct mathematics, simulator and units; regression tests | **partly met** | M2, M3, C, D, E, M6 in the errata; `checks/run_all.sh` (15 jobs, outputs identical on 2026-12-22); regime shares of the v1 runs recounted (`checks/v1_regime_shares.out`); tests in `experiments/*/tests` | No CI runs the tests: they run by hand |
| 3 | Freeze protocol, splits, comparators and analysis before outcomes; dated amendments | **partly met** | M1: tag `m1-protocol-frozen`, amendments A1–A10 with dates (A9 fixes the reading of the replication before it ran, A10 records it). Edge search: `1133bb2`, `823c2dd`, `b89bc9f`. Basis audit: `f5ac560`. HRL search: `docs/hrl-search.md`, amendments A1–A8 | Disclosed exceptions: the HRL search's rules changed after exploration outcomes (A6); E5's returns against zero were known before its protocol; the basis audit was amended twice after results; M1's rerun rule was met only in part (A7) |
| 4 | Run baselines, HRL, ablations and out-of-sample validation; keep failures and negatives | **partly met** | M1 campaigns (`results/m1/`), 17 trials (`results/edge/trials.json`), the HRL search's ledger with every run (`results/hrl-search/ledger.jsonl`), failed attempts and their logs kept | No out-of-sample validation on real data; no full-scale comparison of HRL with a flat agent on real data |
| 5 | Regenerate metrics and manuscript; consistency audit independent of the authors of the changes | **partly met** | `checks/economics.py` checks 36 registered values against source and text, and rebuilds the ranking table; `checks/hrl_search_results.py` checks §12's counts; `checks/exec_paper.py` checks every number of §13 | Tables and text are not generated from the register; most M1 and real-data table cells are not compared by a script; no independent audit by a person |
| 6 | Adversarial review: mathematical, statistical, bibliographic, empirical; every P0 resolved or withdrawn; residual P1/P2 recorded | **partly met** | Reviews in `docs/edge-review-*.md`, `docs/autoresearch-review-1.md`, `docs/m1-gpu-sizing-review-codex.md` and in the pull requests; `docs/bibliography-check.md`; P0 table below | All by models. The bibliography was checked on metadata and abstracts, not on full texts |
| 7 | Re-run the artifacts in a clean environment; final human review | **partly met** | 2026-12-18, clean clone: checks, M1 statistics from the release, basis audit from the archive, test suites (`README.md`, "Reproduce") | M1 training, E1/E4/E5 backtests and the panel build were not re-run. The author read the whole paper and the errata (2026-12-29); no human review of the code or of the result files is on record |
| 8 | Publish with changelog, corrections and new results | **not met** | Errata and decisions are written; venues decided (SSRN, arXiv), their requirements in `docs/arxiv-submission.md`; public-release audit in `docs/public-release-audit.md` | The visibility switch and the publication of the pre-releases, by the operator after the merge of 2026-12-29; then points 5, 6, 7, 10 and 11 above |

## Definition of Done

| # | Item | Status | Evidence and gap |
|---|---|---|---|
| 1 | No open P0 that compromises a retained claim | **partly met** | On the evidence, every P0 claim is corrected, withdrawn or marked (table below). The author approved the paper and the errata on 2026-12-29. Issues #1, #4 and #5 are still open, and the author was not asked about them |
| 2 | Every number and figure leads to a verifiable artifact | **partly met** | The map is in `README.md`. The figures listed below are removed or recomputed (2026-12-21). One external input remains, marked in the text: the staking yield of 2.98% behind one rejected carry variant (§11.4). Most M1 and real-data table cells trace to a check output but are not compared with the text by a script (gate 5) |
| 3 | Every mathematical result has assumptions and a derivation or source | **partly met** | `docs/claims.md`, Appendix C, `checks/m6_theory.py`. Gaps: the capacity heuristic has no derivation (stated, not evaluated); the attention layer is assumed (stated). The oracle bound is no longer cited |
| 4 | No equivalence, superiority or significance from absence of evidence; no exploratory endpoint promoted | **met** | H1, H3 and H4 reported as not supported; H2 limited to near-cash policies; the post-hoc 6.27 labelled as not a test; the basis audit not counted as a trial and disclosed; §12 reports the HRL search as counts and labelled exploration, with no estimate and no test; §13 reports the execution study as uninformative, with no estimate and no test |
| 5 | Negative results kept; conclusions in proportion | **met** | Abstract, §§10–14; 17 of 17 trials reported; the logs of failed runs are kept, their partial outputs are not |
| 6 | Human approval of manuscript and errata | **met** | The author, 2026-12-29, on `v2` at commit `a183a75`: `docs/decisions.md`, entry of that date; stated in the paper, "Use of AI Tools" |

## Review items

| Item | Acceptance criterion | Status | Gap |
|---|---|---|---|
| M1 (P0) | Comparison table with results per seed and intervals; no HRL claim from baselines | **met**, issue #1 open | Per-seed results are in `results/m1/*/per_seed.json`, not in the paper. Coordination overhead between levels was not measured as such |
| M2 (P0) | One configuration or a formal mapping; tests on the generator; regime statistics regenerated | **met**, issue closed | Regime shares of the v1 runs recounted (2026-12-21); detector accuracies removed |
| M3 (P0) | Derivation and solver agree within a stated tolerance | **met** | – |
| M4 (P0/P1) | Every inferential claim has a test or interval; no pseudo-replication | **met**, issue #4 open | The real-data search has no power analysis (stated) |
| M5 (P0) | No obsolete value; automatic audit; every estimate traceable | **partly met**, issue #5 open | Unsourced economic figures removed (2026-12-21). Net return, alpha, capacity and operating costs are not estimated (stated) |
| M6 (P1) | Register of claims, theorems, assumptions and sources | **met** | – |
| A (P1) | Related work compared; references verified | **met** | Abstracts only for citation support |
| B (P1) | Leakage controls shown, real data, frozen final test | **partly met**, issue #8 open | Contract matching uses later prices; costs not calibrated; no full-scale comparison of HRL with a flat agent on real data; final test not run |
| C (P1) | Risk and portfolio conventions | **met** | – |
| D (P2) | Complexity; measured latency with hardware, batch, precision, percentiles | **met** for single networks | The latency of a complete decision was not measured |
| E (P1) | Metric consistency | **met**, issue closed | Risk table rebuilt from the result file and asserted by `checks/execution_units.py` (2026-12-21) |
| F (P2) | Global editing | **met** as far as listed in `docs/errata/F.md`, issue #12 open | Hand-typed citation numbers. §§5–8 still describe generic practice at length; cutting them is an author's choice |
| G (P1) | Commit, manifests, seeds, dependencies, logs, scripts, one command; AI-use statement | **partly met** | Access: the operator opens the repository after the merge of 2026-12-29 (licences complete). AI-use statement complete in the paper. Issue #13 is closed on GitHub (point 6 above) |

## Figures printed without an artifact

All were marked in the text until 2026-12-21. The author decided that day to remove them, replacing
what committed files can recompute. Errata rows in `docs/errata.md` give each v1 page.

| Where | Figure | Recommendation (2026-12-18) | Done (2026-12-21) |
|---|---|---|---|
| §6.3 | Crypto spreads; impact parameters $\lambda\approx0.1$, $\gamma\approx0.6$; cost rates of the \$10M example | Remove, or cite a source | Removed; model kept with symbolic parameters |
| §6.4 | Regime detection accuracy 78.4% and 71.2% | Remove | Removed |
| §6.5 | $\sigma=15.2\%$, IR $=1.87$ (inputs of v1's withdrawn capacity) | Keep as a record of the withdrawal, or remove | Removed |
| §6.6 | Adverse selection figures; fill-rate decay; Table 2; VaR 15.2% and 28.7% | Remove | Removed, table included (later tables renumbered) |
| §6.7 | Power, bandwidth and co-location figures | Remove | Removed |
| §7.1 | Regulatory statements (MiCA, SEC), without a source | Cite or remove | Removed |
| §7 | Compliance costs, adaptation frequency, online-learning overhead, defensive-strategy costs | Remove | Removed, with the numbers of v1's alpha-decay table |
| §9.2 | Regime shares of the v1 runs; 17,424 data points (quoted as v1's error) | Regenerate the shares; keep the second | Shares recounted (`checks/v1_regime_shares.out`); 17,424 removed from the text, kept in the errata |
| §9.4, Table 4 (now 3) | 18 daggered values (the file's values are given in the text) | Replace the 12 that the file holds; remove the six worst drawdowns, which it does not hold | Done; every cell asserted by `checks/execution_units.py` |
| §9.7 | v1's list of ten seeds; runtime of 5–10 minutes | Keep as a record, or remove | Removed |
| §11.4 | Excess of the two ideas rejected without an audit: at most 0.76% and −0.95% a year | Add a script for the arithmetic, or remove | Script added (`checks/carry_variants.py`); the external staking yield is marked as not checked |
| Abstract, §§10.4, 12 | Oracle bound of +0.078 pp, and the statement that the simulator leaves no relevant edge | Verify with a script, or remove | Removed with the statements resting on it; the text says the attainable edge is unknown |

## Amendments

Each amendment: date, what changed, why. The verdict and the tables above are not rewritten by an
amendment.

**2026-12-21: the release waits for the HRL search.** The author decided that the paper does not
close on the negative results (`docs/hrl-search.md`, decision 1). Point 5 of "What blocks the
release", as updated the same day, offers two branches. The experiments on the hierarchy either stay
out of the paper, or the release waits for them and for their own protocol. This decision takes the
second branch.

- The protocol is `docs/hrl-search.md`.
- The release waits for the end of the HRL search: a confirmed pass, the 1,000 USD cap, all five
  confirmation attempts spent, or the author's stop (its section 9).
- Accepting today's scope is therefore not a way to release now.
- "HRL on real data" under "Only a new experiment can do these" is now part of that programme, as
  real-data exploration cycles. Their results are exploratory. A real-data claim needs the
  programme's 2026-H2 confirmation.
- Whatever the programme's outcome, M1's confirmatory result and the closed edge search (K = 17)
  stay in the paper as published. The paper's claims about the programme are limited by its
  section 7, and the paper discloses the programme's cycles, runs, attempts and GPU-hours as
  counts.
- Gates 4 and 5 and Definition of Done items 2 and 4 gain new items to check at release: every
  confirmation attempt published, the ledger committed, no exploration outcome promoted.

**2026-12-22: the HRL search has ended; the release no longer waits for it.** It ended by the author's
stop (amendment A7 of `docs/hrl-search.md`), after a last round of four cycles, without a candidate
and without a confirmation attempt. Record: `docs/hrl-search-results.md`; paper: §12.

- This closes the amendment of 2026-12-21. Its items to check at release: there was no confirmation
  attempt to publish; the ledger is committed, with no open reservation; the paper gives the search as
  counts and labelled exploration.
- **What blocks the release now** is the list "Only the author can do these" above: the author's reading and
  approval of the manuscript and the errata; the decisions of `docs/public-release-audit.md`; the licence;
  the pending sentences of the AI-use statement; the open issues (#1, #4, #5, #8, #12, #13); and the
  release itself. The public-release audit must also be extended to what was added after it (done the same day:
  its section "Update of 2026-12-22", and the decision sheet `docs/public-release-decisions.md`).
- Unlike the earlier amendment, this one updates the tables and the list above where the search changed
  them. No status word changes, and the verdict stays "not ready for release".

**2026-12-22: the author's decisions on the public release.** The eight questions of `docs/public-release-decisions.md` are answered
(`docs/decisions.md`).

- Point 4 of "What blocks the release" is rewritten, and "The day of the release" is new. In the amendment above, "the decisions of
  `docs/public-release-audit.md`" and "the licence" no longer block.
- **What blocks the release now:** the author's reading and approval, the pending sentences of the AI-use statement, the open issues, and
  the steps of the day. No status word changes; the verdict stays "not ready for release".

**2026-12-25: the execution study stopped for futility; two new releases need a decision.** Record: `docs/exec-study-results.md`; paper: §13.

- The study is over: no confirmation was opened, no reservation is open, and nothing of it is pending. It adds no claim on hierarchies.
- Points 8 and 9 of "Only the author can do these" are new. The AI-use statement was brought up to date with the study.
- The conclusion of the paper is now §14, and the table of TCA metrics Table 16.
- No status word changes; the verdict stays "not ready for release".

**2026-12-29: the author approved the paper and the errata, and authorised the opening of the repository.** Record: `docs/decisions.md`.

- Points 1, 2 and 8 of "Only the author can do these" are done, point 4 is authorised and not performed, and point 11 (arXiv endorsement) is new. Points 5, 6, 7 and 10 stay open; the author was
  not asked about 5, 6 and 10.
- Definition of Done 6 goes from "not met" to "met". No other status word changes. The verdict goes from "not ready for release" to "approved by the author,
  not released yet".
- The visibility switch and the publication of the fourteen pre-releases are the operator's, right after this change merges. The date, the tag and the uploads come later.
