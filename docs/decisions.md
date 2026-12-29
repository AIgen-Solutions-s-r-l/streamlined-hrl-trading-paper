# Decisions

## 2026-12-17: v2 starts from `paper_overleaf_safe.tex`

The review cites SSRN 5458097, 42 pages. Of the PDFs in `v1/`, only `paper_overleaf_safe.pdf`
has 42 pages. Its page anchors match the review: 28.47% on p. 16, 17,424 points on p. 24,
eq. (77) with 0.125 on p. 39, Almgren–Chriss in Appendix C on pp. 40–41. `manuscript/paper.tex`
is therefore a copy of `v1/paper_overleaf_safe.tex`. The other variants stay in `v1/` for reference only.

## 2026-12-17: M3, Appendix C keeps the v1 cost convention

Eq. (80) charges permanent impact on pre-trade holdings, $\kappa_p\sum_t x_tv_t$, so each child order
pays the impact of all orders up to and including itself. Almgren and Chriss (2001) use post-trade
holdings, which gives $a=\eta-\kappa_p/2$ instead of $\eta+\kappa_p/2$. v2 keeps the v1 convention,
because M3 asks for the correct result for the stated objective, not a different model. The text
notes the alternative; the qualitative result (uniform at $\phi=0$) holds for both when $a>0$.
The reduction was checked to match the review's assumption (sums over $t=0,\ldots,T-1$, risk term on
$x_t$, $x_0=X_0$ included).

## 2026-12-17: M3, illustrative risk aversion $\phi=10^{-6}$

v1 gives no $\phi>0$ example. The review asks for one with the v1 parameters. v2 uses
$\phi=10^{-6}$ (per unit of currency), which gives $\phi\sigma^2/(2a)=0.1$, a visible but moderate
front-loading. It is labelled in the text as an illustrative v2 choice, not a v1 or calibrated value.

## 2026-12-17: M3, check outputs are committed

`.gitignore` ignored `*.out` (LaTeX `hyperref` output). The check output `checks/almgren_chriss.out`
must be committed so that paper numbers are traceable, so `.gitignore` gets the exception
`!checks/*.out`.

## 2026-12-17: C, one risk convention: losses, confidence level written as 0.95

v1 used both $\mathrm{CVaR}_\beta[L_P]$ (losses, confidence level) and $\mathrm{CVaR}_{0.05}[R_P]$ (returns,
tail probability). v2 keeps the convention that most of v1 already used, and that Rockafellar and
Uryasev use: VaR/CVaR on the loss $L_P=-R_P$, $\beta$ the confidence level (0.95), one-sided limits.
It is stated once, in Sec. 5 ("Risk and portfolio conventions"), and the other passages point to it.
Empirical CVaR is the RU minimum; VaR stays the lower empirical quantile of A.1, without interpolation,
because that is the definition the review asks the example to follow.

## 2026-12-17: C, $L_{\max}$ is the gross-exposure cap

v1 wrote $\mathbf{1}^\top w^+ + \mathbf{1}^\top w^- \le 1+L_{\max}$ but used $\|w\|_1\le1.5$ in A.5 and a leverage
$\ell\in[0,L_{\max}]$ in the SPA action space. Reading $L_{\max}$ as the cap on $\|w\|_1$ makes all three
consistent with one parameter, so v2 uses $\|w\|_1\le L_{\max}$, $L_{\max}\ge1$.

## 2026-12-17: C, long-only for the agents, long-short as the general formulation

The SPA action space ($\Delta^{n-1}\times[0,L_{\max}]$) can only produce non-negative weights, so the agents'
feasible set is long-only with signed cash, $w=\ell s$, $c=1-\ell$. The v1 EOA constraint
($w\in\Delta^n$, $\sum w=1$) is replaced by that set, because it contradicted the leverage in the action
space. A.3/A.5 are kept as a long-short formulation and labelled as not reachable by the action space as
specified; changing the action space to signed weights would be a design change, not a correction. No
reported result depends on this: the experiments are single-asset baselines (Sec. 9, limitations 2 and 4).

## 2026-12-17: E, result file copied into `checks/data/`

The experiment figures of item E can only be traced to
`comprehensive_validation_results_20250906_133138.json` in AlphaPulse (commit `7e29554d`; the file was
later deleted from `main`). A verbatim copy is kept in `checks/data/`, so that the check runs without
access to that repository's history. No experiment was rerun.

## 2026-12-17: E, report 11,904 observations and keep unmatched Sharpe values

11,904 replaces 17,424 because it is the count the result file supports. Sharpe values that differ
from the file are daggered, not replaced: they sit in table rows whose other columns are item M5's
to rebuild, and replacing one column would give rows that mix two sources.

## 2026-12-17: M1, validation pilot and seed count

The power analysis that the M1 protocol requires before its freeze (Sec. 10) used a validation-only
pilot (5 seeds, RTX 4090). Decisions and reasons are in `docs/decisions/M1.md` ("Validation
pilot"): a timing run's accidental test outputs were deleted unread and inform nothing
(protocol amendment A1); the derived seed count is 10, the protocol's minimum (amendment A2). No
paper text changes.

## 2026-12-17: M1, recurrent execution agent

Author's decision (protocol Sec. 13, point 6): the EOA policy is recurrent like every other agent.
Details and consequences for the validation pilot are in `docs/decisions/M1.md` ("Recurrent
execution agent"). No paper text changes.

## 2026-12-17: Edge search, batch E1 is negative

The preregistered batch E1 (`docs/protocol-real-e1.md`; ten long-only spot rules on the nine
development test blocks, 2022-01 to 2026-06) found no promising strategy under its fixed rule.
The best net Sharpe was 0.56 against a required 2.716 at K = 10. Results are in
`docs/e1-results.md` and the decisions in `docs/decisions/EDGE.md`. These are development data
only, so no paper text changes and no erratum applies.

## 2026-12-17: E4 preparation, perpetual futures data and carry environment

Binance USDⓈ-M perpetual data (funding, basis, mark and premium index, open interest) are added to
the real-data pipeline, joined point-in-time to the spot panel, with a pure-JAX spot-long /
perp-short environment in `experiments/envs_carry/`. Data and environment only: no strategy and no
strategy return. The individual decisions (sources, contract matching, zero-trade bars of dead
contracts, publication lags, fees, margin and funding conventions) and their reasons are in
`docs/decisions/DATA.md`, section "Perpetual futures and the carry environment". Nothing in the
paper changes, so there is no erratum.

## 2026-12-17: M1, the author's decisions; protocol ready to freeze

The author decided the eight open questions of the M1 protocol (Sec. 13): five-class ELTRA head
(80,136 parameters), v1's simulator dynamics, SKB ablation on the EOA only, capital 1,000,000 with
volume as notional, intervals 24/4/1 h, implemented choices accepted with a recurrent EOA, seeds
from the repeated pilot (10), and cost sensitivity at 0.5x and 2x outside the Holm family. Mean
exposure and turnover are reported next to every hypothesis. Reason: the protocol cannot be frozen
with open questions, and each answer keeps the comparison in v1's own setting. The protocol is
READY TO FREEZE, waiting for the author's sign-off in its Freeze record (amendments A3, A4). The
paper changes only where decision 1 contradicts it: Sec. 6.2.1 gave six regime classes and
80,201 parameters (`docs/errata.md`). Details: `docs/decisions/M1.md`, "Author's decisions and
freeze preparation".

## 2026-12-18: M1, results of the frozen campaigns and paper update

The three campaigns (primary, and 0.5x and 2x costs) are written up in `docs/m1-results.md`.
- The HRL agents did not learn to beat `cash` (§11).
- Of H1-H5, only H2 (non-inferiority, between near-cash policies) and H5 (`hrl2` against
  buy-and-hold, +0.17 pp, below the relevant effect) are supported. H1 is not supported after Holm.

The paper now presents the work as an architectural proposal with a preliminary, negative study
in v1's synthetic setting. This covers the title, abstract, scope, design justification, a new
results section, limitations and conclusions (`docs/errata.md`).

The campaigns' own merge outputs, configs and logs are in `results/m1/`. A first version of this
entry said they were lost and recomputed; that was wrong (they had been left out by
`results/.gitignore`; see the correction below). The incidents are protocol amendments A6 and A7.
Details: `docs/decisions/M1.md`, "Campaign results".

## 2026-12-18: M1, the original campaign records are restored (issue #1)

The statement that the campaigns' summary files, configs and logs were lost was wrong. They were on
branch `data/m1-campaign` (commit `90d88e8`) and are now in `results/m1/` in place of the
recomputed copies, with the launcher logs and the incident record. `analysis.json`, `per_seed.json`
and `selection.json` are identical to the recomputation; `accounting.json` differs only in the
latency fields, so no number of the paper changes, and latency per level (batch-1 policy forward pass)
is now reported. `checks/m1_results.py` stays as an independent check and no longer writes over the
originals. Protocol A6 is left as written; A7 corrects it with the exact reruns (phase A: 7 pods,
9 seeds; phase B: 7 pods), the CUDA fallback to the CPU, and a plain statement that Section 12 is met
only in part. `tools/runpod_run.py` now checks `cuInit` before running the command. Details:
`docs/decisions/M1.md`, "the original campaign records are restored".

## 2026-12-18: Edge search, autoresearch programme and E5 preregistration (no results)

The edge search is now a capped loop (`docs/autoresearch.md`). Each iteration runs: hypothesis
with an economic reason, preregistration merged on `v2`, run in a separate task, results with
negatives, independent review. K = 16 so far, with a hard cap of 24; reaching the cap without a
pass is a result. The missing perp marks behind E4's amendment A1 are fixed in the shared data
layer by a causal, flagged rule (`docs/decisions/DATA.md`); E1 and E4 stay reproducible as
published. Batch E5 is preregistered (`docs/protocol-real-e5.md`) as one trial: E4's C1 on
corrected marks, judged by its Sharpe in excess of the 3-month T-bill at K = 17, under fixed
stresses. No strategy return was computed. These are development data, so no paper text changes.
Details: `docs/decisions/EDGE.md`, "Programme and batch E5".

## 2026-12-18: M1, the failed attempts' logs are on v2 (amendment A8)

The docs, protocol A7 and the paper said that the logs of the failed campaign attempts were not
kept and that the causes of the failures rested on the incident record. The logs of all 14 failed
rerun pods were on branch `data/m1-campaign` and are now in
`results/m1/campaign-launch-logs/failed-attempts/`. They show `cuInit(0)` failing and JAX falling
back to the CPU in 9 of the 12 timeouts, no error for the other 3 (cause unknown), and that the
failed `scp` of cost 0.5x seed 3 was the upload, before any test ran. Protocol amendment A8 records
this; A6 and A7 are left as written. No M1 number changes. Details: `docs/decisions/M1.md`, "the
failed attempts' logs are brought to v2".

## 2026-12-18: Edge E5 run, D1 fails (K = 17)

E5 was run as preregistered (merge commit `b89bc9f`; runner `d9f1183`, clean tree; amendment A1
fixed the readings of the text before any return; A2 records the deviations). D1 is E4's C1 on
corrected marks. In excess of the 3-month T-bill, its net Sharpe is −4.42 [−6.71, −2.13]. Its mean
excess return is −1.67% a year: 2.41% earned against 4.08% for the bill. Against zero, its Sharpe
is 6.27. D1 fails conditions 1, 2, 3a, 3b, 4, 6 and 7, and passes only condition 5 (no
liquidation). Every stress cell is fragile, and the ADL stress as specified favoured D1 (hindsight
dates at troughs). The batch is negative, and K = 17 in `results/edge/trials.json`. These are
development data, so no paper text changes. Details: `docs/e5-results.md`, `docs/decisions/EDGE.md`
("Batch E5 run").

## 2026-12-18: BTC quarterly basis audit, REJECT; the edge search closes at K = 17

The adversarial review's only open lead was BTC inverse quarterly basis with BTC posted as
collateral. It was audited without a trial. The protocol, falsifier included, was committed before
any price was downloaded (`docs/basis-audit-protocol.md`, `f5ac560`). The data came from the
checksummed Binance archive, nothing of 2026-07 or later.

- At the rule's 27 entry points, the holding-weighted quoted basis was 7.52% a year, against the
  falsifier of 8.28%. The recent period (2025H1-2026H1) gave 6.29%.
- After the review's costs and the bill known on each date, the excess was 0.79% a year on NAV,
  and −0.43% recently (arithmetic on quotes).
- Futures volume at 1M USDT reached 100 × the order in 1 of 36 windows.
- An amendment (A1) corrected how the expiry time is read from the archive. It was made after the
  first run had been seen, and both readings give REJECT.

No rule was simulated: no path, fills, P&L or Sharpe. The excess is the review's screen
arithmetic on quotes, fixed in advance. K stays 17; counting that arithmetic as a look would give
18, and the audit says so. The audit is disclosed as a look at development
data. With all three shortlisted hypotheses rejected, the programme stops under its rule 3, with
17 of 24 trials used. These are development data, so no paper text changes. Details:
`docs/basis-audit.md`, `docs/autoresearch.md` (last amendment), `docs/decisions/EDGE.md` ("BTC
quarterly basis audit").

## 2026-12-18: Final editing, reproducibility map and release checklist (issues #1, #8, #12, #13)

The paper separates v1's study from the controlled comparison wherever it still said that nothing
was trained or timed. It reports the basis audit and the closure of the search at K = 17 of 24. Raw
Markdown, hand-typed section numbers and lost characters are gone. While mapping tables to
artifacts, 15 values of v1's risk table turned out to differ from the committed result file and to
be unmarked (all drawdowns, three consistency values); they are now marked. `README.md` maps tables
to scripts, data and commits, and `checks/run_all.sh` re-runs the checks. `docs/release-checklist.md`
says **not ready**: no human approval, unverified v1 figures still printed, private repository. No
experiment was run. Details: `docs/decisions/F.md`, `docs/decisions/G.md`, `docs/errata/F.md`,
`docs/errata/G.md`.

## 2026-12-21: Unsourced v1 figures removed, AI-use statement, release prepared (issues #5, #11, #13)

The author decided on 2026-12-21: figures printed without an artifact are removed; what committed
files can recompute is replaced; the venues are SSRN and arXiv; the repository is to become public
at release after a check, which this change prepares but does not perform; exploratory experiments
on the hierarchy continue separately and are not described in the paper. Applied as follows.

- **Replaced from committed files.** The 12 values of the risk table that the result file holds
  (`checks/execution_units.py` now asserts every cell in the manuscript), and the regime shares of
  the v1 runs, recounted from the committed simulator with seed 42 (`checks/v1_regime_shares.py`).
- **Removed.** Spreads and impact parameters, the \$10M cost example, regime-detection accuracy,
  the capacity inputs, adverse selection, fill-rate decay, the crash table, the VaR backtest,
  hardware, bandwidth and co-location figures, regulatory statements and compliance costs,
  adaptation and online-learning figures, defensive-strategy costs, the worst-drawdown column,
  17,424 data points, v1's seed list and runtime. Each sentence that depended on them was rewritten.
- **Oracle bound: removed, not scripted.** A script could repeat the review's dynamic programme
  only under its own simplifications: all-or-nothing positions, no dependence on the mean-reversion
  state, fixed per-leg costs. It would then verify arithmetic, not an upper bound on what any policy
  can earn in the M1 environment, which has continuous weights and concave impact. `docs/m1-results.md`
  already noted that the bound probably does not cover continuous weights, and the Codex review
  contradicts its one-shot part. The abstract and the limitations now say that the attainable edge is
  unknown.
- **Rejected carry variants: scripted.** Their two figures are arithmetic on measured components,
  so `checks/carry_variants.py` repeats it from `checks/e5_stats.out`. The external staking yield
  is stated as an input not checked here.
- **AI-use statement.** The text of `docs/ai-use-statement-draft.md`, completed with the author's
  answers (AI tools used extensively for v1, text and code, tools not named in the record; the
  revision plan written by a person), is in the paper as "Use of AI Tools". The sentences on the
  author's reading, approval and responsibility stay in the draft, marked pending, until the
  approval exists. arXiv asks authors to report significant use of generative AI in the work
  (`docs/arxiv-submission.md`), which is why the statement is in the paper now.
- **Date.** `\date{\today}` printed the day of the build, and arXiv recommends against `\today`.
  The date is now fixed ("December 2026"); the author sets the release date.
- **Release.** `docs/public-release-audit.md` scans the history, refs and release assets. Visibility,
  licence and history are unchanged.

## 2026-12-21: HRL search, programme, endpoint and confirmation rule (issues #1, #8)

The author decided that the paper does not close on the negative results. Work iterates until the
hierarchical agent beats the flat agent on a measure fixed in advance, under a budget of
1,000 USD. A candidate counts only if it passes once on unseen data. `docs/hrl-search.md` fixes the
rest before any outcome exists.

- **Endpoint.** Implementation shortfall on identical parent orders, with forced completion (a
  mandate that forces trading), chosen over a fully invested task and over exposure-matched net
  return. It is the only design that cannot be won by trading less or by holding cash. In M1 the
  hierarchy "won" by trading less.
- **Flat comparator.** Same information, finest cadence, capacity, budget and tuning, and every
  non-hierarchical change made to the hierarchy.
- **Minimum relevant effect.** max(1 bp, 10 % of TWAP's fee-exclusive shortfall).
- **Confirmation.** At most 3 simulator and 2 real-data attempts, each at one-sided α = 0.01, so
  the phase is controlled at 5 %, given valid per-attempt tests.
  - *Simulator:* a reserved key stream and seed range, refused in code without an explicit flag and
    recorded in a ledger whose history is the copy on `v2` (`experiments/xl/xl/confirm.py`). The
    test is a paired t-test over at least 20 seeds, each with its own paths, with a size check.
  - *Real data:* 2026-H2, opened once by the author, after a seal that closes registration. The
    test is an exact t-test over 13 fortnights and needs a positive mean in both quarters.
- **Adversarial review.** Two cycles, both answered in `docs/hrl-search.md` §10.
  - Cycle 1 (Codex, xhigh): 9 BLOCKER, 14 MAJOR and 1 MINOR findings.
  - Cycle 2 (Codex, high): of those, 6 fixed and 18 partial; 11 new findings, all applied.
  - The partial ones are stated as limits. Mainly: the tests' size under skew and dependence, and
    specifications whose code is not written yet.
- **Status changes, as amendments.** XL becomes the exploration phase. The edge search stays closed
  at K = 17. M1 stays as published. The release waits for this phase.
- **Relation to the entry above.** That entry says the exploratory experiments on the hierarchy "are
  not described in the paper".
  - Exploration stays out of the paper here too, except as counts.
  - A confirmed result, or the programme's end without one, does enter it. That is the second
    branch of point 5 of `docs/release-checklist.md` (the release waits for the experiments and
    their protocol), recorded as an amendment there.

No training or backtest was run, and no XL outcome was read. Reasons and limits: `docs/hrl-search.md`,
sections 1 and 4.2.


## 2026-12-21: HRL search, real-data training infrastructure and the 2026-H2 date cut (issues #1, #8)

Built items 1, 2, 3 and 9 of `docs/hrl-search.md` §8.3. Details and reasons:
`docs/decisions/DATA.md` and `docs/decisions/XL.md`, sections of this date.

- **Date cut at the disk read.** Development loaders stop reading at 2026-07-01, and their
  metadata come from the rows read. A development-only copy of the panel (2.49 GiB, with a
  manifest of checksums) is what GPU pods receive. The cut loader and the copy give byte-identical
  inputs. E1 reproduces as before; E4 and E5 load through code that is not changed.
- **Training episodes** from the folds' `train` and `validation` blocks and from the confirmation
  fit's range [2019-01-01, 2026-06-01). Test blocks stay evaluation only. An episode never
  contains a slot changing asset (a month start or the end of a listing), so PPO's re-evaluation
  of the recurrent execution agent is exact.
- **Inputs per fold**: feature normaliser and ELTRA (six causal classes) fitted on the fold's
  training block, and a cache of ELTRA outputs keyed by a hash of every input. Perturbing or
  truncating the data after a fold's training end leaves them bit-identical (tested).
- **A pre-existing error corrected.** The replay's price z-score features had float32 cancellation
  errors (up to 5.5e3 z units). They are now computed per row on a 64-bar window.
- **Adversarial review** (Codex): cycle 1 (xhigh) 6 BLOCKER, 19 MAJOR, 4 MINOR; cycle 2 (high) on
  the fixes, 15 new findings (5 BLOCKER). Every finding is applied or answered in
  `docs/decisions/XL.md`. Not changed, with reasons: the July ranks on the last development row,
  the published E1/E4/E5 runners and the data builders, XL-3c's development-wide source, and the
  in-sample calibration of ELTRA's confidence head.
- A CPU smoke run trained through the replay on fold 8. It is not a result: no return was computed
  and no arms were compared.

## 2026-12-21: HRL search, mandate task in the simulator, controls and ledger (issues #1, #8)

The building step of the HRL search's simulator task (`docs/hrl-search.md` §4.3-4.6, §6, §8.2
row 2): the execution account, settlement, shortfall and controls (`experiments/xl/xl/mtask.py`),
the arms H and F (`xl/marms.py`), the campaign script (`run_mandate.py`) and the budget counter
(`xl/ledger.py`, `tools/hrl_ledger.py`). Details, reasons and the review's answers:
`docs/decisions/XL.md`, section of 2026-12-21.

- **Exploratory only.** CPU runs of cycle `mandate-build`; nothing trained at full scale; no
  confirmation data touched (the script refuses them).
- **Proposed amendments, not made** (the programme changes only by its author's dated amendment):
  the deadline hour works the whole remainder for every executor; the last directive settles at
  its own deadline; the secondary tape's deadlines; "mean IS on validation" as pooled IS; ADV as
  quote notional at arrival.
- **Sizing.** The GPU estimate of one simulator cycle, scaled from this CPU's rates, is 63 to 234
  billed GPU-h (56 to 208 USD), 11 to 42 times the plan's 5.6: a GPU pilot measures the arms'
  rates, and §8.2's cut rules are applied in an amendment, before any simulator cycle.
- **Adversarial review.** Codex, two cycles (xhigh, then high): 30 and 25 findings; every one
  applied or answered, the partial ones stated as limits (launcher-side enforcement of
  reservations, the initial-pace difference between H and F, provider reconciliation).

## 2026-12-21: XL campaign written up; XL-3 (c) run on CPU (issues #1, #8)

Exploratory: no claim of the paper rests on it (`docs/protocol-xl.md`). Write-up
`docs/xl-results.md`, numbers from `checks/xl_results.py`. XL-3 (c) runs alone through a new
`run_xl.py --experiment xl3c`, on CPU, from the development-only copy of the panel, in a new
directory; the campaign's files are only read. The exposure checks beside every contrast were
chosen after the summaries had been read, and are descriptive. Details and reasons:
`docs/decisions/XL.md`, section of this date.

## 2026-12-21: HRL search, mandate task on the replay and the walk-forward campaign (issues #1, #8)

The building step of the HRL search on real data (`docs/hrl-search.md` §4.3-4.6, §5.3, §5.5, §8.3
items 5 and 6, amendment A1): the replay's mandate task (`experiments/xl/xl/mtask_real.py`), the
arms H and F on the replay (`xl/marms.py`, the simulator's behaviour unchanged), and the
walk-forward campaign (`run_mandate_real.py`). Details, reasons and the review's answers:
`docs/decisions/XL.md`, section "the mandate task on the replay" of 2026-12-21.

- **Exploratory only.** CPU runs of cycle `mandate-real-build` on the development-only copy with
  `HRL_DEV_ONLY=1`; nothing trained beyond smoke scale; no confirmation data, 2026-H2 or 2027
  touched (the script refuses them).
- **Stopped on, amendments proposed, not made**: (A) the three-rate check on fold 8 (§8.2 row 4)
  uses data that overlap or follow folds 0-7's test blocks, so the campaign refuses it unless
  explicitly allowed; proposed: the check on fold 0. (B) the unit and interval on development
  data: the fortnight, as for 2026-H2. (C) on the replay `C_settle` is charged on |r| P_dl, as
  §4.3's replay formula writes it.
- **Controls** on the nine folds' test blocks (230 weeks): TWAP 40.15 bp, immediate 40.56,
  hourly slice 39.07; `MRE_dev` = 3.015 bp. Their cost parts are equal (34.0 bp): splitting does
  not lower the frozen metaorder impact, so on the replay only timing and the participation cap
  separate executors, as §4.2 expected.
- **Sizing.** With the simulator arms' GPU rates of amendment A2 (the replay is faster per
  simulated hour on CPU), one real-data cycle on a 3-GPU pod takes about 15 hours: 45.5 billed
  GPU-h, 41 USD, against the 30 GPU-h of §8.2 row 4. The replay's own GPU rate and memory are
  measured by a one-GPU pilot first.
- **Adversarial review.** Codex, two cycles (xhigh, then high): 27 and 20 findings; every one
  applied or answered, the partial ones stated as limits.
## 2026-12-21: HRL search, review 3 of the mandate implementation applied; amendment A3 (issues #1, #8)

Review 3 (`docs/hrl-search-review-impl-3.md`, Codex, 12 findings, "do not freeze") is applied in
`experiments/xl` (runner, task, arms, guard, ledger), and the programme is tightened by amendment
A3 (`docs/hrl-search.md`). Details, tests and the answers to the review of this revision:
`docs/decisions/XL.md`, section "review 3 applied".

- **Why.** The runner could certify inconsistent evidence, and differences between the arms
  (initial pace, credit horizon, optimizer steps, F's single projection, passive fills and
  settlement) could produce a positive D that is not a benefit of the hierarchy. Every change makes
  such a result harder to obtain by accident.
- **New defaults** (A3): matched initial pace calibrated on a stream of its own, lambda on a common
  hourly clock, the rate check on a tuning seed that is never assessed, every control also on
  validation, the final and selected checkpoints reported apart, a fixed-pace control family.
- **New rules** (A3): the frozen F is the best complete flat variant, stronger challengers
  included (no tolerance); a pass needs no price violation, explicit gross evidence and H below the
  best fixed-pace member chosen on validation; attribution to the hierarchy needs D at or above the
  MRE with passive orders off, against the compute-matched F and against the split-embedding F.
- **Not relaxed:** endpoint, controls, MRE, α spending, stop rules.
- **Cycle `mandate-sim-01`** ran on the code as reviewed: kept in the ledger, diagnostics only.
  Its outcome was not read for this change.
- CPU only; nothing trained beyond smoke scale. `xl.confirm` now refuses the real-data venue, as
  amendment A4 asks of the next code change.

## 2026-12-22: HRL search, amendment A5 (common reference pace, non-degeneracy check): built, not adopted (issues #1, #8)

The author decided on 2026-12-21 (about 21:00 UTC) to replace A3's matched initial pace, whose
calibration saturates H's hour level (offset +8, hour share 0.9976 to 0.99995), by a common
moderate reference pace for both arms with no level saturated. Amendment A5 (`docs/hrl-search.md`)
fixed the reference (the fixed-pace family's central member), the calibration, the acceptance, the
rung rule and a non-degeneracy check before any calibration ran. Details:
`docs/decisions/XL.md`, section "amendment A5".

- **Why not adopted.** F against the reference fails A3's acceptance on `pace_check` in every
  configuration (pooled market −0.40 to −0.53 pp against 0.25; worst cell 2.7 to 3.0 pp against
  1, by liquidity tercile). By A5 item 3 no configuration can run with `"common"`; the runner
  refuses it, nothing else was adjusted, and A3's `"matched"` stays the default until the author
  decides among the options listed in A5's result.
- **What the non-degeneracy measure found.** Under A3's matched pace every action head of both
  arms moves a parent's first-hour completion by less than 0.1 pp (0.8 pp with passive orders
  off; threshold 1 pp), F's included; with the common offsets every head passes (2.1 to 26.5 pp).
  The statistic is about completion only (review, finding 4).
- **Adversarial review** (Codex, reasoning high): 14 findings (2 BLOCKER, 10 MAJOR, 2 MINOR),
  verdict "accept the rejection and the diagnostic record; the common control only with changes;
  do not proceed to an eligible cycle or a freeze". The loader's defect (finding 9) and the
  script's (finding 10) are fixed with tests; the design findings are recorded in A5 as
  requirements of any replacement.
- **Not changed:** the controls (they reproduce cycle `mandate-review3`'s to the last digit), the
  endpoint, the pass conditions, the stop rules. CPU only; nothing trained beyond smoke scale; no
  outcome under `results/hrl-search/runs/` read.

## 2026-12-22: HRL search closed and written up; the paper reports it as counts and exploration (issues #1, #8, #13)

The author's decision A7 (`docs/hrl-search.md`) ended the search after a last round of four cycles.
Record: `docs/hrl-search-results.md`, numbers from `checks/hrl_search_results.py`.

- **In the paper.** A new §12 after the two negative studies, with no table and no value of D: sections 2.1 and
  7 of the programme allow counts and labelled descriptions only. M1's result is unchanged. XL appears
  only as an exploratory campaign that exists and is not reported.
- **"Not tested on real data" is narrowed.** The abstract and the conclusion now say that no
  full-scale comparison of a hierarchical and a flat agent was made on real data. The broader sentence was no
  longer true: XL-3 (c) replayed simulator-trained policies on development data. Amendment A4 asks for "no
  learned agent was compared on real data", but the ledger holds two smoke runs that computed both arms'
  shortfall there, so §12 names them.
- **The artefact is told with its lesson.** The difference that exceeded the minimum relevant effect came from
  a training setting shared by both arms. The write-up says which rules would have let it through.
- **Counting.** A run is a closed ledger row. The two launcher tests are billed to the programme and are
  not runs of a cycle. Cycle 04's second run is `ok` in the ledger and incomplete as evidence; it is
  counted among the ok runs and disclosed as incomplete.
- **Release.** `docs/release-checklist.md`: the release no longer waits for the search.
- **Not changed.** The programme, its amendments, the plans, the ledger and the summaries. Discrepancies
  found in them are listed in the write-up, Section 8.

## 2026-12-22: public-release audit extended to pull request #87; a decision sheet; two forward fixes (issue #13)

`docs/public-release-audit.md`, section "Update of 2026-12-22", covers what was added after the first audit.
`docs/public-release-decisions.md` lists the author's open decisions. No decision is taken in either.

- **The first audit's text stays as written**, as the record of 2026-12-21. The update adds what it missed or had not
  checked: a server's host name in the tagger field of two tags, the wider list of AlphaPulse-derived material, the daily series in the edge
  ledgers, and Binance's terms.
- **Order of the sheet.** What may be public at all comes before how to open the history, because a file removed today stays
  readable in the history.
- **Terms.** Binance's dataset terms, SSRN's, arXiv's and GitHub's pages were read and quoted. Points that no page states are
  marked as not verified.
- **`tools/runpod_run.py`** computes the run's spend from its pods' prices and hours and never reads the account balance: the balance is
  billing data of the organisation, and it had entered 18 committed logs. Those logs are not edited.
- **`.gitignore`** covers `__pycache__/` and `*.pyc`: one compiled file had entered the history that way.

## 2026-12-22: public release, the author's eight decisions (issue #13)

Given by the author to the operator on 2026-12-22, in answer to `docs/public-release-decisions.md`. The
numbers are those of the sheet. Nothing was opened, rewritten or redacted with this entry.

1. **AlphaPulse material and `v1/`: all of it may be published and reused.** The author confirms that the organisation agrees.
   *Implies:* the three copied files, the ports, `v1/` and the releases stay, and a licence can cover them.
2. **The review plan** (`docs/review/2026-12-17-revision-plan-v2.md`) **was written by the author himself.** *Implies:* no
   third person's consent is needed. The paper's AI-use statement now says who wrote it.
3. **Results computed from Binance data, the four ledgers of E1, E4 and E5 included: published without asking Binance
   first**, with the licence notice and the credit.
   - *The recommendation was different.* The sheet and the operator recommended asking Binance first and publishing
     the ledgers only after a clear yes. The author chose this knowing that the risk of a dispute is his.
   - *The risk, as the sheet states it:* "A licence notice does not make a forbidden download allowed. You carry the risk." The
     ledgers hold daily series from which a reader can rebuild much of the price history. The terms forbid to host "derivative
     real-time or historical data feeds" and do not say whether such series are one.
   - *Not answered:* the sheet asks to establish first that the research is non-commercial, that is, that the data and results
     serve no product, client or sale. The answer does not say. It is a step for the author in `docs/release-checklist.md`. The notices say that the question about the ledgers is not settled.
4. **History: this repository is opened as it is.** *Implies:* every commit, tag and link keeps working, and the whole past becomes
   readable. The author accepts that the personal e-mail address in the commit metadata becomes public, for good.
5. **Pull request bodies: left as they are.** *Implies:* the full instructions to the AI agents and the names of internal
   machines become public. They back the record of AI use.
6. **Technical traces in committed logs: left as they are.** This is the sheet's recommendation when the repository is opened as it is; it was not
   asked separately. *Implies:* machine identifiers, paths and 18 account balances stay readable; none gives access to anything.
7. **Licences, as the sheet recommends.** Rights holder for code and results: **AIgen Solutions S.r.l.** The author remains the
   author of the paper.
   - Code: Apache-2.0. Simulated results: CC BY 4.0.
   - Results computed from Binance data: CC BY-NC-SA 4.0 with credit to "Binance Vision".
   - U.S. Treasury files: source named, nothing claimed.
   - The paper: arXiv's basic non-exclusive licence at submission, all other rights reserved, and no Creative Commons licence on
     SSRN. The choice on arXiv is final for each version.
   - The repository's documents: no licence for now. One can be added later; one that is given cannot be taken back.
8. **When: at release**, after the author's approval of the paper, the errata and the AI-use statement (decision of 2026-12-21).

**How they are applied, and choices made in applying them**

- **Files.** `LICENSE`, `LICENSES/`, `NOTICE`, the map in `README.md` (section "Licences") and a `BINANCE-NOTICE.md` in each folder that
  holds results from Binance data, or in one above it.
- **Files that mix sources take the stricter label whole**, so that nobody has to separate them line by line: the ledger of
  the HRL search, `metrics/metrics.yaml` and three outputs in `checks/`. Lists of archive files and contracts, timings
  measured on the Binance panel and two settings files that quote results are uncertain, and take the stricter label too.
  Two scripts that quote a few published figures (`checks/carry_variants.py`, `checks/e5_prereg.py`) stay under Apache-2.0 with those figures excepted.
- **AlphaPulse's result file** of the v1 baselines is a simulated result, so it is under CC BY 4.0; AlphaPulse's code is under Apache-2.0.
- **READMEs inside code folders are documents**, so they have no licence. This is the stricter reading of answer 7.
- **The paper and the README describe the state at release** (public repository, its address, the licences). Until the visibility is switched
  those sentences are ahead of the facts. The steps of the day are in `docs/release-checklist.md`.

## 2026-12-24: public release, two more answers of the author; the release waits for his reading (issue #13)

Asked on 2026-12-24 whether the paper could be published, the author gave these answers to the operator. Nothing was opened with
this entry: the repository is private, and the author has **not yet read** the manuscript and the errata, so nothing is approved.

- **The use of Binance data is non-commercial** (the point left open in decision 3 of 2026-12-22, step 2 of the day of the
  release). The author declares that the paper is academic research, that the data and the results serve no product, client or
  sale, and that the places of publication are free, without advertising, paywall or subscription. This is the author's
  declaration; it was not checked against the organisation's activities. Whether the daily series in the four ledgers count as a
  "derivative … historical data feed" under Binance's terms stays unsettled, as the notices say.
- **SSRN: v2 is posted as a separate paper, grouped with v1** (option B of `docs/arxiv-submission.md`), so the v1 PDF stays
  readable there. The author asks SSRN to put both in a version group. Still to do at upload: look up which licence v1 shows today.
- **Not approved yet.** The author's reading and approval of the paper, the errata and the AI-use statement (step 1) are still
  missing; the two pending sentences of the AI-use statement stay pending, and steps 3 to 8 wait for it.

## 2026-12-24: corrections after the external review of 2026-12-24, first text pass, R2 to R7 (issue #95)

Text and CPU checks only. No section is moved: a second pass follows. Errata: the rows R1 to R7.

- **A directive lasts at least one step** ($\tau_\epsilon\ge1$). The alternative, $\tau=0$ when the target is already met, makes eq. (44)
  read $V=V$ and lets the SPA decide without time passing. M1 is consistent with the choice: its clock always advances by a whole block.
- **"Objective", "constraint" or "description" in Table 6.** A row is "objective" or "constraint" if an agent that optimises what is
  written in §§4 and 9 would face other decision times, another reward or another feasible set; otherwise the row only makes the
  description exact. The counter-review counts the undiscounted sum inside a block (at most 1.14% of a weight) and the negative
  cash as description only. They do change the objective and the constraint, so the table says "slightly".
- **"Could hardly show", not "could not have shown", for H3 and H4.** No power calculation was made for a benefit of the forecasts, and ELTRA does identify the scenario, whose drift has a small value, so a
  benefit was not impossible. The counter-review's wording is stronger than its numbers.
- **What replaces "it is not known how much a policy could earn".** A statement on the value of the current regime at the reference price,
  with the remaining sources of expected return named (scenario drift, pull towards the reference price). It is not a bound over
  policies; the bound removed on 2026-12-21 is not reinstated.
- **The bar defect is quoted from `checks/m1_bars.out`**, which covers every decision bar of the 5,120 test episodes. The paper does not
  mention the replication of amendment A9.
- **Outputs are compared with a tolerance** (`checks/compare_outputs.py`: 1e-9 relative, 1e-12 absolute; integers and text exactly;
  `--strict` for bytes). One printed value was outside it on the reviewer's CPU: the distance at which an iterative solver stops in
  `checks/almgren_chriss.py` (1.3e-9 against 1.1e-9). The script now prints whether it is within its declared 1e-8.
  `run_all.sh` restores the committed version of a file that differs within the tolerance only, and refuses to start if `checks/` has any
  uncommitted or untracked file.
- **Release switch.** `\releasedfalse` in `manuscript/paper.tex`; the flip is in step 3 of the day of the release.
- **Records left as written:** `docs/hrl-search.md` and `docs/hrl-search-cycles.md` keep "handicaps"; they are the closed protocol and
  the plans as run.

## 2026-12-25: M1, the replications of amendment A9 are written up (issues #95, #1)

The primary replica is "materially different" from the original by A9's criteria, under (a) only (H1's Holm decision). The original campaigns
stay the confirmatory results and no claim changes. Details and reasons: `docs/decisions/M1.md`, last entry; record: protocol amendment A10.

## 2026-12-25: the execution study is written up as uninformative; structure of the paper (issues #95, #1)

The preregistered execution study stopped at its futility check. The paper reports it in a new §13, without any statement on which agent executes
better. §1 gets a statement of claims and a reading guide, §9.6 is shortened with its text kept in `docs/v1-baseline-supplement.md`, and §11 is not
moved. Details and reasons: `docs/decisions/XL.md`, last entry; record: `docs/exec-study-results.md`.

## 2026-12-26: answer to the second independent review (issue #95)

The review (pull request #124, `docs/review/2026-12-26-hrl-v2-second/`) asks for a minor revision: N1 to N10, and what is left of R2, R4 and R7. Text and CPU checks
only. All ten findings were checked against files and code, and all hold. The answers, one by one, are in `docs/review/2026-12-26-hrl-v2-second-oracle/RISPOSTA.md`.

- **Two errors were the operator's:** the sentence on what had been trained before the freeze of the execution study, and the reservation named for E0. Both are rectified outside the
  frozen protocol (`docs/exec-study-results.md`; `docs/decisions/XL.md`, last entry).
- **M1:** `docs/decisions/M1.md`, last entry.
- **Open, for the author:** the review would move the extended reconstruction of v1 and the infrastructure notes to an appendix. No section was moved. On 2026-12-26 the author
  decided that §11 stays in the body; he has not been asked about v1's reconstruction.
- **Check of the changes:** Codex (`gpt-6.3-astra`, high), finding by finding against the review's text, two rounds. Its sandbox could not read files here, so the review, the
  diff and the code excerpts were given to it in the prompt; it did not search the repository. The first round found no major defect and led to changes on N1, N4, N5, N6 and N7. The second left two
  sentences on N5, now corrected. Not applied: a rewrite of the abstract's sentence on the carry, and "log price 0.10 below" for "price 10% below" in §10 (the difference is
  below the printed rounding).
- **Noted, not changed** (older text, outside the review's findings): §10.4 speaks of "the agents' convergence to near-cash policies", but `flat` is almost fully invested in 7 of 20 seeds; §14 says that
  "every rule lost money", which leaves `cash` aside without saying so; §9.7 says that the repository becomes public with its releases, but the licence and the publication of the two releases of
  2026-12-25 are not decided (`docs/release-checklist.md`, point 8).

## 2026-12-29: the author approves the paper and the errata and authorises the opening of the repository (issues #95, #13)

Given by the author to the operator in the working session of 2026-12-29, in answer to interactive questions. The operator is an AI agent, and a model wrote this entry.
The answers are quoted in Italian, as given. Where no question is quoted, the operator passed on the subject, not the wording.

1. **Approval.** Question: "Paper HRL v2 (75 pagine, manuscript/paper.tex): lo approvi insieme agli errata?" Answer: **"Letto tutto, approvo"** ("I have read
   everything, I approve"). The version read is `v2` at commit `a183a75`. *Implies:* Definition of Done 6 is met.
2. **AI-use statement.** Asked which text the two pending sentences take: **"Testo intero"** ("full text"), that is, "The author read the whole manuscript and the errata
   (...) and approved them on [date]. The author takes full responsibility for the content, including any error." The date is 29 December 2026.
   *Implies:* both sentences are in "Use of AI Tools", and the sentence that found no human review on record is corrected.
3. **The repository is to be opened now, by the operator.** The author authorised the operator to make it public (**"Fallo tu ora"**, "do it yourself now") and chose **"Apri e aggiorna il testo"** ("open it and
   update the text"). *Implies:* `\releasedtrue` in `manuscript/paper.tex`, and the README says the public state. `\date{}` stays "December 2026" and is set on the day
   of the upload. This replaces "at release" in decision 8 of 2026-12-22. The operator switches the visibility and publishes the pre-releases after this change merges.
4. **Licence of `m1-replica-a9-2026-12-25`, `exec-study-2026-12-25` and `results/exec-study/`: "CC BY 4.0 come le altre"** ("CC BY 4.0 like the others"). They are
   to be published with the others, which makes fourteen data releases.
5. **arXiv:** primary category **q-fin.TR**, cross-list cs.LG. The author has no endorsement yet and will ask for one (`docs/arxiv-endorsement-request.md`).

**Not asked, so still open** (`docs/release-checklist.md`): the scope (point 5), the issues #1, #4, #5, #8, #12 and #13 (point 6; GitHub shows #13 closed since 2026-12-22, by the orchestrator), and moving the reconstruction of v1 to an
appendix (point 10). The approval of the paper is not recorded as an answer to these.

**What changed in the paper after the approved version.** No reading of them by the author is on record:

- "Use of AI Tools": the two sentences of decision 2, and the corrected sentence on human review. The latter says that, apart from the author's reading, the record shows none: none of the code or of
  the result files, and no independent recomputation of the derivations by a person. Checked on 2026-12-29 in the repository's records, and in the reviews and comments of all 112 pull requests on
  GitHub: the reviews there are by Codex and by GitHub's code-quality bot. The one comment from the author's account is the sign-off of the execution study's freeze, written by the operator.
- §9.7: the public state of the repository; files that mix simulated results with results from Binance data are under CC BY-NC-SA 4.0; the notices on Binance data are the exception among the documents, which have no licence; the README also says which files have none.

No result, number, table or claim on the experiments changed. Two rows were added to the errata, and the status of two older ones was updated.

## 2026-12-29, later: the repository is public (issues #95, #13)

Record of what the operator (an AI agent) did on the author's authorisation of the same day ("Fallo tu ora", "Apri e aggiorna il testo"), after pull request 127 merged.

- **Credential scan before the switch:** all refs, pull-request heads included (381 commits); the five archives of the releases `m1-replica-a9-2026-12-25` and `exec-study-2026-12-25`; the text of issues, pull requests, comments and release notes. Searched for the three secrets the operator holds, exactly, and for the usual token and key patterns. One hit, a placeholder token in `tools/test_runpod_job.py`. The twelve older releases were not scanned again (`docs/public-release-audit.md`).
- **21:40 UTC:** visibility switched to public; the fourteen pre-releases published as releases. Checked without logging in: the repository page, `README.md`, `manuscript/paper.tex` and a release asset answer 200.
- **PDF:** built from `manuscript/paper.tex` at `b907987` on node s02 (`latexmk -pdf`): 75 pages, no overfull box, no undefined reference, 27 fonts, all Type 1. The author asked for it on the same day. Its date line is still "December 2026": the author sets the date on the day of the upload.
- **Not done:** no tag for the release, no upload to arXiv or SSRN. Those are the author's.

