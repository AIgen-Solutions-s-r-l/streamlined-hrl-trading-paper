# HRL search: programme, primary endpoint and confirmation rule (issues #1, #8)

**Status: adopted 2026-12-21, before any outcome of this programme exists.** Part of issues #1
and #8. This file fixes what counts as a positive result and how it is confirmed. Changes are
dated amendments at the end; an amendment may tighten a rule, and it may never relax one after an
outcome of this programme has been seen. Nothing here has been run. Every number below is a design
choice or a planning estimate, and is labelled as such.

When this file was written, no XL run had produced an outcome that its author had seen. An XL-0
throughput pilot may be running elsewhere. It measures rates only, and its output was not looked at.

## 0. The author's decisions (2026-12-21), as given

1. The paper does not close on the negative results. The exploratory XL campaign runs, hierarchical
   RL is tried on real data, and work iterates until there is a positive result.
2. "Positive" means: the hierarchical agent beats the flat (non-hierarchical) agent on a measure
   fixed in advance. It does not mean an edge or a Sharpe ratio.
3. Iteration on development data is free and is declared exploratory. A candidate counts only if it
   passes ONCE, under a rule fixed before, on data never seen: fresh seeds and scenarios in a
   simulator; the second half of 2026 on real data, which only the author opens.
4. GPU budget for this phase: 1,000 USD. Work stops at the cap even without a positive result.

## 1. The tension, and how far this design contains it

The review plan says: "Non ottimizzare per ottenere risultati positivi" (do not optimize for
positive results). Decision 1 asks to iterate until a positive result appears. Searching until
something passes is the textbook way to produce a false discovery. With enough variants, one of them
beats the flat agent on development data by chance. A variant can also beat it for a reason that
holds only on the development data, for example because the flat agent was tuned less.

The design contains this in five ways.

1. **Exploration and confirmation are separated.** Exploration may iterate without limit, but
   nothing it produces counts. Only a confirmation attempt counts. It runs on data that no
   exploration run has touched: a reserved key stream and seed range in the simulator, enforced in
   code (section 5.1), and 2026-H2 on real data, which only the author opens (section 5.3).
2. **The number of attempts and the error they spend are fixed now.** At most five confirmation
   attempts can be made, each at α = 0.01, so the probability of a false positive in the whole
   phase is at most 0.05 (section 5.4), given valid per-attempt tests. A failed attempt is
   published, and its α is not returned.
3. **The endpoint is fixed now and cannot be met by trading less or by holding cash** (section 4).
   In M1 the hierarchy "won" because it traded less (r about −0.93 between the paired difference and
   the exposure difference, `docs/m1-results.md`). Here every arm executes the same tape of parent
   orders, and every remainder is settled at the deadline.
4. **The flat comparator gets every change the hierarchy gets** (section 4.4, "change parity"), and
   the same information, cadence, capacity, budget and tuning. It must also be at least as good as
   the best flat agent the search has produced ("flat champion"). Without these rules, a search over
   hierarchical variants against a flat agent that is tuned once would favour the hierarchy by
   construction.
5. **Everything is logged and disclosed.** Every run goes into the ledger, including failed and
   abandoned runs (section 6). The paper reports the number of cycles, runs, candidates, attempts
   and GPU-hours.

What this design **cannot** remove:

- **The departure itself.** Iterating until a pass is a departure from the review plan's rule, made
  by the author's decision 1. It is recorded here and in `docs/decisions.md`, and the paper must
  state it next to any result of this programme.

- **Selection of the question.** The endpoint is the one on which a hierarchy is most plausible
  (execution under a mandate, section 4). A pass shows that the hierarchy helps there. It says
  nothing about the allocation level, and the paper must not generalise from it.
- **Adaptive search on development data.** The candidate that reaches confirmation is the survivor
  of a search. Its exploration estimates are biased upwards, so they are never reported as effect
  sizes. Only the confirmation estimate is.
- **The simulator is uncalibrated** (`docs/decisions/XL.md`, "all non-M2 numbers are
  illustrative"). A pass in the simulator is a statement about this simulator.
- **2026-H2 is not pristine.**
  - `experiments/data/splits.json` says the `unused` segment "may already have been seen by
    AlphaPulse scripts".
  - The dense panel on disk holds rows of 2026-H2: it is built through 2026-11
    (`docs/envs-real-sizing.md`).
  - Loaders in this repository read the whole panel into host memory and cut it afterwards.
    `envs_real.data.load_host` and XL's `real.build_source` do this (`docs/decisions/XL.md`,
    "Replay protection"), and so does the edge runner E1. So 2026-H2 rows have been *read into
    memory* by ordinary development runs, although no array that an agent, a rule or a statistic
    used holds them.
  - Anyone who saw that period's prices could be influenced by them in choosing a candidate.
  - The paper must say all of this. A cut at the disk read is a prerequisite of the real-data
    cycles (section 8.3, item 9).
- **Exactness of the error guarantee.** The 5 % bound is exact given that each attempt's test has
  its nominal size. The simulator test assumes that the seed-level mean is close to normal (section
  5.2 checks its size against skewed nulls). The real-data test assumes that fortnightly differences are independent (section 5.3). These
  assumptions are stated, not proven.
- **Power.** The budget may run out before a candidate worth confirming exists. Reaching the cap
  without a pass is a result (section 9).

M1's confirmatory result **stays as published, and stays in the paper, whatever happens here.** This
programme does not amend `docs/protocol-m1.md`, re-test H1-H5, or reinterpret them. The edge search
(`docs/autoresearch.md`) **stays closed at K = 17 of 24.** This programme does not search for an
edge, does not use the edge search's trial budget, and computes no Sharpe ratio as an endpoint.
2027 (`final_test`) is not used by this programme.

## 2. Two phases

### 2.1 Exploration

- **Data.** Simulator: XL's key streams (`experiments/xl/xl/config.py`, `SPLITS`; everything except
  `confirm`) and training seeds 0 to 999,999. Real data: the nine walk-forward folds of
  `experiments/data/splits.json` (development, 2019-01-01 to 2026-07-01). No exploration
  computation uses `unused` (2026-H2) or `final_test` (2027). Today's loaders still read 2026-H2
  rows into memory before cutting them (section 1); the disk-level cut of section 8.3, item 9,
  ends that before the real-data cycles.
- **Freedom.** Any number of cycles. Architecture, features, reward, training budget,
  hyper-parameters and the code of the agents may change between cycles. The endpoint, the task
  (section 4.3), the controls and the confirmation rule may not change, except by an amendment that
  tightens them.
- **A cycle** is a set of runs launched under one written plan. Each cycle has an identifier in the
  ledger (`cycle`), and its plan is committed before it runs: a few lines in the amendments of
  this file, or a linked plan document, saying what is varied and why.
- **Reporting.** Exploration outcomes are exploratory. They are never reported as findings or as
  effect sizes, and never promoted to confirmation results (Definition of Done: "nessuna
  promozione retroattiva di endpoint esplorativi"). The paper reports exploration as counts: cycles,
  runs (including failed and abandoned runs), candidates frozen, GPU-hours. It also reports what
  was varied, as a list, so that a reader can judge the size of the search.

### 2.2 Confirmation

- **One shot per candidate and venue.** A candidate is a frozen pair (hierarchical agent H, flat
  agent F), with their configurations, code commit and training recipe. Each candidate has at most
  one attempt in the simulator and at most one on real data. A candidate that fails a venue is never
  tested there again, in any variant that differs only in hyper-parameters. The guard cannot see
  hyper-parameters, so the freeze PR names the candidate's family (its architecture without
  hyper-parameters), and review checks that a failed family is not resubmitted under a new name.
  Renaming would in any case spend a new attempt and its α.
- **Freeze before the attempt.** The freeze is a pull request merged on `v2`. It contains:
  - the candidate's specification;
  - the change-parity list and the flat-champion check (section 4.4);
  - the power analysis and the size check (section 5.2), with their outputs under `checks/`;
  - the rehearsal of the attempt on exploration streams (section 5.2);
  - the number of seeds, the venue and the attempt's α;
  - for real data, the author-only loader (section 5.3).

  It computes no confirmation outcome.
- **Opening.** The attempt runs in a separate task after the merge. Its first step is
  `open_confirmation`, and the opening row is merged on `v2` before any confirmation data are
  generated. The guard refuses an opening while the local ledger has rows that are not on
  `origin/v2`. It uses an authorisation only when its row is on `origin/v2` and the code running
  equals the opening commit's (section 5.1).
- **Every attempt is published**: pass, fail, or invalid. An invalid attempt is one that could not
  be completed, or whose flat agent failed its competence condition (N3, section 5.5). It counts
  as spent.

## 3. Relation to XL and to the real-data work

The same day, the author decided that exploratory experiments on the hierarchy are not described in
the paper (`docs/decisions.md`, "Unsourced v1 figures removed..."). This programme keeps that rule
for exploration, which enters the paper only as counts. A confirmation result, pass or fail, does
enter the paper, and the release waits for the programme (`docs/release-checklist.md`, amendment
of 2026-12-21).

XL (`docs/protocol-xl.md`) becomes the first part of this programme's exploration phase, unchanged:
its experiments, budget, cut rules and "no claim may rest on XL" stay as written. Its runs go into
the ledger. The mandate task (section 4.3) and the real-data training are later exploration
cycles. They need code that does not exist yet (section 8.3).

## 4. Primary endpoint: "the hierarchy beats the flat agent"

### 4.1 Requirement

The endpoint must not be met by trading less or by holding cash. M1 shows why: both supported
hypotheses compared near-cash policies, and within each comparison the paired difference followed
the exposure difference (r = −0.95 for H2, −0.93 for H1; `docs/m1-results.md`). The reason is
structural. In M1's reward, CVaR and drawdown penalties made exposure expensive
(`docs/edge-review-agy.md` §1.2), and costs made trading expensive. An arm that does less wins.

### 4.2 The three designs, examined against the code

**(a) A mandate that forces trading.** Both arms receive the same parent orders (target holdings
with a deadline) and must complete them. The measure is implementation shortfall (IS) against the
arrival price on those orders, including fees and the cost of completing any remainder at the
deadline.

- *Code.* `envs_xl` already reports IS against the arrival mid and the opportunity cost of the
  unfilled remainder. It has scripted executors (`twap_executor`, `immediate_executor`,
  `passive_first_executor`), passive orders with queues and adverse selection, participation caps,
  and per-hour noise in liquidity and spread (`experiments/envs_xl/README.md`). XL's arms already
  have multi-hour directives with deadlines (`experiments/xl/xl/arms.py`). On the replay,
  `envs_real` reports `shortfall_exec`, `shortfall_opportunity` and their components.
- *Trading less or cash.* Neither is possible. The quantities come from one tape of parent orders,
  identical for every arm (section 4.3). A remainder at the deadline is settled at a conservative
  charge, never at a favourable price. Holdings are equal across arms after every deadline.
- *Timing.* Within a deadline window, an arm can still hold more or less inventory than another,
  for example by waiting through a fall before buying. IS counts that, as it should for execution.
  But a pass must not rest mainly on it: condition N5 (section 5.5) requires that most of the
  advantage come from costs, not from price timing.
- *Headroom.* In the simulator, with φ = 0 and constant known liquidity, the uniform schedule is
  optimal under item M3's convention (`docs/decisions.md`, M3). TWAP to the deadline is therefore a
  strong control, and a learned agent can beat it only by using what the model adds: per-hour
  liquidity and spread noise, passive fills, participation caps, and the regime's drift. On the
  replay, `envs_real` charges impact per hourly parent, which resets every hour, so splitting across
  hours lowers modelled impact artificially (`docs/edge-review-codex.md` §3; `docs/edge-review-agy.md`
  §2). The endpoint reprices each directive as one metaorder (section 4.6). After that, the only
  levers on the replay are timing against the 5-minute VWAP path and the participation cap. The
  reviews estimate 1-5 bp per parent order. Passes on real data are therefore unlikely, and the
  plan says so.
- *Where a hierarchy should help.* Both reviews expect it here. Codex: hierarchy "is most plausible
  when the slow decision specifies how much and by when, and the fast decision responds to
  remaining inventory, realized volume surprises, tracking risk" (§3). Gemini: separating slow
  decisions from dense 5-minute execution relieves the flat agent's long-horizon credit assignment
  (§3.2). With a 24-hour deadline, a flat 5-minute agent spans 288 decisions per order. A
  two-level agent spans 24 hourly decisions above 12-slice executions.

**(b) A fully invested task (no cash).** The leverage is fixed at 1, so exposure is equal by
construction, and both allocation and execution matter.

- *Code.* The SPA's leverage `l = L_max sigmoid(a_0)` (`xl/arms.py`) is replaced by `l = 1`, and so
  is the flat agent's. The environments need no change, but parents must be completed, because an
  unfilled buy is cash (XL drops a parent's remainder at the hour end).
- *Trading less.* Still possible, and this is the problem. In the simulator every asset has the
  same regime drift μ(i). The only cross-sectional differences in expected return come from each
  asset's mean reversion and from jump sizes scaled by its volatility multiplier
  (`envs_xl/README.md`, "Prices"). Allocation skill is therefore small against costs, and the arm
  that rebalances less wins: the M1 confound moves from exposure to turnover. On real data, a fully
  invested top-20 portfolio has crypto beta near 1, so the paired difference is noisy. Allocation
  skill there would be a cross-sectional edge, which the edge search looked for and did not find
  (E1, best net SR 0.56).
- *Verdict.* It removes cash but not turnover. Rejected as the primary endpoint.

**(c) Net return with exposure matched or controlled by a rule fixed in advance; both arms must
beat cash and the best non-RL baseline.**

- *Code.* "Matched" means a fixed exposure path `l_t`, which is (b) with another constant.
  "Controlled" means a regression of the paired difference on the exposure difference. In M1 that
  regression had r = −0.93, so the adjusted comparison would extrapolate along a line fitted to the
  very confound it removes. Its answer depends on a linear model of costs against exposure.
- *Beating cash.* In M1's simulator, no learned arm beat cash, on validation or on test
  (`docs/m1-results.md`). Whether any policy could beat it by a relevant margin is unknown. The
  review's oracle bound is unverified and no longer cited in the paper (`docs/decisions/M1.md`,
  2026-12-21). XL uses the same M2 regime process. On real data, beating cash and the best rule is an edge, and the edge search
  closed without one. The condition would make "hierarchy beats flat" depend on an edge, which
  decision 2 excludes.
- *Verdict.* Rejected: probably unattainable, and it measures something other than the question.

**Choice: (a), a mandate that forces trading.** It is the only design whose measure cannot improve
by doing less, and it tests the hierarchy where both reviews expect it to help. Its cost is scope:
the allocation decision is given, not learned. Section 7 limits the claims accordingly.

### 4.3 The mandate task (fixed now)

**Episodes.** An episode lasts 168 hours (one week). It starts in cash, for every arm and for the
reference portfolio.

- Simulator: `envs_xl` preset `m` (20 assets), execution on (5-minute slices), base condition,
  default parameters.
- Real data: the replay as 20 point-in-time slots (`xl/real.py`), with item B's cost model.

**Directives.** At hours 0, 24, ..., 144 the task issues directive k = 0..6 with
`xl/mandate.draw_directive`. Its semantics are in that module's docstring, and a known-answer test
pins the draws (`tests/test_confirm.py`).

- *Draws:* `s ~ Dirichlet(1)` over the assets eligible at the issue hour, `L ~ Uniform[0.5, 1.0)`,
  and a deadline `D ~ Uniform{2, 6, 12, 24}` hours. The target weights are `w* = L s`, in the
  environment's asset order.
- *Keys:* in the simulator, the episode key folded with a fixed tag. On real data,
  `PRNGKey(20261221)` folded with the replay hour of the episode's first decision. 2026-H2's
  directives are therefore fixed today.
- *Overlap and month starts:* the deadline is never after the next issue hour. On the replay,
  episodes start at 00:00 UTC, so directives are issued at midnight. A directive window therefore
  never crosses a month start, the only time point-in-time eligibility changes.

**The tape: one set of parent orders for everyone** (`xl/mandate.parent_units`). A cost-free
reference portfolio holds exactly `w*` after each directive, valued at the benchmark price. The
parent of asset a in directive k is `q = w*_a V_ref / B_a − u_ref,a`, with `B` the benchmark at
issue: the fundamental `P_f` in the simulator (identical across arms, unlike the impacted mid), and
the decision mark on the replay. No parent depends on any arm's costs, timing or value, so every
arm and control executes the same signed quantities.

**The execution account.** Each arm trades the tape in an account of its own.

- Cash may go negative, as a funding line with no financing cost, the same for every arm. The gross
  cap is set to 2 (`max_gross`), so it does not bind on the reference's `L ≤ 1`. If it binds in any
  episode of an attempt, the attempt is invalid (fail-closed). Ruin is disabled.
- Arms act only on assets with an active parent. Fills never exceed or reverse the remainder (as
  XL's backends already ensure). Between directives nothing is traded.
- On the replay, `envs_real`'s compulsory-exit pace for assets that left the top 20 applies to every
  arm and control alike.

**Settlement at the deadline.** At the end of the deadline hour's last slice (simulator) or bar
(replay), the remainder `r` of every parent is settled atomically: units `+= r`, and cash
`−= r · P_settle + C_settle`.

- `P_settle` is the *worse* of the arrival benchmark and the deadline benchmark for the parent's
  side: the maximum for a buy, the minimum for a sell. A remainder can never gain from a price move.
- `C_settle` is what one market order of `|r|` would pay at that moment, without the participation
  cap, from the model's own execution-price identity, with `P_settle` in place of the benchmark.
  - In the simulator: the order executes at `P_settle (1 + d + sgn(r) hs + (k̂ + ê) r)`, at that
    slice's expected volume. So `C_settle = |r| P_settle (d sgn(r) + hs + (k̂ + ê)|r|) +` fees. It
    includes the carried displacement `d`, as an ordinary fill does (`envs_xl` `env.py`). The
    permanent impact `d += k̂ r` is then applied as for any fill.
  - On the replay: `C_settle = |r| P_dl (fee + hs) + I(Q + |r| P_dl) − I(Q)`, with the directive's
    metaorder impact `I` (below).
  - The implementation must test that, at constant prices and with a nonzero prior `d`, settlement
    costs exactly what an uncapped ordinary market order of `|r|` costs, plus the worst-of price
    adjustment.
- After settlement every arm holds the reference's units, and the next parent is the tape's.
- The last directive (hour 144, `D ≤ 24`) settles at the episode's last slice.

**Metaorder impact on the replay.** For each parent, `σ` and ADV are frozen at the directive's
arrival. `Q` accumulates the absolute quote notional `Σ |x_f| p_f` of the parent's fills across
hours. Every fill is charged `I(Q_after) − I(Q_before)` with `I(Q) = min(c σ (Q/ADV)^γ,
impact_cap) Q`. Splitting a directive across hours then does not lower its modelled impact, and the
hour-reset artefact of `envs_real` is removed. Replayed prices do not react, so this changes costs
only.

**Parents excluded by market data** (the same for every arm and control, decided by data, never by
actions). On the replay, a parent is excluded from the endpoint when its asset has no trade in any
bar of the window, or its listing episode ends inside the window. Such a parent is still settled,
at the last valid mark, so that holdings stay on the tape. Its fills and settlement are excluded
from every arm's shortfall, and the number excluded is reported. In the simulator nothing is
excluded.

**Disposition.** Every unit of every parent is either filled or settled, exactly once. The
implementation must test this, and must test that costs are counted once.

**Shortfall of a scored parent j** (asset a, directive k), with `x_f` its fills (signed like
`q_j`), `p_f` their execution prices and `c_f` the costs not in `p_f`:

    S_j = Σ_f [sgn(q_j)(p_f − B_j)|x_f| + c_f] + sgn(q_j)(P_settle − B_j)|r_j| + C_settle
    N_j = |q_j| B_j

`S_j` is in currency, and positive is a cost. In the simulator `p_f` already includes spread and
impact, and `c_f` is the fees. On the replay `p_f` is the bar's VWAP, and `c_f` is fee, spread and
metaorder impact.

**Primary endpoint of a set of parents P:** `IS(P) = 10⁴ Σ_{j∈P} S_j / Σ_{j∈P} N_j`, in bp of
arrival notional, notional-weighted, fees included. Parents with `q_j = 0` are not in `P`.

**Primary contrast:** `D = IS(F) − IS(H)` on the same parents. A positive value means the hierarchy
executed the same orders more cheaply.

**Cost and timing parts.** `S_j = S_j^cost + S_j^timing`.

- *Simulator:* `S_j^timing = Σ_f sgn(q_j)(P_f,f − B_j)|x_f| + sgn(q_j)(P_settle − B_j)|r_j|`,
  with `P_f,f` the fundamental at fill f's slice. `S_j^cost` is the rest: spread, temporary and
  permanent impact (carried `d` included), fees, and `C_settle`.
- *Replay:* the whole price move is timing, `S_j^timing = Σ_f sgn(q_j)(p_f − B_j)|x_f| +
  sgn(q_j)(P_settle − B_j)|r_j|`, with `p_f` the bar's VWAP. `S_j^cost = Σ_f c_f + C_settle`:
  fee, spread and frozen metaorder impact only. A better VWAP is timing, never cost.
- `D^cost` and `D^timing` follow from them.

**Secondary (reported, not decisive).**

- The same contrast on a second tape: equal-weight daily rebalances over the eligible assets at
  `L = 1`, the equal-weight control's own orders.
- Unfilled notional fraction before settlement; the IS components; CVaR95 of directive-level IS;
  integrated inventory deviation from the TWAP schedule; decisions per day; parameters; FLOPs;
  wall time; every control's IS.

### 4.4 The arms

**H, the hierarchical agent** (the family that exploration may vary).

- *Upper level, hourly.* It sees every asset's remaining parent, the time to the deadline, the
  portfolio state and the market inputs (ELTRA outputs or M1's 50 features). For each asset it
  decides the share of the remaining parent to work in this hour.
- *Lower level, every 5-minute slice.* It acts per asset with shared weights, as XL's EOA does. It
  sees the hour's quantity and its remainder, the slice observations and its asset's market inputs,
  and decides the market and passive shares.
- *What exploration may change:* inputs, networks, rewards, training and the number of levels. Not
  the task, the measure or the controls.

**F, the flat comparator** (fixed rules).

- *Cadence:* every 5-minute slice, the finest cadence of H.
- *Action:* the market and passive shares of each asset's whole remaining parent. This is the action
  space of H's lower level, without H's hourly quantity.
- *Information:* at every slice, the union of what H's levels see, with the hourly inputs held
  through the hour. F never sees less than H.
- *Capacity and structure:* total trainable parameters within ±5 % of H's (all levels), set through
  the hidden size, as XL's capacity control does. F may share weights across assets wherever H does.
- *Budget:* the same simulated hours per fit, the same tuning grid (M1's three learning rates unless
  the freeze states another grid, which then applies to both), the same selection rule (mean IS on
  validation data) and the same number of seeds.
- *Reward:* the same per-decision shortfall reward as H's executing level, with the same settlement.
- *Fixed for H and F alike:*
  - the deadline override: in the deadline hour, the market share is at least the TWAP pace over
    the hour's remaining slices, as XL's EOA has;
  - the action scaling (shares in [0, 1] of the remainder);
  - passive orders (both may rest passively in the simulator; neither can on the replay, which has
    none).
- **Change parity.** Every change made to H that is not the hierarchy itself (inputs, features,
  normalisation, reward terms, training length, optimiser, network type) is made to F before the
  candidate is frozen. The freeze PR lists each change and how F received it. A candidate that
  fails this check cannot be frozen.
- **Flat champion.** The ledger keeps every flat variant's mean validation IS on one common
  development evaluation set per venue. The frozen F must be the best flat variant on that set, or
  within `MRE_dev` of it, where `MRE_dev` is section 4.5's formula computed from the TWAP control
  on that same development set. Otherwise the best flat variant replaces it, under change parity.
  No confirmation quantity enters this rule.

**Mandatory non-RL controls** (deterministic, on the same tape). `R` is the remaining parent and
`n` the number of slices left to the deadline, this slice included. "Hour" means the hour's slices.

- *TWAP to the deadline:* market order of `R / n` at every slice.
- *Immediate:* market order of `R` at every slice (capped by participation).
- *Hourly slice:* at the first slice of each hour, a market order of `R / h`, with h the hours left;
  what the cap leaves of it is re-sent at the hour's later slices.
- *Passive-first* (simulator only): at the start of each hour, the hour's quantity `R / h` rests at
  the touch for the first 9 slices; what remains of it goes as TWAP market orders over the last 3.
  The deadline hour uses the whole remainder.
- *Equal weight:* its daily rebalance orders are the secondary tape (section 4.3), executed by every
  arm and control.

### 4.5 Minimum relevant effect (fixed now)

`MRE = max(1.0 bp, 0.10 × IS_ex-fee(TWAP))`. `IS_ex-fee(TWAP)` is the TWAP control's IS with fees
removed from `c_f` and `C_settle`, pooled over all scored parents of the attempt (section 4.3
formula). TWAP is a fixed rule, so this uses no arm's outcome.

- *Why relative.* The simulator's costs are illustrative, so an absolute basis-point threshold there
  would mean nothing. Fees are almost identical across arms under settlement, so they are left out
  of the base.
- *Why 10 %.* This is a judgement. A saving smaller than a tenth of the cost being managed is within
  what an uncalibrated change of the cost model's parameters would move.
- *Why the 1 bp floor.* Below 1 bp per traded dollar, Codex's review recommended deprioritising
  execution RL (`docs/edge-review-codex.md` §5, item 4). At 52 turns a year, 1 bp is about 0.5 pp of
  return a year.

### 4.6 What the environments need for this endpoint (not written here)

The generator and the reference-portfolio parents exist (`xl/mandate.py`). Everything else is in
`experiments/xl`; `envs_xl` and `envs_real` stay unchanged.

- The execution account (funding line, `max_gross = 2`, ruin off) and the settlement transition.
- The arms H and F of section 4.4, and the controls defined slice by slice.
- The exclusion rule, shortfall and its cost/timing split, directive-level IS, and the disposition
  tests.
- Metaorder impact with `σ` and ADV frozen at arrival and absolute notional carried across hours.
  `envs_real.decide` resets `exec_notional` every hour, so the XL backend must carry it.
- A cost-scale helper for the doubled-cost check: `eta`, `kappa_perm`, half spreads and fees in
  `EnvParams`, and `cost_scale` in `envs_real`.
- Designs (b) and (c), had they been chosen, would need the fixed leverage in the SPA and flat heads,
  forced completion, and for (c) an exposure path or an adjustment model.

## 5. Confirmation rule (fixed now)

### 5.1 Simulator: reserved stream and seeds, enforced in code

**Reserved data.** The key stream `confirm` (index 161 under XL's root 20261218) and the training
seeds 1,000,000 to 1,999,999. Exploration uses seeds below 1,000,000 and never the `confirm`
stream.

**The guard** (`experiments/xl/xl/confirm.py`; tests in `experiments/xl/tests/test_confirm.py`).

- *Access.* `split_key("confirm")` raises. `campaign.fit`, `evaluate_params` and
  `evaluate_baseline` refuse confirmation seeds or sets without an authorisation.
- *Binding.* A confirmation fit trains exactly one seed s, on its own pool (sub-stream 2s), built
  by `campaign.confirm_sets`. Seed s's policies are evaluated only on its own set (2s + 1).
  Confirmation data are never used for validation. Two evaluation sets that would share a result
  key are refused.
- *Opening.* An authorisation comes only from `open_confirmation(candidate, venue, seeds, config,
  spend_alpha=True)`; without that literal flag it raises and writes nothing. It refuses:
  - a second attempt by the same candidate on the same venue;
  - more attempts than section 5.4 allows;
  - reused seeds;
  - a simulator opening while an earlier simulator attempt has no result (simulator attempts are
    serialised, so a pass cannot leave another attempt open);
  - any opening after a real-data pass, and simulator openings after a simulator pass (section 9);
  - a design outside the venue's: 20 to 60 seeds in the simulator, 10 seeds per arm on real data;
  - real-data openings after the seal (section 5.3);
  - a working tree with tracked changes or untracked files outside the ledger's directory.

  Its checks and its row run under one exclusive lock.
- *Authoritative history.* In production the history is the ledger committed on `origin/v2`. An
  opening is refused while the local ledger has unmerged rows, so attempts cannot be counted on two
  machines. An authorisation is usable only when its row is on `origin/v2`, the tree is clean and
  the code equals the opening commit's. There is no commit override in production. Any other
  ledger is a test ledger, and its keys come from another root (`TEST_ROOT`), so it can never
  produce confirmation data.
- *Keys.* An attempt's key folds in the attempt number and its opening row's id, under the
  production root or the test root. The cache namespace and the equality of confirmation data sets
  include all three. A confirmation set must be a whole number of blocks, so no episode is
  silently dropped.
- *Results.* `record_result` computes the status from the statistics with the rule of section 5.5
  (`decide`); it does not accept a status. `decide` refuses malformed evidence: non-bool gates,
  non-finite numbers, a p-value outside [0, 1], non-integer counts, an MRE below 1 bp. An
  incomplete attempt is recorded as invalid. There is one result per attempt, and the result
  closes the authorisation. A real-data result needs the one seal on the authoritative history,
  with its own opening among the sealed registrations.
- *Field checks.* Every field of an authorisation is checked against its row, and a test checks
  that no other module names the stream.
- *Limits.* The guard prevents accidents and records every use. It cannot stop someone who derives
  the key by hand or edits the guard. The ledger on `v2` and the review of each pull request are the
  other half of the control.

**Design of an attempt.** n seeds (section 5.2, at least 20). For seed s, H and F are trained with
training seed s on the fresh pool 2s, and evaluated on the fresh set 2s + 1, of 256 episodes of 168
hours (1,792 directives). The controls run on the same set. Each seed and its own path set form one
sampling unit, so the seed-level test covers both training and path randomness. No resampling of
episodes within a seed is used for the decision.

**Unit and test.** The unit is the seed, with `D_s = IS_s(F) − IS_s(H)`, pooled over the seed's
scored parents. The test is a one-sided paired t-test of `H0: E[D] ≤ 0` against `E[D] > 0`, with
n − 1 degrees of freedom, at the attempt's α. No tuning or selection happens inside an attempt:
hyper-parameters are frozen.

**Failures (fail-closed, no imputation).**

- Every planned parent of every unit must have a shortfall for H, F and each control. Otherwise the
  attempt is incomplete, hence **invalid**.
- A diverged fit, or a non-finite episode of H or of F, makes the attempt **invalid**
  (`n_failed_episodes > 0`). It is not imputed. Review cycle 2 showed that imputing an observed
  comparator's value can hide a catastrophic loss.
- An invalid attempt has spent its α and is published.

### 5.2 Power, size and rehearsal, on exploration data, before the attempt

All of this is run and committed with the freeze, before the attempt. It uses exploration streams
only: `rl_train` and `eval` with sub-streams 2s and 2s + 1.

1. **Exploration replicate.** The frozen pair is run with the attempt's design on at least 5
   seeds, each with its own pool and set. This gives `D_s`, the MRE from TWAP, and every gate.
2. **Conditional power.** Take `SD_u = SD √((m − 1) / χ²_{0.20, m−1})`, the upper one-sided 80 %
   bound of the SD of the `D_s`. Simulate the t-test together with the MRE condition at
   `E[D] = 2 × MRE` and SD `SD_u`. n is the smallest number of seeds from 20 to 60 with a pass
   probability of at least 0.80.
   - This is power for those two conditions only. The other gates are checked by the rehearsal,
     not modelled.
   - The SD bound assumes independent, roughly normal `D_s`, and is optimistic after
     variance-based selection. Both are stated in the freeze.
3. **Size.** At that n, simulate the t-test's rejection rate at α under a null built by resampling
   the centred `D_s` (with any outlying seeds kept). If the rate exceeds α, n is raised. If no
   n ≤ 60 brings it to α or below, the attempt is not opened. This covers skew that the exploration
   seeds show. A failure mode that they never show is not covered (section 1).
4. **Rehearsal.** The exploration replicate computes every gate of section 5.5. If F fails N3 there,
   or the run is incomplete, the attempt is not opened.
5. **Budget.** If the remaining budget cannot pay for n seeds, the attempt is not opened. No α is
   spent.

The MRE condition also caps the pass probability: when the true effect equals the MRE, the point
estimate reaches it only about half the time, for large n. Sizing at 2 × MRE is deliberate.

### 5.3 Real data: 2026-H2, opened once, by the author

- **Training.** The candidate is retrained with its frozen recipe on [2019-01-01, 2026-06-01): the
  development segment without its last 30 days, the embargo of `splits.json`. It uses 10 training
  seeds per arm from the confirmation range. Nothing is selected.
- **Evaluation.** 2026-H2 (2026-07-01 to 2027-01-01 UTC), as 26 consecutive 168-hour episodes from
  2026-07-01 00:00 UTC, with the 217 warm-up bars before each start. The last two days are dropped.
  The tape is that of section 4.3, with keys fixed today.
- **Seal.** All real-data candidates (at most two, section 5.4) are frozen and registered with
  `open_confirmation(..., venue="real")`. Then the author writes the seal,
  `seal_real_data(author_opens_2026h2=True)`, and merges it on `v2` **before** any 2026-H2 row is
  read.
  - After the seal, the guard refuses every real-data registration, even with a slot free. A
    real-data result needs the seal.
  - A candidate that fails there is never tested there again.
- **Who opens it.** Only the author loads 2026-H2. `envs_real` refuses the `unused` segment.
  - The author-only loader is part of the real-data freeze. It reads 2026-H2 only if the seal is on
    `origin/v2`.
  - Opening is an author's decision in the sense of `docs/autoresearch.md` §4.
  - 2026-H2 is complete only from 2027-01-01. Its December rows are not yet in the panel.
- **Unit and test.**
  - *Unit:* the fortnight u, made of weekly episodes 2u − 1 and 2u (13 units). `D_u` is the
    difference in the fortnight's pooled IS, each arm averaged over its 10 seeds.
  - *Test:* the ordinary one-sided t-test on the 13 `D_u`, with 12 degrees of freedom. It is exact
    if the fortnights are independent and normal.
  - *Why not HAC:* review cycle 2 simulated the earlier 4-lag Bartlett HAC on 26 independent normal
    weeks. It rejected at 2.7 % at a nominal 1 %, so it was oversized even when its assumption held.
  - *Assumption, stated:* fortnightly differences are independent. It is not proven. Persistent
    regimes, or a skewed distribution of fortnightly differences, would make the test
    anticonservative.
  - *Partial protection:* the pass also needs positive quarter means (section 5.5).
  - *Sensitivity, not decisive:* the same test on the 26 weeks.
  - *What it covers:* the inference is conditional on the trained policies. It says these policies
    beat flat over these weeks, not that the recipe always would.

### 5.4 Error spending (fixed now)

| Venue | Maximum attempts | α per attempt (one-sided) | Sum |
|---|---:|---:|---:|
| Simulator (fresh `confirm` sub-stream and seeds per attempt) | 3 | 0.01 | 0.03 |
| Real data (2026-H2, one sealed opening, candidates registered before it, 13 fortnightly units) | 2 | 0.01 | 0.02 |
| **Phase** | **5** | | **0.05** |

- **Why this controls the phase.** By the union bound, the probability that any attempt passes under
  its null is at most the sum of the attempts' sizes. That holds under any dependence between
  attempts. It also holds when the next candidate is chosen after a failure: each simulator attempt
  runs on data no earlier run has seen, so its test is valid given the past, and all real-data
  candidates are fixed before the seal.
- **What the bound depends on.** The sum is 0.05 if each test has its nominal size, which rests on
  the assumptions of sections 5.2 and 5.3. Simulator attempts are serialised, so the union bound
  runs over attempts made one after another.
- **α is not reallocated.** Unspent α lapses, and a failed or invalid attempt's α is not returned.
- **Encoded** in `xl/confirm.py` (`ALPHA`, `MAX_ATTEMPTS`). A test checks that the sum is at most
  0.05.

### 5.5 What a pass needs (all of them, on the attempt's own data)

`xl.confirm.decide` encodes this. The runner supplies the statistics; the guard computes the
status.

1. **Test.** The one-sided test of section 5.1 (simulator) or 5.3 (real data) rejects `E[D] ≤ 0` at
   the attempt's α.
2. **Minimum relevant effect.** The point estimate reaches it: `mean D ≥ MRE` (section 4.5).
3. **Non-triviality.**
   - **N1, completion.** H's unfilled notional fraction before settlement, `Σ |r_j| B_j / Σ N_j`, is
     at most TWAP's + 1 percentage point. This must hold over all parents, and within each tercile of
     the scored parents ranked by their asset's ADV at arrival (terciles formed once, over all
     scored parents of the attempt, ties by asset index).
   - **N2, better than the rules.** H's mean IS over units is below that of every mandatory control:
     TWAP to the deadline, immediate, hourly slice, and passive-first in the simulator.
   - **N3, competent flat agent.** F's mean IS is at most TWAP's plus the MRE. If F fails this, the
     attempt is **invalid**: its α is spent, and it is not a pass.
   - **N4, no hidden tail risk.** Directive-level IS is `IS` of section 4.3 over one directive's
     scored parents. A directive with no scored parent is left out, for every arm. Its CVaR95 is
     computed across every directive of the attempt (simulator: each seed's directives; real data:
     the 182 directives, seed-averaged), with equal weights and the Rockafellar–Uryasev estimator
     of item C. H's must be at most F's plus the MRE.
   - **N5, costs, not timing.** `mean D^cost ≥ 0.5 × mean D`: at least half of the advantage comes
     from costs, not from price moves between arrival and fill.
4. **Doubled costs.** The same trained policies, evaluated on the same tape with every cost
   component doubled (half spread, temporary and permanent impact, fees), give `mean D > 0`.
5. **Real data only.** `D` is positive in 2026-Q3 and in 2026-Q4. Each quarter's `D` is pooled
   over the scored parents of the directives *issued* in that quarter (UTC issue date:
   2026-07-01 to 2026-09-30, and 2026-10-01 to 2026-12-29), each arm averaged over its seeds. The
   week that spans the boundary is split by issue date.

The attempt is **invalid** if it is incomplete, if its number of units differs from the number
planned at the opening, if any episode of H or F failed, if the gross cap bound, or if N3 fails. N1-N5, the doubled-cost check and the quarters are point estimates, with no test and no α.
A failure of any condition is a fail, published with every number.

## 6. Ledger and budget counter

- **File.** `results/hrl-search/ledger.jsonl`: one JSON object per line, append-only, written by
  `experiments/xl/xl/ledger.py`. The authoritative copy is the one committed on `v2`. Rows written
  by a task are merged by its pull request; concurrent pull requests that append conflict, which
  serialises them.
- **Required fields** of every row: `kind`, `run_id`, `commit`, `config`, `seeds`, `data` (key
  streams, or folds and segments), `gpu_hours` (billed pod-hours, not compute time), `outcome`, and
  `status`. `ts` and `row_id` are added when the row is written.
- **Kinds.** `exploration` (`running`, `ok`, `failed`, `abandoned`), `confirmation_open`,
  `confirmation_result` (`pass`, `fail`, `invalid`), `real_data_seal`, and `correction`. A row is
  never edited; a correction names the row it corrects.
- **Failed and abandoned runs** get rows with their outcome, or with null and a reason.
- **Budget counter.** The cap is enforced on billed cost, not on estimates.
  - Before launch, a job writes a `running` row that reserves twice its estimate.
  - It runs on pods with a hard timeout equal to that reservation.
  - It may start only if billed spend plus all open reservations plus its own stay within
    1,000 USD.
  - At the end its row records the billed pod-hours, including failed, idle and timed-out pods.
  - Before each cycle the ledger is reconciled with the provider's billing, and a difference is
    recorded as a correction.
- **Not done yet.** `run_xl.py` does not write ledger rows or reservations; that wiring is a
  prerequisite of the first exploration cycle (section 8.3). `results/.gitignore` ignores everything
  not listed, so the first pull request that writes the ledger must add `!hrl-search/` and
  `!hrl-search/ledger.jsonl`. This task does not touch `results/`.

## 7. What the paper may and may not claim

**After a confirmed simulator pass**, it may say this:

- In the XL simulator, whose parameters are illustrative and uncalibrated, on the mandate task of
  section 4.3, a two-level policy (as frozen) executed the same parent orders with lower
  implementation shortfall than a flat policy with the same information, finest cadence, capacity,
  training budget and tuning.
- It gives the estimate and its one-sided lower bound at the attempt's α (99 %), the MRE, and the
  cost and timing parts.
- It states the context: fresh paths and seeds, a confirmatory test at α = 0.01 inside a programme
  controlled at 5 % under the stated assumptions, the exploration counts, and every attempt made
  with its estimate and result.

**After a confirmed real-data pass**, it may say this:

- On the Binance spot replay of 2026-H2, under item B's assumed costs, on a tape generated by a
  fixed random allocator, the same comparison held.
- It adds the caveats of section 1: the period may have been seen, and its rows were read into
  memory by development runs. The replay has no price reaction, no queues and no passive fills. Its
  costs are assumptions. The test rests on a stated dependence assumption.

**Estimates.** The first attempt to pass is selected for passing, so its estimate is biased upward.
The paper reports every attempt's estimate, not only the passing one. The MRE condition is
observed practical relevance. It is not evidence that the true effect exceeds the MRE.

**In either case it may not say:**

- anything about profit, net return, alpha, an edge or a Sharpe ratio;
- anything about markets, from a simulator-only pass;
- anything about the allocation level (SPA) or about ELTRA, unless ablations inside the frozen
  candidate were part of the confirmation, which this rule does not provide;
- anything about the tactical level, or that removing it costs nothing (M1's H2 stands as
  published, with its scope);
- anything about other simulators, venues, periods or order sizes, or that hierarchy is better in
  general;
- equivalence or non-inferiority from a failed test.

**Without a pass:** the paper reports the programme as run, with its counts, every attempt and its
result, and the ledger. It is evidence that this search, under this budget, found no confirmed
advantage of the hierarchy on this task. It is not evidence that a hierarchy cannot help.

**Exploration results** may appear only as labelled exploratory descriptions, never as findings.

## 8. First plan of exploration cycles within 1,000 USD

### 8.1 Rates and price

The price is $0.89 per RTX 4090-hour (`docs/protocol-xl.md`), so $1,000 buys 1,123.6 GPU-hours.
That counts billed pod time, including idle, failed and timed-out pods, which in M1 were not
negligible (`docs/m1-results.md`, "Infrastructure incidents").

The planning rate is XL's latency-bound ceiling for 5-minute cells, 9.7k simulated hours per second
per program (`docs/xl-sizing.md`, Section 3). It is **not measured**: XL-0 measures it, and every
number in this section is replaced by the measured rates before the cycle it sizes. On that rate, a
fit of 10M simulated hours costs 0.29 GPU-h.

### 8.2 Allocation (planning estimates)

| # | Cycles | What | GPU-h | USD |
|---:|---|---|---:|---:|
| 1 | XL as written | XL-0 to XL-5ext (`docs/xl-sizing.md`, planning total). Its own ceiling and cut rules apply unchanged. | 34.4 | 30.6 |
| 2 | Mandate task, building | code of sections 4.6 and 8.3; controls on CPU; GPU pilots measuring the new arms' rates | 10 | 8.9 |
| 3 | Mandate task, simulator | per cycle: H and F × 5 seeds (own pools) × 10M hours, a three-rate check on 1 seed, evaluation and overhead, about 5.6 GPU-h; up to 40 cycles | 225 | 200.3 |
| 4 | Mandate task, real data | per cycle: H and F trained per fold (9 folds × 5 seeds × 10M hours), a three-rate check on fold 8, real-data ELTRA per fold, evaluation on the folds' test blocks, about 30 GPU-h; up to 12 cycles | 360 | 320.4 |
| 5 | Confirmation reserve | 3 simulator attempts at up to 60 seeds × 2 arms (about 38 GPU-h each, rehearsals included in rows 3-4), plus the real-data opening (2 candidates × 10 seeds × 2 arms, about 14 GPU-h) | 130 | 115.7 |
| 6 | Unallocated | rate error, failed pods, reruns, reservations | 364.2 | 324.1 |
| | **Total** | | **1,123.6** | **1,000.0** |

**Rules.**

- Admission follows the budget counter of section 6: billed spend, plus open reservations, plus the
  new reservation (twice its estimate), stay within the cap. Every pod has a hard timeout.
- Exploration may not spend the confirmation reserve while any attempt it would pay for is still
  possible.
- If XL-0's rates make rows 3-5 dearer, the cycles in rows 3 and 4 are cut first. The reserve is
  never cut below one simulator attempt.
- Spend and plan are recorded in the ledger and in the amendments of this file.

### 8.3 Hierarchical RL on the real-data development folds: what exists, what is missing

**Supported today by `experiments/xl`'s real backend** (`xl/real.py`, `RealBackend`, tested in
`tests/test_real.py`):

- Evaluation of simulator-trained policies on the replay: 20 slots of the point-in-time top 20,
  with directives cancelled when a slot changes asset, and compulsory exits.
- Hourly execution (fraction 1 of the remaining parent at every 5-minute bar, under the 1 %
  participation cap).
- A 5-minute executor's market share per bar (passive shares are ignored; the replay has none).
- Item B's costs (`envs_real`), ruin, and state kept by asset identity.
- Episodes only inside the folds' `test` blocks (`validate_starts`), and a source cut before
  `unused`/`final_test`, after the whole panel was read into host memory.
- The non-RL baselines on the replay: equal weight, buy-and-hold, cash, and the v1 rules.
- Simulator-trained ELTRA and normaliser applied unchanged.

**Missing** (not written here):

1. **Training episodes on the replay.** `validate_starts` admits only `test` blocks. A sampler over
   the folds' `train` and `validation` blocks is needed, with the same protections, and one for the
   confirmation fit's [2019-01-01, 2026-06-01).
2. **Training on the replay.** PPO through `RealBackend`. The recurrent EOA's re-evaluation per slot
   is exact only when slots never change asset (`docs/decisions/XL.md`). On the replay they change
   at month starts, so training episodes must be cut at month boundaries, or re-evaluated per asset
   identity.
3. **Real-data inputs.** A feature normaliser fitted per fold on its `train` block. An ELTRA trained
   per fold on the causal six-class labels of `envs_real.m1_episodes`: XL's `SKB_DIM = 8` assumes
   five regimes and must follow `n_regimes`. A cache of the replay's ELTRA outputs:
   `real.make_market` computes them in place.
4. **The flat agent's per-slice retargeting on the replay.** `RealBackend.hour` raises
   `NotImplementedError`. This is not needed by section 4's F, which acts on a fixed tape, but it
   is needed by XL's own flat arm at 5 minutes.
5. **The mandate task on both backends** (sections 4.3 and 4.6): execution account, settlement,
   exclusion rule, arms H and F, controls, shortfall with its cost/timing split, metaorder impact
   frozen at arrival, cost scaling, and the disposition tests.
6. **Walk-forward campaign.** A `run_xl.py` experiment that trains per fold, selects on
   `validation`, evaluates on `test`, and merges the nine folds.
7. **Ledger wiring and budget counter** in `run_xl.py`: one row per run, including failures,
   reservations and pod timeouts. Plus the `results/.gitignore` exception (section 6).
8. **Confirmation runners.** One per venue, using `xl.confirm` and `campaign.confirm_sets`. For
   2026-H2, the author-only loader. It is part of the real-data freeze and reads only after the
   seal is on `origin/v2`.
9. **A date cut at the disk read.** `envs_real.data.load_host` and `xl.real.build_source` must stop
   reading at 2026-07-01, including metadata and auxiliary loaders, so that development runs no
   longer load 2026-H2 into memory. Until then the paper says that they did (section 1).

**GPU estimate** for one real-data cycle (row 4), planning:

- 90 fits × 0.29 GPU-h = 26 GPU-h.
- The three-rate check (6 fits) adds 1.7 GPU-h.
- Nine small ELTRA fits add about 0.5 GPU-h (M1's took 57 s each on a 4090).
- Evaluation and overhead add about 2 GPU-h.
- About 30 GPU-h in all ($27). The replay's environment step is not the bottleneck on CPU
  (`docs/envs-real-sizing.md`: 2.7M five-minute steps/s at 20 assets, environment only). The GPU
  rate of training on the replay has never been measured.

### 8.4 Order

1. The ledger wiring and the budget counter (section 6). XL runs made before it, the XL-0 pilot
   included, are entered by hand with their billed hours. XL's own gate (`--max-gpu-hours`) bounds
   them meanwhile.
2. XL as written. It is the information already paid for and planned.
3. Build the mandate task in the simulator, and run its controls (CPU).
4. Simulator mandate cycles.
5. Build real-data training (8.3 items 1-3, 5, 6 and 9).
6. Real-data cycles.
7. Freeze, power and size analysis, rehearsal, and confirmation, when a candidate's exploration
   estimate makes them feasible.

A simulator candidate may go to its attempt before the real-data work is built.

## 9. Stop rules

The phase stops at the first of these:

1. **A confirmed pass.**
   - After a simulator pass, no further simulator attempts are made, and nothing else is explored.
     The same frozen candidate may still go to the real-data opening, if its real-data version can
     be frozen within the budget.
   - After a real-data pass, everything stops.
   - The guard enforces both.
2. **The cap.** Billed spend reaches 1,000 USD.
3. **All five attempts spent.**
4. **The author stops it.**

Stopping without a pass is published as a result (section 7).

## 10. Adversarial review of the endpoint and the confirmation rule

**Review.** One cycle, before the pull request: Codex, reasoning effort xhigh, read-only. It got a
neutral brief with the document, the guard code and the diff, and was asked to attack the endpoint
and the confirmation rule.

**Result.** 9 BLOCKER, 14 MAJOR and 1 MINOR findings, confidence 96. Its verdict on the first
version: "Do not freeze this version for confirmation." Every finding is answered below. "Applied"
means the document or the code changed. "Partly" means the change narrows the problem and the rest
is stated as a limit.

| # | Severity | Finding (short) | Answer |
|---:|---|---|---|
| 1 | BLOCKER | Same target weights give different parent orders, because values differ after costs | Applied: one tape of parents from a cost-free reference portfolio, the same for every arm (§4.3; `xl/mandate.parent_units`, tested) |
| 2 | BLOCKER | Forced completion had no settlement, funding or constraint transitions | Applied: execution account with a funding line, `max_gross = 2`, ruin off, and an atomic settlement with units, cash and permanent impact (§4.3) |
| 3 | BLOCKER | Deliberate non-completion could be cheaper: favourable moves, uncapped liquidity, stale marks | Applied: worst-of settlement price; cost of an uncapped market order; N1 also per ADV tercile; parents of unavailable markets excluded by a data-only rule, never filled synthetically for scoring (§4.3, §5.5) |
| 4 | BLOCKER | The paired t-test can be far above its size with skewed seed differences at n = 10 | Partly: n ≥ 20; a size check by resampling the centred exploration differences, raising n or not opening; the guarantee stated as conditional on it (§1, §5.2, §5.4). No distribution-free test of a mean with unbounded support exists at this n |
| 5 | BLOCKER | 7-lag HAC on daily units is not a 1 % test under persistent regimes | Partly: replaced (after cycle 2, finding A) by an exact t-test on 13 fortnights, with positive quarter means required and the independence assumption stated in the paper's claim (§5.3, §5.5, §7) |
| 6 | BLOCKER | "No run read 2026-H2" contradicts load-then-cut loaders | Applied: claim corrected (rows read into memory, not used); a disk-level cut is a prerequisite of real-data cycles (§1, §8.3 item 9) |
| 7 | BLOCKER | Attempt counts and data depend on a caller-chosen local ledger | Applied: the history is the ledger on `origin/v2`; openings refused with unmerged rows; authorisations usable only once merged; test ledgers on a separate key root; keys fold in the row id (`confirm.py`, tested with a temporary repository) |
| 8 | BLOCKER | Seeds not bound to their pools; one pool broadcast to all seeds | Applied: one seed per confirmation fit, pool 2s and set 2s + 1 enforced, built by `campaign.confirm_sets`; all three misuse cases tested |
| 9 | BLOCKER | Real-data registration closed only at the first result, after H2 could be read | Applied: the author's seal before any read closes registration (`seal_real_data`), tested with a slot still free |
| 10 | MAJOR | Timing gains (waiting through a fall) can win while completing every parent | Applied: cost/timing split of IS; N5 requires at least half of D from costs (§4.3, §5.5) |
| 11 | MAJOR | N4 degenerates on real data (one directive per unit) | Applied: CVaR95 across all directives of the attempt (§5.5) |
| 12 | MAJOR | Carrying notional does not telescope when σ and ADV refresh; units mixed with notional | Applied: σ and ADV frozen at arrival, absolute quote notional, settlement in `|r| P` (§4.3) |
| 13 | MAJOR | Cancellations, exits, write-offs and the last directive's settlement undefined | Applied: windows never cross month starts; compulsory-exit pace common to all; exclusion rule; settlement at the deadline slice, inside the episode; a disposition invariant to test (§4.3) |
| 14 | MAJOR | A weak flat agent can be selected across cycles; "beats immediate" is too weak | Applied: flat champion on a common development set; N3 now "within the MRE of TWAP" (§4.4, §5.5) |
| 15 | MAJOR | Deadline overrides, passive availability and controls underspecified | Applied: identical override, scaling and passive availability for H and F; each control defined slice by slice (§4.4) |
| 16 | MAJOR | The power analysis cannot simulate the full rule from a mean and SD | Applied: relabelled as conditional power; full rehearsal of every gate on exploration streams; the "half regardless of n" claim corrected (§5.2) |
| 17 | MAJOR | The freeze is not bound to the code run; commit override; untracked files; loader after freeze | Applied: no commit override in production; untracked files refused; code compared with the opening commit at every use; the loader is part of the freeze (`confirm.py`, `ledger.py`, tested) |
| 18 | MAJOR | Authorisations usable after a result; alpha not verified; status accepted as given; no stop states | Applied: all fields verified; result closes the authorisation; status computed by `decide`; stop states enforced (tested). Candidate families are checked in review, not by code (§2.2) |
| 19 | MAJOR | Different confirmation sets can overwrite each other's results | Applied: per-seed set names; duplicate (name, condition) refused; cache key includes attempt and row id |
| 20 | MAJOR | No rule for diverged fits, non-finite episodes or missing pairs | Applied: fail-closed. Any failed episode of H or F, an incomplete attempt or a binding gross cap makes the attempt invalid; no imputation, after cycle 2, finding I (§5.1, §5.5) |
| 21 | MAJOR | Generator and aggregations not executable or unambiguous | Applied: `xl/mandate.py` with known-answer tests; explicit formulas for IS, completion, MRE and CVaR (§4.3-4.5, §5.5) |
| 22 | MAJOR | The first passing estimate is biased upward; no frozen interval | Applied: every attempt's estimate published; one-sided bound at α; MRE condition labelled as observed relevance; the departure from the review plan recorded (§1, §7) |
| 23 | MAJOR | Estimate-based admission cannot enforce a hard billed cap | Applied as a rule: billed counter, reservations of twice the estimate, hard pod timeouts, reconciliation (§6, §8.2). The code is listed as missing (§8.3 item 7) |
| 24 | MINOR | Nested path sets do not make the seed interval and a crossed bootstrap coincide | Applied: the claim removed; each seed with its own set is one sampling unit (§5.1) |

**Cycle 2.** Codex, reasoning effort high, verified the revision against the 24 findings.

- *Verdicts:* 6 FIXED, 18 PARTIAL, 0 NOT_FIXED.
- *New findings:* 5 BLOCKER and 6 MAJOR, confidence 96.
- *Its verdict, again:* "Do not freeze this revision for confirmation."

All new findings were applied:

| # | Severity | New finding (short) | Answer |
|---|---|---|---|
| A | BLOCKER | The 4-lag HAC on 26 independent normal weeks rejects 2.7 % at a nominal 1 % | Applied: an exact t-test on 13 fortnights, df 12 (§5.3; `confirm.REAL_UNITS`) |
| B | BLOCKER | Settlement omitted the carried permanent impact `d` | Applied: settlement from the ordinary execution-price identity, `d` included; an equality test is required of the implementation (§4.3) |
| C | BLOCKER | N5 counted the move from the previous mark to VWAP as a cost saving on the replay | Applied: on the replay the whole VWAP-versus-arrival move is timing; cost is fee, spread and frozen impact only (§4.3) |
| D | BLOCKER | A result could use an unmerged seal, or a seal without its registration | Applied: one seal on the authoritative history, listing opening ids; the result's opening must be in it (tested) |
| E | BLOCKER | `decide` accepted malformed evidence (`"False"`, p = −1, inf, 20.5 units) | Applied: strict types and domains, MRE ≥ 1 bp, an explicit invalid path; the design (20-60 seeds, or 10 seeds and 13 units) is fixed by venue, not by the caller (tested) |
| F | MAJOR | Attempts already open survived another attempt's pass | Applied: simulator attempts are serialised; an opening waits for every earlier result (tested) |
| G | MAJOR | Test and production sets could share a cache and an authorisation | Applied: the key root is in the cache fingerprint; set equality and authorisation matching include the ledger (tested) |
| H | MAJOR | Non-divisible chunks silently dropped episodes | Applied: refused in `confirm_sets` and in every confirmation evaluation (tested) |
| I | MAJOR | Imputing an observed comparator's value hides a catastrophic H loss | Applied: no imputation; a failed episode invalidates the attempt (§5.1) |
| J | MAJOR | The flat-champion tolerance used the confirmation MRE | Applied: `MRE_dev` from the development set's TWAP (§4.4) |
| K | MAJOR | The quarter gate's boundary week was ambiguous | Applied: quarters by directive issue date, pooled (§5.5) |

**What remains PARTIAL after cycle 2**, stated as limits rather than fixed:

- *Statistics.* The simulator t-test under skew is covered only by the size check (§5.2); the
  real-data independence of fortnights is assumed (#4, #5).
- *Data and records.*
  - The disk-level cut for 2026-H2 is not written yet (#6, §8.3 item 9).
  - The authoritative ledger relies on `origin/v2` as fetched and on merge conflicts to serialise
    registrations (#7).
  - A freeze manifest of installed dependencies does not exist (#17).
- *Code not yet written.* Settlement, completion strata, controls and budget wiring are
  specifications until the code of §8.3 is written (#2, #3, #13, #15, #23).
- *Process.* Candidate families are checked in review, not in code (#18). Coverage of every planned
  parent is the runner's job, checked by `complete` (#19, #21). The lower bound at α (#22) is the
  one-sided t bound of each attempt's test, without simultaneous coverage across attempts.

As the review protocol allows two cycles, no third external cycle was run. Codex's second
recommendation, a further verification once the code of §8.3 exists, is adopted: the first pull
request that implements the mandate task gets an adversarial review of the settlement identities,
the observation accounting and the ledger transitions before any freeze.

## Amendments

Each amendment: date, what changed, why, and whether any outcome of this programme had been seen.

### A1, 2026-12-21: real-data training infrastructure and the date cut (§8.3 items 1, 2, 3, 9)

- **What.** The four items are built (`docs/decisions/DATA.md` and `docs/decisions/XL.md`, sections
  of this date). Development loaders stop reading at 2026-07-01 at the disk read, metadata
  included; GPU pods receive a development-only copy of the panel and run with `HRL_DEV_ONLY=1`.
  The bullet of §1 on loaders that read 2026-H2 describes the runs made before this change; the
  paper must still state it.
- **Choices that bind the real-data cycles.** Training episodes come from the folds' `train` and
  `validation` blocks (the confirmation fit: [2019-01-01, 2026-06-01)) and never contain a slot
  changing asset (§8.3 item 2: episodes are cut, not re-evaluated by asset identity). Per fold, the
  normaliser and ELTRA are fitted on the `train` block; ELTRA has the six causal classes, so its
  outputs have nine dimensions. Replay features are computed per row on a 64-bar window.
- **GPU estimate of §8.2 row 4.** On this CPU, PPO through the replay ran faster per simulated
  hour than in the simulator with the same arm, batch and horizon (hrl2 at 5 minutes: 2.0 times;
  `experiments/xl/runs/real-smoke-2026-12-21/`, NOT A RESULT), so the simulator's GPU rate is
  kept. With XL-0's measured rate for that cell (12.2k ticks/s on an RTX 4090), the ELTRA fits at
  XL-0's rate, and the 27 replay sources bounded at the folds' block ends with their ELTRA caches
  (0.53 h at this CPU's times), one real-data cycle comes to about 24.5 GPU-h (22 USD), below the
  30 GPU-h planned in row 4 (30.2 GPU-h at the planning rate). The GPU rate on the replay is still
  not measured. The replay's arrays take 5.2 GiB of device memory for the whole development
  period (4.2 GiB for fold 8's train block) per process.
- **Not a relaxation.** No rule of §§2, 4, 5 or 9 changes. No outcome of this programme had been
  seen; the smoke run computed no return and compared no arms.

### A2, 2026-12-21: GPU rates of the mandate arms (cycle `mandate-rates`); the size of a simulator cycle stands

- **What was measured.** `run_mandate.py --scale full --stage bench` on one RTX 4090, commit
  `493d8ba`, three timed PPO iterations per arm after compilation
  (`results/hrl-search/runs/mandate-rates-gpu/`). Simulated hours per second, update plus market
  pass, and the compiled program's memory:

  | Environments | H, hours/s | F, hours/s | H, GiB | F, GiB | H, s per update | F, s per update |
  |---:|---:|---:|---:|---:|---:|---:|
  | 32 | 2,332 | 2,360 | 1.6 | 2.6 | 2.29 | 2.26 |
  | 64 | 4,260 | 4,057 | 3.2 | 5.1 | 2.50 | 2.63 |
  | 128 | 6,987 | 6,501 | 6.4 | 10.2 | 3.03 | 3.26 |
  | 192 | 9,296 | 8,246 | 9.6 | 15.3 | 3.41 | 3.85 |
  | 256 | 10,792 | out of memory | 12.8 | (20.2 GiB requested) | 3.90 | - |

  No arm was trained beyond the timed updates, nothing was evaluated, no shortfall was computed.
- **What it means for §8.2 row 3.** With the programme's 128 environments, a fit of 10M simulated
  hours takes about 0.40 GPU-h for H and 0.43 for F. A cycle has 14 such fits (the three-rate check
  on seed 0 trains each rate for the whole budget, and its selected fit is seed 0's fit; then four
  more seeds per arm): 5.8 GPU-h of training, before validation, evaluation, controls and
  compilation. Row 3 planned 5.6 GPU-h per cycle. The estimates of 63 to 234 GPU-h written when the
  task was built scaled a CPU rate and were wrong by an order of magnitude: on the GPU the rate is
  bound by the sequential steps, not by the 20 assets in the batch.
- **What changes.** Nothing in the size of a cycle: 128 environments, 10M hours per fit, five
  seeds, three rates, for both arms. One thing in the launch: the provider offers no pod with more
  than three RTX 4090, so a cycle runs on one pod with three GPUs (`NSHARDS=3`), not five. Billed
  time is then about 3 hours of that pod, 8 to 9 GPU-h (about 8 USD) per cycle; forty cycles would
  cost about 320 USD against the 200 of row 3, and the difference comes out of row 6.
- **Not adopted.** 192 environments would raise the rate by a third and fits in memory, but F's
  program then takes 15.3 of the card's 24 GiB and the number of updates per fit would fall by a
  third; it stays an option for exploration, to be applied to both arms.
- **Outcomes seen.** The rates above only. No outcome of H against F exists.

### A3, 2026-12-21: review 3 of the mandate implementation; attribution controls; tighter rules

- **Why.** Review 3 of the mandate implementation (`docs/hrl-search-review-impl-3.md`, Codex,
  12 findings, verdict "do not freeze") found that the runner could certify inconsistent
  evidence, and that several differences between the arms could produce a positive D that is not
  a benefit of the hierarchy: H started at a slower execution pace than F (a gap of about 3 bp at
  initialisation, the size of the minimum relevant effect, and a slower fixed flat rule beat both
  untrained arms); H's upper level had a much longer credit horizon, because GAE's lambda applied
  per decision; the validation rule had no validation control; passive fills and settlement
  offered simulator-specific shortcuts, including a negative settlement price in a constructed
  state; and the flat-champion tolerance of one `MRE_dev` could consume the whole minimum win.
  The defects are fixed in code (`docs/decisions/XL.md`, section "review 3 applied"); this
  amendment changes the rules.
- **Outcomes seen.** None of H against F. Cycle `mandate-sim-01` ran on the code as reviewed; its
  outcome was not read for this amendment, and no choice below uses it. The calibration of
  matched initial pace and the pace probe (below) use untrained policies and fixed rules only.
- **Tightening only.** The endpoint (§4.3), the mandatory controls (§4.4), the minimum relevant
  effect (§4.5), the error spending (§5.4) and the stop rules (§9) are unchanged. Every change
  below adds a condition or removes a tolerance.

**1. Conventions ratified** (review 3, finding 12, and the six readings recorded when the task
was built, `docs/decisions/XL.md`, 2026-12-21):

- *Deadline hour.* Every executor works the whole remaining parent in its deadline hour. For the
  learned arms (H, F and every learned variant) the market share is at least the TWAP pace over
  the hour's remaining slices, `1 / (slices left in the hour)`. The mandatory controls keep their
  own definitions (§4.4): the floor is specific to the learned arms and is not imposed on
  passive-first. The fixed-pace family (item 5) is defined with the learned arms' floor, since it
  is F's action with constant shares.
- *Last directive.* It settles at the end of its own deadline hour, as every directive, at the
  latest at the episode's last slice.
- *Validation measure.* "Mean IS on validation" is the pooled IS of §4.3 over the validation set's
  scored parents.
- *ADV units.* ADV at arrival is the asset's ADV in units times `B`, in arrival currency; the N1
  terciles are formed once over every scored parent, ties by asset index. N1's tercile margins are
  reported, not only its booleans.
- *Rehearsal and development set.* The development set (`eval` sub-stream 0) is the one common set
  of exploration cycles and of the flat champion. The §5.2 rehearsal uses per-seed sets `2s + 1`.
- *Billing units.* `gpu_hours` in the ledger is billed pod-hours times GPUs; `pod_hours` and `usd`
  are recorded with it.
- *Secondary tape.* The equal-weight rebalances have the primary tape's deadlines `D_k`.
- *Reporting.* Decisions are reported both as scheduled calls and as active decisions (inside a
  window, on an asset with something left); fit time is reported end to end (validation, market
  generation and checkpoints included) next to PPO time; FLOPs are labelled as not measured.

**2. Defaults of every cycle from now on and of any frozen candidate.** A cycle may depart from
one of them only as a sensitivity named in its committed plan; a frozen candidate may not depart
from any.

- *Matched initial pace* (`shared.init_pace = "matched"`). H's actor biases carry offsets,
  calibrated on the key stream `pace_calib` (used for nothing else) with initialisations that are
  neither assessment nor tuning seeds, so that untrained H realises, in expectation over its
  exploration noise, the same market and passive fills as untrained F in each directive's first
  hour, by deadline and by ADV tercile (ADV at arrival in currency, terciles as N1's). F keeps
  zero offsets: it is the reference. The match requires a saturated hour-level share at the start
  (F at zero bias completes almost every liquid parent in its first hour, which H can match only by
  giving that hour almost the whole remainder); that handicap is H's. The residual is reported
  with its sign, not assumed to favour either arm. Each calibration is checked, with an
  acceptance fixed before the check ran, on a second stream (`pace_check`) with other
  initialisations: H − F per leg within 0.25 pp pooled and 1 pp in every cell, no failed episode; a
  calibration that fails it cannot be used. The calibration, its check and the probe are
  committed (`checks/hrl_pace_calibration.py`, `checks/hrl_pace_probe.py`, their `.out` files,
  `experiments/xl/xl/pace_calibration.json`). A calibration is bound to H's structure, F's
  embedding and width, the inputs and the execution settings; any other configuration cannot run
  with matched pace until the same script has calibrated and checked it.
- *Common advantage clock* (`shared.lambda_clock = "hour"`). GAE's lambda is 0.95 per hour at
  every level: `0.95^(1/12)` per 5-minute slice and `0.95^c` per c-hour decision, so a cost h hours
  away from a decision boundary has the same trace weight at every level. Within an upper level's
  period its rewards are aggregated with gamma but without lambda decay, so the weights of a cost
  that falls inside a period still differ between levels; lambda = 1 at every level
  (`shared.ppo.gae_lambda = 1`) removes that difference and is a reported sensitivity, as is the
  undiscounted shortfall (`shared.discount = "none"`).
- *Tuning apart from assessment* (`shared.tuning_seed`, default 900). The learning-rate check runs
  on a tuning seed that is never an assessment seed; assessment seeds are trained once, at the
  chosen rate. A rate is eligible only if its fit has no recorded failure (§5.5 below); if no rate
  is eligible, the cycle stops.
- *Validation controls* (`shared.validation_controls = true`). Every control, mandatory and
  fixed-pace, is evaluated on the validation episodes too. Summaries report the final checkpoint
  and the validation-selected checkpoint separately. A cycle's branch rule compares an arm's
  validation IS with the validation TWAP, never with the development TWAP.

**3. The checkpoint of a frozen candidate.** The freeze fixes the training budget, and the policy
evaluated is the final checkpoint at that budget, for H and for F. Nothing is selected inside a
confirmation attempt: no checkpoint, no rate, no seed. The exploration replicate of §5.2 uses the
same rule.

**4. Flat champion (§4.4), replaced.** The tolerance of one `MRE_dev` is removed. The frozen F is
the complete flat variant with the lowest mean development IS of its final checkpoints (the
policy item 3 freezes) among every eligible flat variant run on the common development set, the
stronger challengers included: the joint-embedding F of §4.4, the split-embedding F
(`f.embedding = "split"`: separate per-asset and global embeddings, half of the hidden width each)
and the compute-matched F (`f.compute_matched = true`: as many optimizer calls per batch as H's
levels together), each within ±5 % of H's parameters. "Complete" means every planned seed of the
variant's cycle valid, an eligible rate and valid controls; "eligible" adds that the record departs
from none of item 2's defaults and none of the programme's fixed rules (passive orders on, no queue
reset, gamma, every asset in the batch); the summary's `flat_record` states both. A variant found
under a sensitivity is run again under eligible settings before it can rank. If the lowest is not
the candidate's F, that variant replaces it, under change parity: H receives the variant's shared
configuration and the pair is run again before the freeze. No confirmation quantity enters this
rule.

**5. What a pass needs (§5.5), added.** All of these, on the attempt's own data:

- *No positive-price violation.* Every fill and every settlement of every executor executes at a
  positive, finite price. The response is fixed now: an episode with a violation is a failed
  episode (never repriced, clipped or dropped), and the attempt is invalid.
- *Explicit gross evidence.* The attempt's statistics carry the number of episodes in which the
  gross check scaled a leg (`n_gross_scaled_episodes`) and the number with a price violation
  (`n_price_violation_episodes`), counted for H, F and every control; a record without them is
  malformed, and a positive count makes the attempt invalid. The gross flag of an ordinary slice
  is envs_xl's own per-leg scaling decision; an ordinary slice's nearness to the cap is reported
  apart and decides nothing.
- *H beats the fixed-pace family.* The fixed-pace family is constant market and passive shares of
  the whole remainder at every slice, with the learned arms' deadline floor, on the grid market
  `1 − 0.5^(1/48)`, `1 − 0.5^(1/24)`, `1 − 0.5^(1/12)` × passive `0`, `1 − 0.5^(1/24)`, `0.5`
  (`xl.mtask.FIXED_PACE`). Its best member is the one with the lowest pooled validation IS; it is
  never chosen on evaluation data. H's mean IS must be below that member's IS on the attempt's
  sets (`beats_fixed_pace`), or the attempt fails.
- *Explicit fit evidence.* A fit with any recorded failure (non-finite raw action, value,
  log-probability, loss, parameter or optimizer state; a gross-scaled, price-violating, short or
  non-finite training or validation episode, the initial validation included) is a failed fit.
  The statistics carry the numbers of failed, planned and completed fits; a failed fit, or fewer
  completed fits than planned, makes the attempt invalid.
- *Settlement at the cap.* The settlement has no gross check; a settlement that leaves gross over
  value at the cap (within 10⁻⁴) is a failed episode, as in the code before review 3.

`xl.confirm.decide` encodes these.

**6. What the paper may claim (§7), added.** A confirmed pass may be attributed to the hierarchy
only if, on development data and as predeclared at the freeze, each of three attribution checks
is complete and passes: with passive orders off for both arms (`shared.passive = false`), against
the compute-matched F, and against the split-embedding F. Each check runs the frozen recipe
(final checkpoints) on the freeze's exploration seeds; it passes only if D is at or above the
minimum relevant effect and every gate of §5.5 holds on it as point values (N1-N5 with N3, the
doubled costs, the fixed-pace family), so that a weak flat comparator cannot carry it. The freeze
PR contains the checks; they spend no α. If any fails, or was not run, the paper may say only that
the frozen H policy beat the frozen F policy in this simulator, and it must list which explanation
was not excluded (passive fills and queues, optimizer calls, F's local capacity). The
compute-matched F matches the number of optimizer calls per batch, not the parameter updates per
block or the work per call; the paper says so. The queue reset on repricing (`shared.queue_reset`,
implemented outside `envs_xl`), lambda = 1 and the undiscounted shortfall are reported with them,
as sensitivities.

**7. Disclosure, added to §4.3's secondary measures.** By parent size tercile and by deadline,
for H, F and TWAP: the residual before settlement, the settlement's cost and timing parts, the
passive share of the filled notional, the lowest execution price over B and the largest settled
residual over expected slice volume. Exploration summaries, the freeze and the attempt's report
carry them (`disclosures` in `run_mandate.py`'s summary).

**8. Cycle `mandate-sim-01`.** It ran on the code as reviewed. It stays in the ledger, with its
rows and outcome unchanged, and counts as a cycle and as runs. Its numbers are engineering
diagnostics only: no design choice, branch decision, power analysis or flat-champion entry may use
them, and its plan's stop-or-go rule is not applied. The next simulator cycle is planned under this
amendment's defaults.

**Cost.** The tuning seed adds one fit per arm to a cycle (8 instead of 7 fit budgets per arm at
three rates and five seeds, about +14 % of training); validation controls add the controls' and the
final checkpoints' evaluations; a compute-matched F doubles F's optimizer calls per batch at the
default two-level H (on CPU its PPO iteration took 1.9 times the joint F's; `docs/decisions/XL.md`).
Section 8.2's estimates are replaced by measured rates before the next reservation, as before.

### A4, 2026-12-21: the real-data venue is withdrawn from this programme (author's decision)

(A3 is the tightening that follows `docs/hrl-search-review-impl-3.md`; its pull request was open
when this amendment was written.)

- **Decision.** On 2026-12-21, at about 17:50 UTC, the author decided to withdraw the real-data
  venue: no mandate cycle on the replay, no real-data confirmation attempt, and 2026-H2 is not
  opened for this search. He chose it among three options put to him (withdraw; a new replay cost
  model in which the speed of execution has a price, under a new protocol; a descriptive replay
  check only), after the design review `docs/hrl-search-replay-endpoint.md` (Codex), which
  recommends the withdrawal.
- **Why.** On the replay the cost of a parent is charged on the dollars traded, with one impact
  term for the whole parent (section 4.3), so every executor that completes pays almost the same
  cost: 33.99, 34.01 and 34.00 bp for the three controls on the development folds (cycle
  `mandate-real-build`). The review bounded what any two schedules could differ by in cost, giving
  both sides the future and fewer constraints: at most 1.21 bp on the development tape, where
  conditions 2 and N5 of section 5.5 together need 1.51 bp. A pass there would have to come from
  the price moves between arrival and fill, which N5 excludes. The endpoint cannot measure on the
  replay what it was chosen to measure. This says nothing about which learned arm would have a
  lower shortfall there.
- **What had been seen.** The replay's fixed-rule controls and the review's cost envelope. No
  learned arm has been trained or evaluated on the replay beyond smoke runs that computed no
  comparison, and no row of 2026-H2 has been read for this programme. The diagnosis was prompted
  by the controls, which are outcomes; that is why this is a withdrawal and not a new endpoint.
- **What changes.**
  - Sections 0 (decision 1, "hierarchical RL is tried on real data"), 5.3, the real-data part of
    5.4 and 5.5, rows 4 and the real-data part of row 5 of section 8.2, steps 5 and 6 of
    section 8.4, and the real-data clause of stop rule 1 no longer apply.
  - The two real-data attempts and their alpha of 0.02 lapse. They are not transferred: the
    simulator keeps at most three attempts at 0.01 each.
  - No real-data candidate is registered and no seal is written. `xl.confirm` must refuse
    `venue="real"`; that guard is added with the next code change and tested.
  - The budget cap stays at 1,000 USD; the amounts planned for the real-data rows are not
    reallocated by this amendment.
  - Section 7 is narrowed: a confirmed pass supports a claim about the simulator's mandate task
    only. The paper states the original plan, this withdrawal with its reason and its date, and
    that no learned agent was compared on real data.
- **What does not change.** The simulator task, its endpoint, controls, minimum relevant effect,
  pass conditions, error spending per attempt and stop rules. The replay code, its controls, the
  ledger rows and the XL record are kept. No replacement endpoint on real data is authorised
  here: any such study would be a new programme with its own protocol.
- **A scope reduction, not a relaxation.** Nothing that could make a pass easier is changed; a
  venue on which a pass could have been claimed is removed.

### A5, 2026-12-21: a common reference pace for both arms, and a non-degeneracy check (author's decision)

**Status: NOT ADOPTED.** Items 1 to 6 below were fixed before any calibration against the
reference ran (commit `a97fc17`). The predeclared acceptance then failed in every configuration
(see "Result", at the end of this amendment), so by item 3 no configuration can run with
`"common"`, and A3's `"matched"` stays the default in the code until the author decides.

**Decision.** On 2026-12-21, at about 21:00 UTC, the author decided that both arms start from the
same predeclared moderate pace, that no level starts saturated, and that this is recorded as a
dated repair with an adversarial review before any cycle runs. He chose it among three options put
to him: a common moderate reference pace for both arms; keep A3 as it is; ask for a review first.

**What had been seen, and by whom.** No outcome of H against F on the corrected code: none exists.
The operator who proposed the change had seen the diagnostics of cycle `mandate-sim-01`, run on the
earlier code with unmatched pace (`docs/hrl-search-cycles.md`: development D = −0.01 bp, both arms
between TWAP and passive-first). A3's author had not seen them. The defect below is a property of
A3's committed calibration (untrained policies and fixed rules only), not of any outcome.

**The defect.** A3 item 2 made "matched initial pace" a default of every cycle and of any frozen
candidate: H's actor biases get offsets so that untrained H realises untrained F's first-hour
fills, and F keeps zero offsets. The committed calibration (`xl/pace_calibration.json`) sets H's
upper-level offset to +8.0, the bound, in all four calibrated configurations. With unit
exploration noise in logit space, the hour share H's upper level hands down is then between 0.9976
and 0.99995 (2.5 % and 97.5 % points; standard deviation 0.0007, against 0.21 at zero offset). The
control removes the pace confound by making H start as F with an upper level that cannot explore.
A null under it would not test the hierarchy, and A3 says a frozen candidate may not depart from it.

**Not a tightening.** This amendment does not add a condition to a rule that stands: it repairs a
control that removed the confound by disabling the treatment. It changes a default, and §0 allows
only tightenings after an outcome has been seen; the author decided it as a repair, with what had
been seen stated above, and every other rule of A3 stands (item 6 below). Replacing the default
also removes an obligation of A3 (a frozen candidate must use matched pace) and item 5 makes a
failure under matched pace non-gating: in the sense of §0 that part is a relaxation, which rests
on the author's decision, not on the tightening rule (added after the adversarial review, finding
12).

**1. Common reference pace (`shared.init_pace = "common"`), the default of every cycle from now on
and of any frozen candidate.** Fixed here, before any calibration against it ran:

- *Reference schedule:* the central member of the fixed-pace family (`xl.mtask.FIXED_PACE`,
  `fixed_m1_p1`): market share and passive share both `1 − 0.5^(1/24)` of the remainder at every
  slice, with the learned arms' deadline floor. It is the grid's centre, chosen without any arm's
  or control's outcome. It is not the family's best member on validation (that is
  `fixed_m0_p2`, cycle `mandate-review3`), and it may not be changed by any control's or arm's
  shortfall.
- *F* gets actor-bias offsets (market, passive) so that untrained F, in expectation over its
  exploration noise, realises the reference's market and passive fills in each directive's first
  hour, by deadline and by ADV tercile (A3's cells, objective and helper, with the reference in
  F's place).
- *H*: its upper levels keep zero offset (expected hour share one half); its slice level gets the
  offsets (market, passive) that realise the same first-hour fills. If, and only if, the
  acceptance (item 3) cannot be met at zero, the smallest upper offset on the ladder 1, 2, 3
  (logit units) at which it is met is used, never more. The rung used is reported with why.
- *Search*, the same for both arms: a coarse scan of one offset common to both legs (−6 to +1 in
  steps of 0.5), then A3's pattern search on (market, passive) from step 0.25 to 1/32, offsets in
  [−8, 8], common random numbers; on `pace_calib`, 128 episodes, initialisations of seeds 800-803.

**2. Non-degeneracy check, the same for both arms and every level.** Defined here, before it was
computed. For every action head of every level (H: the upper level's hour-share head, the slice
level's market and passive heads; F: its market and passive heads; a passive head is fixed by
construction when passive orders are off and is then not measured): every other head, of its own
level and of the others, is held at its mean (log-std −30), the head keeps its own exploration
noise, and the arm runs 16 noise draws on the same episodes. For each scored parent, the realised
first-hour fill (market plus passive units filled in the directive's first hour, over `|q|`) has a
16th and an 84th percentile over the 16 draws; the measure is their difference, weighted by
arrival notional `|q| B` over the scored parents of 32 episodes of `pace_check` (the first eight of
each of the check's initialisations, seeds 804-807). **Every head of both arms must reach 1 pp.**
Reason for the threshold: 1 pp is the per-cell tolerance within which the calibration calls two
paces equal (A3's acceptance); a head whose own noise moves the first-hour fills by less starts
below the precision at which the control equates the arms, so its exploration cannot change what
the control measures. The same quantity is reported for A3's `"matched"` calibration and for no
offsets (`"default"`), so that the defect is on record as a number.

**3. Acceptance, fixed before the check ran.** On `pace_check`, 128 episodes, initialisations of
seeds 804-807, stochastic policies, common random numbers:

- fills (A3's acceptance, per leg: pooled within 0.25 pp and within 1 pp in every cell, no failed
  episode), for F against the reference, for H against the reference, and for H against F;
- the residual at initialisation: `|IS(F) − IS(H)|` of the untrained stochastic policies is at
  most a quarter of `MRE_dev`, `3.7279 / 4 = 0.93` bp (`MRE_dev` from cycle `mandate-review3`'s
  committed TWAP control).

The rung is the smallest of 0, 1, 2, 3 at which all of these hold; the non-degeneracy check (item
2) must then hold for every head. If no rung meets them, the configuration has no passing
calibration: it is reported, nothing else is adjusted to meet them, and it cannot run with
`"common"` (the runner refuses it). The residual is also reported with its sign, deterministic and
stochastic, on `pace_calib`, `pace_check` and the review's 16 weeks, next to the reference rule's
own IS.

**4. Configurations.** Every configuration A3 calibrated (default; passive orders off; queue
reset; split-embedding F) is calibrated and checked by `checks/hrl_pace_common.py` into
`xl/pace_common.json`. The compute-matched F has the default's calibration key (its structure and
width are the joint F's; only its optimizer calls differ), so it uses the default's calibration.
A calibration is bound to its key (A3's: H's structure, inputs, F's embedding and width, passive
and queue settings) and to the reference; the runner refuses any other.

**5. A3's matched pace becomes a sensitivity.** `"matched"` is kept as a named setting. A run with
it is a labelled departure, never champion-eligible. The freeze must report D under it, on
development data, next to the attribution checks of A3 item 6; it does not gate the attribution,
because under it the upper level cannot explore (item 2 measures how little), so a failure there
would not separate "the hierarchy does not help" from "the hierarchy was switched off".
`"default"` (no offsets) stays a named setting too.

**6. Everything else in A3 stands**: the conventions of item 1, the other defaults of item 2
(common advantage clock, tuning seed apart, validation controls), the final-checkpoint rule, the
flat champion rule, the pass conditions of item 5 with the fixed-pace family as a control a pass
must beat, the attribution checks and the disclosures. Both arms now start near a strong fixed
rule. A pass must still beat the fixed-pace family's best member on validation (A3 item 5), so
starting near one of its members earns nothing by itself.

**Result (2026-12-22; `checks/hrl_pace_common.out`, `experiments/xl/xl/pace_common.json`).
Untrained policies and fixed rules only.**

- *The hour share under `"matched"`* (offset +8, unit noise): 2.5 % to 97.5 % points 0.99762 to
  0.99995, standard deviation 0.00072; at offset 0, 0.123 to 0.877, standard deviation 0.208.
- *F against the reference fails A3's acceptance on `pace_check` in every configuration*:
  pooled market gap −0.454 pp (default), −0.534 (passive off), −0.423 (queue reset), −0.402
  (split F), against 0.25; largest cell 2.71, 2.95, 2.70 and 2.68 pp, against 1. The pattern is
  the same in every deadline: F fills 2.4 to 3.0 pp less market than the reference in the least
  liquid ADV tercile and 1.5 to 2.2 pp more in the most liquid one. On `pace_calib` the best
  offsets (−3.875 on both legs) leave an objective of 3.5 × 10⁻⁴, against 1.7 × 10⁻⁷ for A3's
  match. F has no hierarchy, so this is a property of equating a policy with exploration noise to
  a deterministic rule with one bias per leg, not of H. The pattern is consistent with the
  participation cap clipping the large draws of a noisy share where liquidity is thin (at ±1 σ in
  logit space a small share is 2.7 times larger or smaller); that mechanism was not tested
  separately.
- *H against the reference fails at every rung* (largest cell 1.5 to 3.0 pp). *H against F*
  passes A3's acceptance at some rungs in three configurations (passive off: every rung; queue
  reset: 2 and 3; split F: 1 and 3) and at no rung in the default configuration (rung 0: largest
  cell 2.75 pp; rung 1: pooled market +0.258 pp; rung 2: pooled passive −0.345 pp; rung 3: pooled
  market +0.293 pp).
- *Residual at initialisation*, IS(F) − IS(H), stochastic on `pace_check`, with the offsets of
  each rung: default −0.630, −0.151, −0.096, +0.026 bp at rungs 0 to 3 (passive off −0.259 to
  +0.026; queue reset −0.595 to +0.034; split F −0.628 to +0.028). Every value meets the residual
  acceptance (0.932 bp), which item 3 put on the stochastic policies only; the deterministic
  residual at rung 0 exceeds it with passive orders off (+1.202 bp on `pace_check`, +1.433 on the
  review's weeks). With F's offsets and H's at rung 0, default configuration (reference
  rule's IS in brackets): `pace_calib` stochastic −0.519 (28.098), deterministic +0.230;
  `pace_check` −0.630 (31.848), +0.515; the review's 16 weeks −0.303 (42.818), −0.178. The other
  configurations are in the output.
- *Non-degeneracy* (1 pp; default configuration, the others alike):

  | Head | common offsets (not passing) | A3's matched | no offsets |
  |---|---:|---:|---:|
  | H, hour share | 26.505 | 0.039 | 29.073 |
  | H, slice market | 2.102 | 0.060 | 0.038 |
  | H, slice passive | 2.371 | 0.058 | 0.037 |
  | F, market | 8.058 | 0.060 | 0.060 |
  | F, passive | 7.485 | 0.059 | 0.059 |

  Under A3's matched pace every head of both arms falls below the threshold, F's included (passive
  off: F's market head 0.78 pp). That is a statement about one statistic, the spread of a parent's
  first-hour completion: at zero offsets F's shares are near one half, and a parent is then
  plausibly either completed early in the hour or held back by the participation cap, so that its
  first-hour completion barely varies (the two were not separated). It does not show that F's exploration changes nothing: the timing of fills within
  the hour, the market/passive mix and the costs paid were not measured (review, finding 4). The
  evidence against A3's hour level is stronger: its share itself barely varies (above).
- *What was changed after a result was seen.* A first full run of the calibration script showed
  F's failure on the default configuration and was stopped. The script was then changed so that
  a failing configuration is reported in full (cells, residuals, non-degeneracy), every rung is
  calibrated and checked for the record, and configurations run in parallel processes. The
  search, the acceptance and the measures did not change, and the rerun reproduced the stopped
  run's numbers for the default configuration.
- *Found by the review in the check itself* (A3's script has the same property): the
  calibration and the check draw the policies' exploration noise from the same keys
  (`PRNGKey(7)` split per episode index), on different market paths and initialisations, so the
  check is not independent of the calibration in its noise. It did not decide anything here
  (the check failed), and it was not changed after the fact.
- *Consequence.* By item 3, no configuration can run with `"common"`, and the runner refuses it
  (`xl.marms.common_offsets`). Nothing else was adjusted to meet the acceptance. `"common"` is not
  the default; A3's `"matched"` stays the default in the code, the eligibility rules follow it,
  and the defect stated above stands with it. No mandate cycle has been planned or reserved since;
  the next one needs the author's decision on the pace control.
- *Options for that decision* (not decided here; each is new, since the acceptance has been seen
  to fail; the review's assessment in brackets): (a) equate the arms with each other directly,
  keeping the reference only as an anchor of the pooled pace, by a joint search that targets the
  acceptance inequalities themselves rather than a least-squares objective (with the present
  search the default configuration fails H against F at every rung; the review's preferred
  starting point); (b) a stochastic reference, the reference's shares with the arms' own noise in
  logit space (reasonable, but F matches it by construction only if its state-dependent means are
  reproduced too); (c) one smaller initial log-std for every head of both arms, which shrinks the
  clipping, with the non-degeneracy check as its floor (defensible, changes exploration and needs
  fresh checks); (d) a cell tolerance sized to the noise, fixed before a new check on a new stream
  (a relaxation of A3's acceptance after its failure was seen; the weakest on present evidence);
  (e) keep A3 with its defect and disclose the non-degeneracy measure next to every result (an
  administrative fallback, inadequate as the basis of an attribution claim); (f) suspend eligible
  cycles until a replacement passes. Any replacement should also, by the review: compare
  cumulative fills by leg within the hour (slices 1, 3, 6 and 12) and hourly through each
  deadline, not only the first hour's totals; report how often the deadline floor and the
  participation cap bind for each arm, deadline hours included; choose offsets and rung on
  calibration data only and check the locked pair once, on noise keys of its own; gate the
  residual in deterministic evaluation too; and measure non-degeneracy by paired resampling, by
  leg and liquidity tercile, with its Monte Carlo error.

### A6, 2026-12-22: the advantage clock is tuned for each arm, and the flat champion ranks either clock (author's decision)

- **Decision.** On 2026-12-22, at about 08:45 UTC, the author adopted the rule that the operator
  proposed under the reading fixed in the plan of cycles `mandate-sim-04` to `-06`
  (`docs/hrl-search-cycles.md`): each arm uses the advantage clock that suits it, and the official
  flat opponent is the best flat variant under either clock.
- **Why.** A3 item 2 made GAE's lambda on a common hourly clock a default of every cycle and of
  any frozen candidate, to remove the longer credit horizon of H's upper level (review 3,
  finding 6). The hourly clock moves the slice levels' lambda from 0.95 to 0.9957 per slice. On the
  corrected code, with matched pace, F's mean development IS is 36.33 bp with the hourly clock and
  32.25 bp with lambda per decision (`mandate-sim-02` and `-05`); H's is 32.41 and 31.86. D is
  +3.92 bp with the hourly clock, above the minimum relevant effect, and +0.38 bp with lambda per
  decision (+0.50 bp with unmatched pace, `mandate-sim-06`). The default handicapped the
  comparator, and A3 item 4 ranked only flat variants that kept it.
- **Outcomes seen.** Every exploration cycle up to `mandate-sim-06`, on development data. No
  confirmation data exist or were touched.
- **1. The clock is a tuning choice.** `shared.lambda_clock` leaves the list of A3 item 2's
  defaults. For each arm the tuning grid on the tuning seed is learning rates times clocks (per
  decision, hourly), with the selection rule of A3 item 2 unchanged; the two arms may end with
  different clocks.
  - Until the runner has this joint grid, an exploration cycle fixes one clock for both arms and
    names it in its plan. **No candidate can be frozen before the joint grid exists and both its H
    and its F have been tuned with it.**
- **2. Flat champion (A3 item 4), widened.** The clock is not a departure: the frozen F is the
  complete flat variant with the lowest mean development IS of its final checkpoints among every
  flat variant run under either clock, the stronger challengers included, every other condition of
  A3 item 4 unchanged. Today that is the F of `mandate-sim-05` (32.25 bp), not the F of
  `mandate-sim-02` (36.33 bp).
- **3. What A3 wanted the common clock for is kept as a reported sensitivity.** With lambda per
  decision H's upper level again has the longer credit horizon that review 3 pointed at. A freeze
  must report D, on development data, with both arms on the hourly clock and with lambda = 1 at
  every level, next to the attribution checks of A3 item 6, and say what each shows.
- **Whether this is a tightening.** For the comparator it is: the champion is the minimum over a
  larger set of flat variants. H gets the same extra choice, through the same grid, so the change
  is symmetric and not a pure tightening in the sense of §0; on the evidence above it removes about
  4 bp from D. The author adopted it knowing that.
- **Everything else stands:** A3's other defaults and rules, A4, the endpoint, the controls, the
  minimum relevant effect, the error spending and the stop rules. A5 stays not adopted.
- **Left open, to be settled before any freeze.** A3 makes a fit with a gross-scaled training
  episode a failed fit, and a failed fit voids a confirmation attempt. One training pool in eleven
  had such episodes, for both arms alike (`mandate-sim-04`); at 20 to 60 seeds an attempt would
  often be void for a reason tied to neither arm.

### A7, 2026-12-22: a final targeted round, then the search stops (author's decision)

- **Decision.** On 2026-12-22, at about 08:45 UTC, told that with a well-tuned flat agent the
  hierarchy is ahead by 0.4 to 0.5 bp on development data (ten seeds of ten, an eighth of the
  minimum relevant effect), that it is above the best fixed rule, and that the operator thinks a
  pass very unlikely, the author chose, among three options (a final targeted round; stop now;
  continue to the spending cap): **four more exploration cycles, then the search stops and the
  result is written up whatever it is.**
- **The four cycles** (plans in `docs/hrl-search-cycles.md`, committed before each runs): training
  three times as long; a three-level hierarchy; regime inputs; passive orders off.
- **This replaces stop rules 2 and 3 of section 9** (the spending cap and the five attempts) with
  an earlier stop. Stop rule 1 stands in this form: if a cycle of the round reaches the minimum
  relevant effect with H below every control and the best fixed-pace member, the operator goes
  back to the author before anything else; nothing is frozen without a new decision.
- **After the round.** No further exploration cycle is planned or reserved. The paper reports the
  search as it ended (section 7): every cycle counted, the artefact found under A3's defaults, the
  small difference under the per-decision clock as exploration, and no confirmation attempt if
  none was made.

### A8, 2026-12-22: a correction to A4, and the closure of the search

- **Correction to A4** (no rule changes). A4 says that no learned arm had been trained or
  evaluated on the replay "beyond smoke runs that computed no comparison". That is wrong in its
  last words: two smoke tests of the replay code (`mandate-real-build-smoke` and `-smoke-r2`,
  labelled "NOT A RESULT") trained both arms for two updates and recorded the shortfall of both on
  two development episodes. They were code checks, they decided nothing, and the operator who
  wrote A4 had not looked at their numbers; but the sentence should have read "beyond two smoke
  tests of the code". The exploratory XL campaign had also replayed simulator-trained policies on
  the development folds (XL-3 (c), `docs/xl-results.md`), on a different task. The statement that
  A4 asks of the paper is therefore: no full-scale comparison of the two agents on this task was
  made on real data. The paper and `docs/hrl-search-results.md` say it that way. A4's decision and
  its reason are unaffected.
- **Closure.** The final round of A7 is complete (cycles `mandate-sim-07` to `-10`,
  `docs/hrl-search-cycles.md`). By A7 the search stopped on 2026-12-22: no further cycle is planned
  or reserved, no candidate was frozen, and no confirmation attempt was made. The record of the
  search as it ended is `docs/hrl-search-results.md`; its numbers are recomputed by
  `checks/hrl_search_results.py`. This file is not amended further for this search.
