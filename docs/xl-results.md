# XL campaign of 2026-12-21: exploratory results

**Status: EXPLORATORY.** This is the write-up of the campaign of `docs/protocol-xl.md`. That
protocol says that **no claim in the paper may rest on any result of this plan**, and
`docs/hrl-search.md` makes XL the exploration phase of a programme whose only countable result is
a confirmation on reserved data. Read accordingly:

- every interval is a 95 % t-interval over units (seed x path set in the simulator; folds on the
  real-data replay), descriptive, unadjusted for the many contrasts below, and never a
  significance test;
- an interval that contains 0 means that these data do not determine the sign. It never means
  that two arms are equivalent;
- nothing here goes into `manuscript/`.

**Sources.** Every number below is printed by `checks/xl_results.py`, output
`checks/xl_results.out`; "§n" points to its section. The script reads the committed summaries
(`results/xl/xl-2026-12-21/<experiment>/summary.json`), the logs and manifests, the HRL search's
ledger, XL-3 (c)'s summary (`results/xl/xl3c-2026-12-21/`), and the raw fits and per-episode
evaluations of the release `xl-2026-12-21` (archives checked against
`results/xl/xl-2026-12-21/raw-SHA256SUMS`). It recomputes each of the campaign's pre-declared
contrasts from the per-unit values and checks that it equals the campaign's own (all 55 do, and
so does XL-1's primary contrast; §2-§8). No number was copied by hand.

## 0. How to read the numbers

- **Units.** One unit is one seed of a learned arm on one evaluation path set (3 sets x 200
  episodes x 720 hours), so 15 units per learned arm (9 for XL-5ext, which has 3 seeds); a rule has
  one unit per path set. Net return is per 720-hour episode, as a fraction of initial value.
  Gross is the episode's mean gross exposure; turnover is traded notional per episode over value.
- **The market moves more between path sets than the arms differ.** Buy-and-hold's net return per
  unit of gross on the three path sets of preset m, hourly, base condition is +0.0045, +0.0131 and
  -0.0139 (§3). Its mean over the 600 episodes is positive (+0.0012 per episode), and it is the
  highest of any arm in the m and l cells (§9), but one path set in three has a negative drift.
  Every learned arm's net-return interval is therefore wide, and contains 0 in every cell of the
  base condition (§9).
- **Exposure.** The simulator has a positive mean drift on the evaluation paths, so an arm that
  holds more earns more on average, and loses more in a crash. In M1 the paired differences
  between arms followed the exposure difference (`docs/m1-results.md`). Beside every contrast
  between learned arms, §3-§8 print both arms' gross and turnover, and three exposure checks:
  1. **net per unit gross** of each arm;
  2. **excess over the drift benchmark**: a unit's net return minus its gross times buy-and-hold's
     net return per unit gross on the same path set and condition. This is what the unit earned
     beyond holding its average exposure passively, with buy-and-hold's entry cost. It is a
     descriptive, linear decomposition that ignores when the exposure was held;
  3. **net on gross within path set**: the regression over both arms' units after removing each
     path set's mean, and whether the two arms' gross ranges overlap at all.

  "Explained by exposure" below means: the raw difference in net return is accompanied by a gross
  difference of the same sign, and the excess over the drift benchmark is much smaller than the
  raw difference or has an interval containing 0. Where the two arms' gross ranges do not overlap,
  the data cannot say what either arm would earn at the other's exposure, and the text says so.

## 1. Headlines

| Experiment | Headline (exploratory) | Exposure caveat |
|---|---|---|
| XL-1 | A longer window classifies the regime a little better; a larger network does not. The primary contrast (256/168 - 64/24) is -0.018 log-loss [-0.021, -0.016]. Every ELTRA is far from the reference filter (log-loss 6.2-6.5 times the filter's with volume features). | Not applicable (classification). |
| XL-2 | No contrast between ELTRA sizes (net return, CVaR) or between ELTRA and no ELTRA (net return) has a determined sign; feeding the true regime posterior moved net return by -0.000004 [-0.000025, +0.000018]. | `hrl2_no_eltra` holds 10 % more gross and turns over 30 % more; its higher CVaR (+0.004) goes with that exposure. |
| XL-3 (a) | Under the crash scenario every learned arm's drawdown rises by 0.025-0.029; the crash loss is almost exactly proportional to gross (within-set r = -0.995). | Nothing indicates de-risking in a crash: the learned arms' loss per unit gross is close to buy-and-hold's. |
| XL-3 (b) | Stress-randomised training lowers crash drawdown by 0.019 (`hrl2`) and 0.022 (`hrl2_no_eltra`); its base-condition difference in net return has no determined sign. | Most of it is lower exposure: the stress-trained arms hold 36-40 % less gross. Per unit gross the crash drawdown falls by 4 % (0.287 to 0.276). |
| XL-3 (c) | On the replay (54 episodes, 2022-2026 test blocks) every learned arm loses on average (about -0.005 per episode for the ELTRA arms, -0.02 for the raw-feature arms); every fold-unit interval contains 0; the transfer gap is negative for every arm. Run on CPU after the campaign. | The raw-feature arms hold 2.8-4.2 times their simulator gross on real data; the ELTRA arms keep theirs. Contrasts between arms follow those exposure differences. |
| XL-4 | A learned 5-minute EOA changes implementation shortfall against one hourly slice by +0.01 bp (s), +0.67 bp (m) and -0.58 bp (l); net return differences contain 0. | In m the 5-minute `hrl2` holds 1.7 times the gross; in l the gross is nearly equal (0.96), so the l reduction is not an exposure effect. The not pre-declared `hrl2` - `flat` contrast compares 13-16 times different exposures at 5 minutes; the data cannot separate arm from exposure there. |
| XL-5 | `hrl3` - `hrl2` net return -0.0001 [-0.0005, +0.0003]; the tactical level adds 6 decisions a day and lowers the tracking gap. The capacity control's difference from `hrl2` has no determined sign. | Gross ranges overlap (0.25 vs 0.26), so exposure does not confound this contrast; nothing favours depth. |
| XL-5ext | 10M more hours move both arms toward cash (gross 0.28 to 0.06-0.07); `hrl3_ext` - `hrl2_ext` -0.00003 [-0.0003, +0.0003]. | The extension's change in net return follows its fall in exposure. |

## 2. XL-1: ELTRA scaling and regime classification

- **Question.** Does a larger ELTRA (h 64 to 256) or a longer window (T 24 to 168) classify the
  latent regime better?
- **Expectation stated before the run.** Little gain from T beyond 24, because mean regime
  durations are 2.5-6.7 h; possibly a gain from h up to the reference filter's level; the gap to
  the filter matters more than the absolute accuracy.
- **Primary contrast.** Test log-loss, 256/168 - 64/24, on the three diagonal seeds: **-0.0183
  [-0.0205, -0.0160]** (§2; equal to the campaign's).
- **What the numbers show.**
  - The pattern is the reverse of the expectation. On seed 0's grid, T 168 - 24 lowers log-loss at
    every h (-0.026, -0.030, -0.034 at h = 64, 128, 256), and h 256 - 64 raises it at every T
    (+0.016, +0.010, +0.009). The diagonal moves h and T together; the grid attributes the primary
    contrast's gain to the window, not to the size. The grid has one seed per cell, and the seed
    spread on the diagonal (0.8154-0.8198 for 64/24) is about a sixth of the T effect, so this
    attribution is itself uncertain.
  - The gain is small against the gap to the reference filter. With M1's 50 features, ELTRA's
    log-loss is 0.790-0.833 against the filter's 0.127 (6.2-6.5 times), and its balanced accuracy
    0.567-0.610 against 0.955 (0.59-0.64 of the filter's). Switch detection takes about 1.0 h
    (filter 0.09 h). Calibration is fine (ECE 0.003-0.021).
  - The filter's advantage is mostly the volume information. Without the six volume features the
    filter's log-loss is 0.717 and ELTRA's 0.944-0.963 (1.32-1.34 times). With them the filter
    falls to 0.127 while ELTRA's is 0.79-0.83: the volume features gain the filter about 0.59 of
    log-loss and ELTRA about 0.15. In this simulator, volume reveals the regime by design
    (`docs/decisions/XL.md`).
  - Early stopping ended every fit after 3-6 of at most 15 epochs.
- **What they do not show.** That ELTRA learned anything a deployable classifier could use on
  real data: the regimes, the volume link and the filter are the simulator's.

## 3. XL-2: ELTRA scale and the downstream policy

- **Question.** Does a better regime classifier improve the strategic policy (preset m, hourly,
  execution off)?
- **Expectation stated before the run.** None: the protocol states the question and the primary
  contrast only.
- **Primary contrasts** (§3; equal to the campaign's):
  - net return, 256/168 - 64/24: **-0.000001 [-0.000022, +0.000019]**; gross 0.170 vs 0.171,
    turnover 0.435 vs 0.440;
  - episode CVaR, 256/168 - 64/24: **-0.00026 [-0.00062, +0.00010]**.
- **Secondary.** Each ELTRA arm - `hrl2_no_eltra`, net return: +0.000003, +0.000012, +0.000002,
  all with intervals of about +-0.00015. `hrl2_no_eltra` holds more gross (0.189 vs 0.170-0.171)
  and turns over more (0.570 vs 0.435-0.440). Its episode CVaR is higher by 0.0044 [0.0033,
  0.0055] than `hrl2@h64T24`'s, with 10 % more gross. After the drift benchmark the net
  differences are +0.000024 to +0.000034 per episode; two intervals contain 0, and the third
  (128/72, [+0.000002, +0.000065]) is just above it.
- **Reference posterior.** `hrl2` fed the filter's true posterior instead of ELTRA's regime output
  differs from `hrl2@h64T24` by -0.000004 [-0.000025, +0.000018] in net return, at the same gross.
- **What the numbers show.** The regime input made no visible difference to the policy's outcomes
  at this budget. The three ELTRA arms and the filter arm have validation net returns at 1M ticks
  within 0.00001 of each other (-0.00586/-0.00587, §10) and evaluation net returns within 0.00002
  (§3). Neither a better classifier (XL-1) nor a near-perfect one showed up in the policy's results.
- **What they do not show.** That regime information is useless for allocation: the policy may
  not have learned to use it in 5M ticks, or the reward may not reward it (Section 9).

## 4. XL-3: stress, randomised training and sim-to-real

### (a) Degradation under stress (evaluation only)

- **Question.** How do the policies trained on the base simulator degrade under crash, volatility
  shift, liquidity drought and correlation breakdown?
- **Primary contrast.** Drawdown and CVaR, crash - base, per arm (§4): for the four `hrl2` arms
  max drawdown rises by 0.025 and episode CVaR by 0.029; for `hrl2_no_eltra` by 0.029 and 0.034;
  for buy-and-hold by 0.124 and 0.129.
- **What the numbers show.** The degradation is proportional to exposure. In the crash, the
  drawdown per unit gross is 0.286-0.287 for every base-trained arm, 0.276-0.279 for the
  stress-trained ones and 0.255-0.256 for buy-and-hold and equal weight; the net return per unit
  gross is -0.167 to -0.168 against buy-and-hold's -0.160. Within a path set, the crash net
  return of `hrl2@h64T24` and `hrl2_stress@h64T24` units lies on one line in gross (r = -0.995).
  The learned arms lose less than buy-and-hold in proportion to their 17-19 % gross; their loss per
  unit gross is no smaller than buy-and-hold's, so nothing indicates a reaction to the crash. Correlation breakdown and liquidity drought change net return by 0.00004 or
  less for the learned arms (buy-and-hold: 0.0003 or less); the volatility shift raises it by
  0.003-0.006 for the learned arms and by 0.030 for buy-and-hold, again in proportion to gross.

### (b) Stress-randomised training

- **Question.** Does training with a stress scenario drawn per episode reduce the degradation, and
  at what cost in the base condition?
- **Primary contrasts** (§4; equal to the campaign's):

  | Contrast | Crash max drawdown | Crash episode CVaR | Base net return | Gross, stress / base-trained |
  |---|---|---|---|---|
  | `hrl2_stress@h64T24` - `hrl2@h64T24` | -0.0188 [-0.0248, -0.0129] | -0.0259 [-0.0342, -0.0175] | -0.00012 [-0.00057, +0.00033] | 0.109 / 0.170 (crash), 0.109 / 0.171 (base) |
  | `hrl2_no_eltra_stress` - `hrl2_no_eltra` | -0.0225 [-0.0273, -0.0176] | -0.0318 [-0.0386, -0.0251] | -0.00013 [-0.00063, +0.00037] | 0.116 / 0.192 (crash), 0.114 / 0.189 (base) |

- **What the numbers show.** The reduction is mostly an exposure reduction. Stress training
  lowered gross by 36-40 %. Per unit gross, the crash drawdown falls by 0.011 [0.006, 0.015]
  (`hrl2`) and 0.007 [0.004, 0.011] (`hrl2_no_eltra`) out of about 0.287: about 4 % and 2.5 %. In crash
  net return, the stress-trained `hrl2` loses 0.0117 less; after the drift benchmark 0.0019 [0.0015,
  0.0022] of it remains, so on this benchmark about five sixths of the improvement goes with the
  lower exposure. The base-condition difference in net return has no determined sign (interval
  +-0.00045), and under the
  volatility shift the stress-trained arms earn less (-0.0019 and -0.0023, with gross 0.63 times),
  again in line with exposure (excess over the drift benchmark +0.0001 and +0.00003).
- **What they do not show.** That randomised training taught the policy to recognise or hedge a
  crash. A policy that simply holds less would show most of the same reduction.

### (c) Simulator-trained policies on the real-data replay

**Run on CPU on 2026-12-21, after the campaign** (plan: `docs/hrl-search-cycles.md`, run
`xl3c-cpu-2026-12-21`; output `results/xl/xl3c-2026-12-21/`; the per-episode file is not committed,
its SHA-256 is in `raw-SHA256SUMS` there). `run_xl.py --experiment xl3c` replayed the campaign's
policies, read from the release, on the development-only copy of the panel (`HRL_DEV_ONLY=1`,
rows before 2026-07-01 only, 159 columns). Nothing was trained. 15.7 minutes of one CPU process,
14.6 GB peak memory.

- **Question.** How do simulator-trained policies perform on the real-data replay
  (`experiments/envs_real/`)?
- **Design, as the protocol defines it.** XL-2's policies (as XL-3 (a) evaluates them) and XL-3
  (b)'s, 5 seeds each, and the non-RL baselines; item B's cost model; episodes only inside the
  folds' development test blocks: 54 non-overlapping 720-hour episodes, six per fold, from
  2022-01-01 to the last episode's end at hour 74,448 (before 2026-07-01) (§5). `hrl2_filter` is
  not replayed: its regime input is the simulator's model-based filter, undefined on real data.
  The policies use the simulator's feature normaliser and ELTRA, as trained.
- **Primary contrast.** None is pre-declared for (c). The protocol asks for the transfer gap, real
  minus simulated, per arm, as a descriptive number.
- **The unit.** The folds are consecutive half-years of one market path, and the seeds of a
  deterministic policy see the same episodes, so the 45 seed x fold units are not independent.
  The intervals below use the fold as the unit (mean over seeds, n = 9). Over seed x fold units
  the intervals are narrower and would exclude 0 for every learned arm; that precision is not
  real (§5 prints both).

| Arm | Replay net return (fold unit) | Simulator base net | Gap (real - sim) | Gross sim -> replay | Turnover sim -> replay | Shortfall (bp) sim -> replay |
|---|---|---|---|---|---|---|
| `hrl2@h64T24` | -0.0049 [-0.0172, +0.0075] | +0.0003 | -0.0052 | 0.171 -> 0.183 | 0.44 -> 0.61 | 2.7 -> 16.7 |
| `hrl2@h128T72` | -0.0048 [-0.0173, +0.0077] | +0.0003 | -0.0051 | 0.170 -> 0.183 | 0.44 -> 0.61 | 2.7 -> 16.7 |
| `hrl2@h256T168` | -0.0050 [-0.0177, +0.0076] | +0.0003 | -0.0053 | 0.170 -> 0.187 | 0.44 -> 0.61 | 2.6 -> 16.7 |
| `hrl2_no_eltra` | -0.0194 [-0.0543, +0.0154] | +0.0003 | -0.0197 | 0.189 -> 0.523 | 0.57 -> 1.78 | 3.2 -> 46.2 |
| `hrl2_stress@h64T24` | -0.0030 [-0.0107, +0.0046] | +0.0002 | -0.0032 | 0.109 -> 0.118 | 0.34 -> 0.46 | 1.9 -> 12.2 |
| `hrl2_no_eltra_stress` | -0.0221 [-0.0498, +0.0057] | +0.0002 | -0.0222 | 0.114 -> 0.483 | 0.44 -> 1.84 | 2.4 -> 45.9 |
| `buy_and_hold` | -0.0176 [-0.0784, +0.0432] | +0.0012 | -0.0188 | 1.00 -> 0.87 | | |
| `equal_weight` | -0.0258 [-0.0975, +0.0459] | +0.0011 | -0.0268 | 1.00 -> 1.00 | | |

- **What the numbers show.**
  - Every learned arm and every rule except cash has a negative mean net return on the replay, and
    every interval contains 0. Six or seven of the nine folds are negative for every learned arm.
    The folds differ more than the arms: buy-and-hold's net return per unit gross runs from -0.196
    (2022-H1) to +0.098 (2023-H2).
  - The transfer gap is negative for every arm. For the ELTRA arms it is about -0.005 per episode
    at nearly the simulator's exposure (gross 0.18-0.19); their shortfall per traded notional is
    6 times the simulator's (16.7 against 2.7 bp) and their turnover 1.4 times.
  - **The two kinds of input transfer differently.** The arms that read M1's raw features, scaled
    with the simulator's normaliser (`hrl2_no_eltra` and its stress-trained version), hold 2.8 and
    4.2 times their simulator gross on the replay (0.52 and 0.48) and turn over three to four times
    as much. The arms that read ELTRA's outputs keep their simulator exposure. Why was not
    checked: the raw-feature arms see M1's 50 features scaled with the simulator's statistics, the
    ELTRA arms see ELTRA's eight outputs. It is a difference of inputs, not of hierarchy.
  - Contrasts (fold unit, §5): `hrl2@h256T168` - `hrl2@h64T24` -0.00015 [-0.00048, +0.00018];
    `hrl2@h64T24` - `hrl2_no_eltra` +0.0145 [-0.0082, +0.0372], with 0.35 times the gross (excess
    over the drift benchmark +0.0090 [+0.0003, +0.0176]); `hrl2_stress@h64T24` - `hrl2@h64T24`
    +0.0019 [-0.0029, +0.0066], with 0.64 times the gross. On the replay, as in the simulator, the
    differences between learned arms go with their exposure differences.
  - Against the rules: no learned arm's difference with buy-and-hold or equal weight has a
    determined sign (intervals of +-0.03 to +-0.06). Cash, at 0, has the highest mean; the v1 moving
    average and momentum rules lose 6-12 % per episode.
- **What they do not show.** Anything about hierarchical RL on real data: these policies were
  trained on a simulator with illustrative parameters and never saw a real bar. The test blocks
  are development data that earlier replays and the edge search have used. The gap mixes the
  policies' transfer with the period: buy-and-hold's own gap is -0.019, and its mean net return
  over the 54 episodes is negative.

## 5. XL-4: number of assets and execution cadence

- **Question.** How do HRL and flat RL scale from 4 to 20 to 100 assets (presets s, m, l), and from
  hourly execution to a learned 5-minute execution layer?
- **Expectation stated before the run.** None in numbers. The protocol sized the 5-minute cells as
  latency-bound; that part was confirmed by XL-0.
- **Primary contrast.** Learned 5-minute EOA - one hourly slice, for `hrl2`, per preset (§6; equal
  to the campaign's):

  | Preset | Shortfall (bp) | Net return | Gross, 5 min / hourly | Turnover, 5 min / hourly |
  |---|---|---|---|---|
  | s | +0.006 [-0.097, +0.110] | +0.000014 [-0.000030, +0.000058] | 0.243 / 0.240 | 0.642 / 0.593 |
  | m | +0.667 [+0.557, +0.776] | +0.00024 [-0.00060, +0.00109] | 0.291 / 0.171 | 0.623 / 0.440 |
  | l | -0.578 [-0.803, -0.353] | +0.000008 [-0.000068, +0.000085] | 0.263 / 0.274 | 0.432 / 0.462 |

- **What the numbers show.**
  - Only in preset l does the learned 5-minute EOA lower shortfall (by 0.58 bp of 4.15), at nearly
    equal exposure (gross 0.96 times, turnover 0.93 times). In m it raises shortfall by 0.67 bp
    while the 5-minute policy holds 1.7 times the gross and trades 1.4 times as much, so the two
    cadences there are different allocation policies, not the same orders executed differently.
    In s the difference has no determined sign.
  - No net-return difference has a determined sign.
- **`hrl2` against `flat` (not pre-declared; asked of this write-up).** In every cell the
  hierarchy holds more: 4.3 times the gross in s hourly, 1.5 times in m hourly, 1.8 times in l
  hourly, and 13-16 times at 5 minutes, where `flat` holds 0.018-0.020 gross against
  `hrl2`'s 0.24-0.29 (§6). The raw net-return differences are +0.00023 to +0.00083 and every
  interval contains 0. After the drift benchmark `hrl2` keeps an excess of +0.00015 to +0.00050
  over `flat`, with intervals above 0 in all six cells. But **the gross ranges of the two arms do
  not overlap in five of the six cells**, so these data cannot say what a flat agent would earn at
  the hierarchy's exposure. Part of the excess is `flat`'s own costs: at 5 minutes it trades while
  holding almost nothing, and its excess is about -0.00006 per episode in m and l. The apparent
  advantage of the hierarchy over the flat agent in XL-4 is, to the extent these data can tell,
  an exposure difference; the remainder cannot be separated from it.
- **Why `flat` holds so little at 5 minutes.** Its stochastic training rollouts lost 83-91 % of
  value per episode in the first five PPO iterations at 5 minutes (17-25 % hourly), against
  0.4-1.9 % for `hrl2` (§10). By the last iterations they still lost 12-17 % at 5 minutes. On validation its
  gross fell from 0.26-0.37 at 1M ticks to 0.018-0.020 at 5M (§10). These numbers fit a flat agent
  that learned to stay out of a market where its own exploration at every 5-minute slice was very
  expensive; the files do not isolate that cause.
- **Against the rules.** Buy-and-hold has the highest mean net return in every m and l cell (§9).
  No learned arm's difference with buy-and-hold or equal weight has a determined sign (intervals
  of about +-0.004 to +-0.006, set by the path sets). Against cash, every `hrl2` interval contains
  0; `flat` in s at 5 minutes is below cash, -0.00039 [-0.00064, -0.00013]. The v1 rules lose in
  every cell.
- **What they do not show.** Any scaling law in the number of assets: three presets, one ELTRA
  (trained on m, transferred to s and l), and net returns dominated by path-set variation.

**XL-4lr (learning-rate check, 1M ticks, seed 0).** Every one of the 36 validation net returns is
negative (§7). The selected rate differs from the default 3e-4 in four cells (`flat` l hourly
1e-4; `hrl2` m 5-minute, s hourly and s 5-minute 1e-3). For `hrl2` the three rates differ by at
most 0.0012 in validation net return, for `flat` by up to 0.0027. In 11 of the 12 cells the
selected rate is the one whose policy held the least gross on validation (§7): when every policy
loses on the validation paths, selecting on validation net return selects lower exposure.

## 6. XL-5 and XL-5ext: depth at scale (preset l, 5-minute execution)

- **Question.** At 100 assets with 5-minute execution, does a tactical level help?
- **Primary contrasts** (§8; equal to the campaign's):
  - `hrl3` - `hrl2`, net return: **-0.00011 [-0.00051, +0.00029]**; gross 0.249 vs 0.263 (ranges
    overlap), turnover 0.464 vs 0.432; decisions per day +6 (by construction); tracking gap
    **-0.0016 [-0.0018, -0.0014]**;
  - XL-5ext, `hrl3_ext` - `hrl2_ext` after 15M ticks (3 seeds): net return **-0.00003 [-0.00031,
    +0.00026]**, tracking gap -0.0006 [-0.0007, -0.0005]; gross 0.070 vs 0.063.
- **Capacity control.** `hrl2_cap` - `hrl2`: +0.00005 [-0.00009, +0.00019], gross 0.281 vs 0.263.
  `hrl3` - `hrl2_cap`: -0.00015 [-0.00066, +0.00035].
- **What the numbers show.** No net-return contrast in favour of the third level has a determined
  sign, at overlapping exposure.
  After the drift benchmark, `hrl3` - `hrl2` is -0.00007 [-0.00013, -0.000002]: if anything,
  slightly worse. The tracking-gap reduction is the one consistent difference, and it is a
  coordination measure (how closely execution follows the targets), not a return. `hrl3`'s
  training rollouts lost more than `hrl2`'s throughout (first five iterations -0.033 vs -0.019;
  last five -0.023 vs -0.011, §10).
- **What the extension changed.** 10M more hours moved both arms toward cash: on seeds 0-2, gross
  fell from 0.28 to 0.07 (`hrl3`) and to 0.06 (`hrl2`), turnover from 0.51 and 0.44 to 0.21 and
  0.15.
  Net return fell by 0.0006 for both (intervals about +-0.0018), and after the drift benchmark the
  change is +0.00003 and -0.000001: on this benchmark the extension's change in return is
  accounted for by its change in exposure. No difference between the arms with a determined sign
  appeared at 15M ticks either.

## 7. Learning curves (all experiments)

Validation: 64 episodes of the `validation` stream, evaluated at 1M, 2.5M and 5M ticks per seed
(and at 15M for XL-5ext), with deterministic policies (§10).

- **Every curve is mostly a fall in exposure.** In all 21 (arm, cell) groups the validation gross
  at 5M is below the gross at 1M: 0.39-0.42 times for the XL-2 arms, 0.25-0.26 for the
  stress-trained arms, 0.39-0.64 for `hrl2` in XL-4, 0.56-0.62 in XL-5, and 0.05-0.38 for `flat`
  (0.05-0.08 at 5 minutes). XL-5ext continued the fall to 0.06-0.07.
- **Validation net return is negative at every checkpoint, and roughly proportional to gross.**
  Its ratio to gross is between -0.043 and -0.008 at all 65 (arm, cell, checkpoint) points (for
  `hrl2` m hourly: -0.013 at 1M, -0.017 at 5M). On the validation paths, holding exposure lost
  money for every policy at every checkpoint, while the evaluation paths have a positive mean
  drift. The "improvement" of validation net return with training (for `hrl2` m hourly from
  -0.0059 to -0.0029) comes with the fall in gross: net per unit gross did not improve.
- **Training rollouts** also lost money on average throughout (for `hrl2` m hourly -0.012 per
  episode in the first five iterations, -0.007 in the last five). The reward is M1's: net return
  minus CVaR and drawdown penalties (`xl/arms.py`), which penalise exposure whatever the drift.
- **Did 5M ticks suffice?** Not for a stable policy: gross was still falling at 5M in every group,
  and the 10M-hour extension kept moving the arms toward cash. 5M was a cost choice, and the
  protocol said that it does not show convergence. These curves show the policies still changing
  at 5M.
- No baseline was evaluated on the validation paths, so the files cannot separate how much of the
  validation loss is the paths' drift and how much the policies' costs.

## 8. Integrity, deviations, compute

**Failed, diverged or excluded units: none, verified (§1).**

- 105 policy fit files (XL-2 15, XL-3 (b) 6, XL-4lr 36, XL-4 36, XL-5 6, XL-5ext 6) and 18 ELTRA
  fits, the counts the protocol plans; every fit's parameters are finite.
- 1,311 evaluation units in the summaries: none has a non-finite episode or a ruined episode.
- No log line matches traceback, non-finite, diverged, exception, error or nan. XLA printed
  `INTERNAL: RET_CHECK failure (thunk_emitter.cc:2063)` 24 times in three bursts, one per shard,
  all while compiling XL-4lr's `flat` s/5-minute fit, the cell where XL-0 logged the same
  message; the compilation went on, and those fits finished with finite parameters.
- XL-4's `hrl2` m/hourly cell is XL-2's `hrl2@h64T24` fit run a second time with the same seeds,
  rate and pool: parameters and evaluation units are identical (§1). It is one fit, not a
  replication.

**Deviations from the protocol.**

- Three RTX 4090 instead of five (amendment of 2026-12-21): shards assign seeds by `seed mod 3`. The
  design is unchanged.
- XL-3 (c) was not run with the campaign (`--no-real`) and was run later on CPU (Section 4).
- No cut rule was applied; XL-0 was repeated across the shards inside the campaign.

**Compute and cost (§11).** Ledger row `xl-2026-12-21`: 11.70 GPU-h and 10.41 USD (the campaign's
pod, 3.86 h x 3 GPUs, 10.31 USD, plus a pod whose start failed, 0.12 GPU-h, 0.11 USD); the
script's own counter gives 11.49 device-hours. With the XL-0 pilot (0.99 GPU-h, 0.88 USD), cycle
`xl` cost 12.69 GPU-h and 11.30 USD, against the 17.0 GPU-h estimated from XL-0's rates and the
33.7 GPU-h target. XL-3 (c) ran on CPU and cost nothing (ledger row `xl3c-cpu-2026-12-21`).

## 9. What XL suggests for the HRL search, and what it does not

XL's comparisons of arms are comparisons of exposure. Where the arms hold similar exposure
(XL-2's ELTRA sizes, XL-5's depth and capacity), no difference in net return has a determined sign.
Where the hierarchy appears to beat the flat agent (XL-4), it holds 1.5 to 16 times the gross, and
these data cannot separate the arm from its exposure. Where stress training appears to cut crash
losses (XL-3 (b)), it mostly cut exposure. This is M1's confound again. It is consistent with the
reason the programme chose an endpoint that cannot be met by holding less (`docs/hrl-search.md`,
section 4.1); it is not evidence for that endpoint.

**Observations worth turning into a hypothesis for a mandate-task cycle:**

1. **A flat agent acting at every 5-minute slice is expensive to train by exploration.** Its
   stochastic rollouts lost 83-91 % per episode at the start, against 0.4-1.9 % for the two-level
   agent, and it ended near cash (Section 5). In the mandate task cash is not an option: every
   arm must complete the same parent orders, so the same cost of exploration would show up as
   shortfall during training. A hypothesis for a mandate cycle: at equal training budget, the flat
   5-minute executor's learning curve on the mandate's shortfall is slower than the hierarchical
   one's. It is the programme's own motivation (credit assignment over 288 decisions per order,
   `docs/hrl-search.md` section 4.2), now with an observation behind it. XL does not show it,
   because in XL the flat agent could escape to cash.
2. **The one pre-declared cost contrast with a determined sign at near-equal exposure is in
   execution.** In preset l the learned 5-minute EOA lowered shortfall by 0.58 bp against one
   hourly slice, at gross 0.96 times and turnover 0.93 times (Section 5); in s its sign is not
   determined, and in m the comparison is confounded by exposure.
   The mandate task measures exactly this quantity, but against TWAP to the deadline, a much
   stronger control than one immediate hourly slice. The observation only says that the learned
   5-minute layer can find some cost reduction in the simulator, on large cross-sections.

**Observations not worth a mandate-task hypothesis, and why:**

- *ELTRA size and window (XL-1, XL-2).* A better classifier, and even the true posterior, made no
  visible difference to the policy's outcomes. On the mandate task the allocation is given, so the regime input matters
  only through execution timing, which XL did not test.
- *Stress-randomised training (XL-3 (b)).* Its effect is mostly lower exposure, which the
  mandate's fixed tape removes.
- *Depth (XL-5).* No contrast in `hrl3`'s favour over `hrl2` has a determined sign at overlapping
  exposure, and its training rollouts lost more. A third level is not where XL points.
- *Longer training (XL-5ext).* It moved both arms toward cash. On the mandate it would have to be
  tested again, because that escape is closed there; XL says nothing about it.
- *Any net-return contrast.* Net returns in XL are dominated by path-set drift and by exposure,
  and the programme's endpoint is not net return.

Two lessons for any later cycle, not hypotheses: on validation paths where every policy loses,
selection on validation net return selects lower exposure (11 of 12 rate choices in XL-4lr);
and every comparison should print exposure and turnover beside it.

This section does not propose a candidate. Exploration cycles are planned in
`docs/hrl-search-cycles.md`.
