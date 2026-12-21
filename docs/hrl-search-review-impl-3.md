# HRL search: adversarial review 3 of the mandate implementation (Codex)

Part of #1, #8

Reviewed `origin/v2` at `e22f438`, including the revision after review 2
(`docs/decisions/XL.md:777–827`). **Do not freeze this implementation.** On clean,
complete inputs I found no sign error or double charge in D. The runner can certify
inconsistent evidence, and several differences between the arms can produce a
positive D without demonstrating a benefit from learned hierarchical control.

This is an independent simulator review. I did not inspect the running cycle's
outputs, open confirmation data, use a GPU or run a training campaign. **CPU**
means a test or a small numerical probe, **Read** means a code trace or derivation,
and **Suspected** marks an unmeasured consequence. Whether a particular run
encountered a failure mode requires its own audit. Paths below start in
`experiments/xl/` unless prefixed with `docs/`. E denotes
`../envs_xl/src/envs_xl/env.py` and M1 denotes `../m1/m1/`.

## Findings, most serious first

### 1. BLOCKER · Resume and merge can assign the wrong policy to a result

**CPU + Read** · `run_mandate.py:298–316,338–356,391–446,484–528,614–646,886–914,989–994,1026–1028`.

The new directory manifest is atomically claimed and compared. Its initial
artifact glob `[fe][iv][ta]*_*.pkl` catches fits and evaluations but misses
`ckpt_*.pkl`. In a temporary directory with only `raw/ckpt_H_r1_s0.pkl`, the
exact glob allowed a new manifest. A synthetic checkpoint at update 2 of 2
resumed with zero iterations and received the caller's label, rate and budget.
A partial restore can therefore continue another configuration's optimizer or
adopt its best validation score. A different rate at the same index has the
same filename.

The normal `all` path compares an evaluation identity to the selected parameters
before reuse. It trusts the fit file itself, and that identity excludes the fit's
subsequent failure history. An unchanged best checkpoint can keep an old clean
evaluation after a later divergence. Standalone merge skips checks of the
identity, fit, rate selection and controls manifest. In a synthetic two-seed smoke
merge I supplied `ident.fit="wrong"`, `selected_finite=False`, one fit file
for four evaluations and no rate selection. It returned `complete=true`.
The directory check alone cannot catch a misplaced file inside a valid directory.

**Smallest fix.** Include checkpoints in the orphan check. Embed and check the
manifest digest and arm, seed, rate, update, budget and pool in every artifact.
At merge, verify both manifests, reconstruct the selected fits and parameter
digests, and take failure history from the final fits even on evaluation cache
hits. Require the exact planned inventory and consistent log lengths.

### 2. BLOCKER · A complete summary can contain missing or non-finite shortfalls

**CPU + Read** · `run_mandate.py:221–233,468–539,557–575,603–626`,
`xl/mtask.py:494–516,523–558`.

Merge compares seven fields to TWAP exactly, including base versus doubled
costs. It trusts a separately stored episode count and flags. It never proves
the arrays cover the planned episodes, seven directives and twenty assets, that
the episodes are distinct, or that the amounts reconcile. The denominator
`notional` is read independently of the checked `q,B`. Changing only H's
denominator can lower positive IS while the tape check still passes. In the
temporary fixture, replacing H seed 1's S by NaNs with stored `bad=0` produced
`complete=true`, `mean_d=NaN`. This tests the artifact boundary. The live scan
does flag a non-finite accumulated S.

**Smallest fix.** Check expected episode keys in order, shapes, all numeric
fields, scheduled issues and settlements, `filled + settled ≈ q`, signs,
`unfilled ≈ |r|B` and `S ≈ cost + timing`. Recompute `|q|B` in float64.
Fail closed before aggregation. Keep an account reconciliation per episode.
Test duplicate blocks, altered denominators and missing parents with clean flags.

### 3. BLOCKER · Failure history is lost between validation and eligibility

**CPU + Read** · `run_mandate.py:267–276,313–355,401–414,434–446,502–516`,
`xl/marms.py:341–344,370–389,416–421,574–589`,
`xl/mtask.py:405–409,429–437,502–512`. Compare review answers 2/32 and
10/39–41 in `docs/decisions/XL.md:795–805`.

A bad, capped, short or non-finite validation returns infinity. This prevents
that checkpoint winning but leaves no sticky failure flag. In the resumed
fixture, validation scores 1 then infinity, finite parameters and clean training
logs yielded selected and final finiteness true and zero failed training
episodes. That fit meets the rate eligibility predicate. The same applies to a
failure at initialization. If every rate fails, the fallback chooses among
them anyway, though the ordinary paired summary flags no eligible rate.

The scan checks **squashed** shares. A finite F with actor weights set to
`1e38` and bias `3.2e38` on one synthetic week gave 80,114 non-finite raw
actions, `bad=False` and no gross flag. Sigmoid maps infinities to valid
endpoints. Critic outputs, optimizer state and PPO diagnostics do not enter
the episode flag. This stress case gives no estimate of divergence frequency.

**Smallest fix.** Persist reason counts at every validation and training step.
Check finite raw samples, means, values, log probabilities, losses, gradients,
parameters and optimizer state before discarding them. Reject a failed fit at
selection and merge. Specify separately how initialization and rejected grid
trials count. Abort selection when no rate qualifies.

### 4. MAJOR · The gross detector can both invent and miss binding

**CPU + Read** · E:155–166,401–422,448, `xl/mtask.py:63,284–306,441–443,475–478`,
`tests/test_mandate.py:235–274`.

* With a 10M account at prices 100, hold 190,000 units of asset 1 against
  −9M cash. Request a market buy of 10,000.05 units of asset 0 and a passive
  sale of 5,000 of asset 1, ample flow and zero depth. The actual buy was
  10,000, final gross 1.95 and `gross_scaled=False`. The relative tolerance
  hides the reduction. Conversely 1.9998 gross can trip the proximity test
  without scaling. E's reported gross uses the pre-trade value and prices.
* On the 16 weeks below, a JIT-compiled batch of constant-share policies
  flagged 1/16 weeks for shares (hour, market, passive) = (0.5, 0.5, 0.5)
  and 3/16 for (1, 0.5, 0.5). Raising the cap from 2 to **one million**
  flagged the same weeks (indices 4 and 6/8/10 respectively), with identical
  remaining fractions and S. Peak gross was 1.1934 and 1.2230 or less.
  Adding tracing changed the flags. **Suspected** floating-point differences
  in reconstructing the requests. I did not isolate the compiler operation.
  Neither default GRU flagged in deterministic evaluation or three stochastic
  rollouts per arm on these weeks. GPU incidence is unknown.

A single false alarm can eliminate an entire fit. The frequency can depend on
how often each policy mixes market and passive orders. **Smallest fix.** Return
the actual per-leg scaling decisions from the two calls in E, before combining
legs. Keep near-limit exposure separate. Test compiled batches with an
unreachable cap and tiny real reductions. Require explicit gross evidence in
`xl/confirm.py:59–64,376–402` too. A synthetic passing record with an extra
`gross_bound=True` still returned `pass` because the guard relies on the
caller setting `complete=False`.

### 5. MAJOR · Initial pace alone produces a gap of the order being sought

**CPU + Read** · M1 `nets.py:24–35,57–68`, `xl/marms.py:298–310,357–423`,
`xl/mtask.py:406–414,430–441`, E:401–420.

At zero means the independent unit-normal logits give mean sigmoid shares of
one half. Before caps, H requests a product of two shares and F one share.
The mean first market requests are 25% and 50% of the parent. The passive
targets on the post-market remainder average 12.5% and 25% of the parent.
For deterministic zero logits with abundant flow, each slice leaves a quarter
of the worked amount. H still withholds half the parent for later hours.
The common deadline override removes the hourly difference only in that hour.

Diagnostic on fresh keys, pooled by arrival notional, with real caps and queues.
These are untrained policies and fixed schedules, for debugging only.

| Policy | First slice filled | First hour filled | IS (bp) | Cost (bp) |
|---|---:|---:|---:|---:|
| Initialized H | 13.43% | 41.88% | 47.419 | 43.102 |
| Initialized F | 17.67% | 71.31% | 50.421 | 46.012 |
| Fixed H shares ½, ½, ½ | 13.43% | 41.88% | 47.419 | 43.103 |
| Fixed F shares ½, ½ | 17.67% | 71.31% | 50.414 | 46.005 |
| Fixed F shares ¼, ⅙ | 13.43% | 70.52% | 48.499 | 43.737 |
| Fixed F shares both `1 − 0.5^(1/24)` | 4.02% | 39.19% | 42.818 | 37.576 |

The fixed rows retain all episodes for diagnosing the false flags in finding 4.
A first-slice match leaves most of the first-hour gap. A slower flat rule
reverses the ordering here. The initialized gap is 3.001 bp, 2.911 from costs.
It can satisfy N5 by construction of the pace alone. Neither initial policy
beat this sample's TWAP (42.156 bp). **Suspected** persistence after 10M hours.
There are only 465 policy refreshes, and selection may stop at 93. No
initialization probe establishes convergence or the sign of a trained bias.

**Smallest fix.** Before freezing, run the promised paired sensitivity with
predeclared initial biases or schedule offsets calibrated on separate paths.
Match realized market and passive fills through the first hour by deadline and
liquidity, including stochastic exploration. Give both arms the same search
budget. Compare final and selected curves and include a strong fixed pace rule.

### 6. MAJOR · The upper level has a much longer credit horizon

**Read + CPU arithmetic** · `xl/marms.py:465–470,479–522,541–588`,
M1 `config.py:169–178`, `ppo.py:34–48,55–99`, `run_mandate.py:85–96,259–264`.

Review 2's within-period discount fix works. Both executors receive
`−10⁴(cost + timing)/V_ref` per asset with settlement on the final slice.
H sums across assets and discounts within each period. Gamma is 0.9995
hourly and its twelfth root per slice. The advantage trace still uses
lambda 0.95 **per decision**. Beyond the common gamma, a residual six hours
away has weight 0.735 for H's upper level and 0.0249 for F and H's lower
level. This changes reliance on the critic while holding reward discounting
fixed. It can matter disproportionately for terminal costs.
Even the shared reward weights directives by inverse reference value and
discounts a 24-hour cost by about 1.2%, unlike pooled IS.

Each 21,504-hour batch gives each executor 2,560 sequences of 2,016 slices
and H another 128 sequences of 168 hours. Four epochs × four minibatches give
16 Adam steps per level, 7,440 per parameter block in 9,999,360 hours.
H takes 32 optimizer calls per batch versus F's 16, with separate clipping
and normalization. Each parameter gets the same number of steps. Entropy
coefficient 0, value coefficient 0.5, gradient norm cap 0.5 and PPO clip 0.2
match. The upper critic fits a portfolio sum, the others a single asset.
Policy masks use outstanding hourly quantity for H and whole remainder for F,
excluding the forced last slice. Value masks retain active windows even after
fills. Positive dust can keep policy samples alive almost to deadline.
On the initialized batch the slice masks counted 255,040 H and 254,253 F
decisions. Equal hours and parameters do not imply equal learning signals.

**Smallest fix.** Compare with a common clock for lambda (e.g. 0.95 hourly,
0.995735 per slice), and an undiscounted shortfall sensitivity. Log effective
mask mass, critic scales, clipping and steps by level. Report the extra
optimizer and test a compute-matched flat sensitivity before attributing D.

### 7. MAJOR · The planned validation decision has no validation control

**Read** · `docs/hrl-search-cycles.md:76–87`, `run_mandate.py:141–149,237–248,313–341,386–426,641–647,686–691`.

The plan branches on beating TWAP **on validation at 10M hours**. Controls run
only on development. The Markdown pairs initial with best validation, which
may be much earlier. Comparing either to development TWAP confounds paths
with policy. The plan also leaves the one-arm-only case open.

The full grid is symmetric. Each arm gets up to nine eligible scores on the
first seed (three rates × updates 93, 232, 465), then three at its chosen
rate on each other seed. Update zero never competes. Strict improvement
retains the earlier checkpoint, and a rate tie favors the smaller rate.
Failures can reduce the effective opportunities differently. Reusing the
same 64 weeks for both minima favors noisy validation winners. Seed 0 doubles
as a tuned unit. Separate development keys avoid direct validation leakage
but estimate this selected procedure on one common path sample. Repeated
cycle choice on that sample introduces adaptive optimism. The direction of
the single-cycle bias in D is unknown.

**Smallest fix.** Evaluate TWAP on those 64 validation weeks, report the final
checkpoint separately, and predeclare the seed aggregation and mixed case.
Separate rate tuning seeds from assessment seeds. Freeze a checkpoint rule
without selection inside confirmation as required by `docs/hrl-search.md:493–496`.

### 8. MAJOR · Incomplete pairs can reverse the headline and weaken the flat check

**CPU + Read** · `run_mandate.py:497–626,654–685,809–842`,
`xl/campaign.py:454–463`, `tools/hrl_ledger.py:129–152`, `xl/ledger.py:199`.

With synthetic seed differences +3 and −11 the mean was −4 bp. Marking the
second H diverged gave +3 bp and gates on one survivor. The runner did say
`complete=false`, named that seed and gave the reduced n. A missing evaluation
file raises. Thus a failed pair is visible in the full record, but consumers
of the headline alone get a selected comparison. Control failures can also
leave gates populated. F's standalone record correctly survives an H failure,
but can average a subset of F seeds and ignores `lr_eligible`. This can admit
a variant whose rate check failed. The Markdown seed table includes some
ineligible rows without marking individual rows.

A failed validation produces infinity and a one-unit SD produces NaN.
Summary JSON permits both. CPU ledger export cleans non-finites, but the
documented GPU close passes the parsed outcome to a strict JSON writer.
Even a rejected rate can therefore obstruct recording an otherwise complete
run (`docs/decisions/XL.md:908–911`).

**Smallest fix.** Withhold primary aggregates and gate decisions unless all
planned evidence passes. Label any survivor diagnostics separately. Require
all planned F seeds, an eligible rate and valid common controls for champion
ranking. Retain all failures and write strict JSON with nulls and reasons.

### 9. MAJOR · Passive fills and settlement offer model-specific shortcuts

**CPU + Read** · E:344–368,401–438,495–505, `xl/mtask.py:194–200,309–330,441–483`,
`../envs_xl/src/envs_xl/config.py:214–220,248–264`.

* Passive orders earn the spread, pay no temporary impact, and can fill in
  the submission slice. Side flow depends adversely on that slice's move.
  The agent learns the fill after deciding. A non-increasing target
  can retain queue priority across a changed touch. Even when the market leg
  exhausts participation, positive passive targets can deplete the queue.
  There is no quote price stored to check whether the order still rests there.
  At price 100 on preset m's least liquid asset, expected and realized
  volume ADV/288, depth 20% of that, half the flow on each side and zero
  prior displacement, a passive buy of 10 filled immediately at **−6.285 bp**
  cost, **−12.569 bp** at doubled costs. Doubling also doubles spread capture.
  On the fresh weeks, posting the whole remainder passively with only the
  deadline market floor cost 37.172 bp IS versus passive-first's 35.146.
  That rule did not beat the strongest control here. **Suspected** advantage
  from learning simulator queue behavior, available to either arm.
* Worst-of removes favorable **benchmark timing** on the residual. It does
  not imply that waiting is dominated. A costly earlier slice can be avoided,
  and the last ordinary fill and uncapped settlement each pay their own
  quadratic temporary term. For equal prices and same-side amounts x and r,
  the temporary term is proportional to `x² + r²`, saving `2xr` versus a single
  order. The override forces a full final request, so the agent cannot freely
  choose that split. It can affect the incoming balance. N1 permits an extra
  percentage point and offsets across parents within a tercile. A small
  affected notional can have large cost.
* There is no positivity check on the uncapped sell price. On asset 9 at
  price 100, selling a residual of 40,000 units with prior displacement
  0.016, expected slice volume 360 and base spread gives an execution price
  of **−11.174**. The account pays about 447k to sell. Cash 6M and holdings
  40,000 before settlement leave positive equity and zero gross after.
  This constructed low-liquidity state uses the specified formula.
  Its frequency under the default generator is unknown. A few such events
  could dominate D and the seed tails.

**Smallest fix.** Retain per-leg quantities, queue resets, settlement timing
and cost separately, minimum execution price and maximum residual/volume.
Require a positive-price domain check and predeclare the response to a
violation. Add paired sensitivities with passive orders disabled, queue reset
on repricing, and completion and settlement cost by deadline and size.
Retain the original endpoint and controls.

### 10. MAJOR · Source, shard and reservation identity remain incomplete

**Read** · `run_mandate.py:174–184,393–398,448–458,845–883,917–930,953–1006`,
`xl/campaign.py:78–102,215–238,287–302`, `xl/ledger.py:371–416,453–468`.

The local tree hash includes untracked filenames but omits their contents.
On a pod `SOURCE_COMMIT` is trusted. The manifest includes JAX's version
but omits backend, numerical settings, installed dependencies and fitted
normalizer digest. ELTRA is hashed and then separately reopened. A shape-valid
cache hit can supply float16 results where a miss computes float32. These are
possible differences on restart, not evidence of mixed inputs in a clean run.

The normal three-shard mapping is disjoint. Rate files publish by rename,
and final barriers have launch IDs. No uniqueness check prevents duplicate
shard writers, reused IDs or concurrent launches in the same directory.
Rate waits use existence alone and temporary pickle names are shared per
destination. The accelerator-side reservation check tests open ID and optional
scale only. Positive pod time is checked by the separate launch preflight.
The runner accepts a different seed list, and close copies the reservation's
planned seeds without checking the outcome. A shortened run can be complete
relative to its command line while omitting a reserved unit.

**Smallest fix.** Bind the plan and actual seed list, grid, effective inputs
and environment to one immutable run manifest. Hash imported files by content,
verify the loaded normalizer and encoder, and require consistent cache precision.
Lease each shard once, validate shard indices and fresh launch IDs, and check
the planned inventory again at close.

### 11. MAJOR · The parity check can certify an asset subset

**CPU + Read** · `xl/marms.py:99–111,541–552,560–582,617–644`,
`run_mandate.py:971–974`. With `slice_assets=-1`, `asymmetric(cfg,20)`
returned false. The permutation slice `[:-1]` keeps 19 assets for F and
H's lower level while H's upper level uses all 20. The default zero correctly
keeps all assets. **Smallest fix.** Validate an integer in [0,N] and require
0 or N for parity. Check the actual sequence count and minibatch divisibility.

### 12. MINOR · Several implementation choices still need a binding definition

**Read** · `docs/hrl-search.md:279–297,363–403,598–601`,
`docs/decisions/XL.md:689–727`, `xl/mtask.py:378–390,408–409,494–504,577–586`,
`run_mandate.py:267–276,587–594,610–624,730–755`.

The last order settles at its own deadline, equal weight inherits D, ADV is
in arrival currency, and validation uses pooled IS. These are reasonable.
The proposed blanket market floor for “every executor” would change
passive-first. Keep the floor specific to learned arms. Decisions count
scheduled calls even outside windows. N1 emits tercile booleans without
their margins. Fit time excludes validation and market generation, and
benchmark FLOPs are compiler estimates outside the summary.
**Smallest fix.** Ratify the choices before freeze, report tercile fractions,
active decisions and end-to-end time, and label unavailable compute measures.

## Checks that held and limits of the evidence

**Information and timing · CPU + Read.** `xl/marms.py:146–204,277–292,357–423,541–552`,
`xl/mtask.py:398–428`, `tests/test_mandate.py:395–450,469–567`.
The actual first-slice arrays on all 16 weeks had maximum absolute difference
zero for H's 1,204 hourly inputs versus F's, and H's 63 common local columns
versus F's. At later slices the same builders use each account's own history.
F holds the hourly projection through all 12 slices and repeats it in PPO.
It also gets the asset identity. H's allotment, hourly quantity and its
remaining part encode its own decisions and fills. F has no such suborder.
Both get the same scaled moves (the name `move_bp` actually means 100 times
log move), volume, spread and clipped features. The deadline hour works the
whole parent with the identical minimum market fraction. GRU counts were
141,166 H (64 per level) and 141,454 F (77 hidden), +0.204%, within 5%.
F projects 1,287 inputs together where H's local network sees 65. Equal
parameter counts do not guarantee equally useful local capacity. A flat
network with separate local and global embeddings is a useful challenger.

**Streams and causality · CPU + Read.** `xl/config.py:17–30,43–47`,
`xl/campaign.py:126–145,183–187`, `run_mandate.py:141–165,207–234,375–395`,
`xl/confirm.py:322–332`, `xl/market.py:67–94,162–209`,
`xl/backend.py:109–132`, M1 `features.py:19–41,44–80`, E:280–368,440–467.
All 297,984 generated episode keys were distinct across five 59,520-week
training pools (121, substream 2s), validation (131, 64), development
(141, substream 0, 256) and normalization (151, 64), root 20261218.
Rates and arms deliberately share a seed's pool. No reserved stream was
needed. The market pass ends the input bar before trading, slice zero uses
the prior observation, and subsequent slices see the preceding return and
volume. Changing future closes and volumes after cuts 217, 225, …, 377 on
a preset m path (key 31) left earlier CPU features bit-identical. The tests
also perturb the hour plan. No direct future input found. A1's replay
restrictions remain separate. This does not certify a replay or GPU kernel.

**Accounting · CPU + Read.** `xl/mandate.py:28–53`, `xl/mtask.py:86–93,165–201,372–397,423–502`,
E:260–262,401–438, `tests/test_mandate.py:73–233,293–389`.
The reference marks at the exogenous fundamental. Market fills are bounded
by the signed hourly remainder, passive fills by what is left. The withheld
amount is restored without reversing side. Fees enter once. Ordinary timing
uses the start fundamental, settlement the end fundamental with the adverse
arrival floor or ceiling. Settlement adds the displacement to cash pricing
and updates the next mid. The account and shortfall agree to rounding.
On the fresh initialized runs maximum absolute unit discrepancy was 0.00977
or less and maximum weekly cash reconciliation error 1.27 or less on 10M.

For constant price P and constant impact coefficient k, starting displacement
zero, permanent cost across signed legs (including settlement) is
`Pk[(Σx)² + Σx²]/2`, by expanding the carried cross-products. A later sale
can receive a credit, but net displacement at a settled boundary is fixed by
the tape. There is no arbitrary round trip or arm-specific next parent.
Splitting reduces the sum of squares. With varying fundamentals or worst-of
marks the constant-price identity no longer telescopes in currency. N5
includes this price-weighted carry and passive spread credits. Report them
separately before interpreting a cost win. The doubled condition reruns the
same deterministic checkpoints on the same keys with spread, eta, permanent
coefficient and both fees doubled (defaults zero fees). Feedback can change
actions and fills.

**Statistics · CPU + Read.** `xl/mtask.py:523–605`, `run_mandate.py:485–489,541–602,671–685`,
`docs/hrl-search.md:405–409,487–505,507–527,589–622,654–662`.
For complete development data the following arithmetic checks out.

| Quantity | Unit and computation |
|---|---|
| D and parts | Within each seed, F minus H in bp, each a ratio of sums over nonzero parents. Equal-weight seed mean and sample SD. Cost and timing sum to D. |
| MRE and stress | Maximum of 1 bp and 10% of pooled ex-fee TWAP, including removal of settlement fees. Mean doubled-cost D strictly positive. |
| N1 | Pool unfilled arrival amounts and notionals overall and by three ADV ranks formed once, asset-index ties. TWAP repeated in alignment with each seed, allowance 0.01. |
| N2 and N3 | Mean H strictly below all four controls. Mean F at most TWAP plus MRE. A failed N3 is descriptive here and invalidates confirmation. |
| N4 | Directive indices offset by seed, zero-denominator directives omitted, equal-weight upper 5% with fractional boundary mass. H at most F plus MRE. Independent sorted-tail checks with ties at 7, 112, 1,792 and 8,960 observations agreed within 1e−12. |
| N5 | Mean base cost difference at least half the mean base D. The flag alone can hold for negative D. |

**There is no interval or test in this summary.** That is appropriate for
exploration. Repeating one set for all seeds makes one control mean and one
TWAP MRE correct here. The resulting SD is conditional on those paths and
includes the specially selected first seed. It cannot supply §5.2 power.
For rehearsal and confirmation use fresh paired seed/set units, controls per
set, MRE pooled across sets and N2/N3 over unit means. Compute the one-sided
paired t statistic and lower bound `mean(D) − t[1−α,n−1] SD(D)/√n` on those
units, with a predeclared zero-variance rule. Never treat directives as
independent test units.

## Reproduction notes

From `experiments/xl`, `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' uv run pytest tests/test_mandate.py`
gave **36 passed** (JAX 0.12.1). This includes the suite's single-update
finiteness test at lines 570–584. No additional learning updates were run.
Temporary probes used no saved campaign data.

For the pace table, use `setup(SCALES["full"])`, the runner's full normalizer,
`jax.random.split(PRNGKey(31003),16)`, all-zero switches and seed 0's
initialization key (fold 4242, 0, 0 into key 0). Run deterministic policies
for 168 hours. Compute each fill fraction as one minus the notional-weighted
mean of `steps.rem_frac[:, ::24, j, :]` at j = 0 or 11.
For the gross counterexample, run the following on CPU from the same directory.
The compilation boundary matters. The episode batch is closed over by the
compiled function.

```python
import jax
import jax.numpy as j
import run_mandate as R
from xl import campaign as C, market as M, mtask as T

rc, p, b = R.setup(R.SCALES["full"])
keys = jax.random.split(jax.random.PRNGKey(31003), 16)
ep = C.market(rc, p, keys, j.zeros((16, 4)), M.Need())

@jax.jit
def probe(hour, market, passive, cap):
    pol = T.Policy(
        lambda n: (),
        lambda pc, m, k: (j.full_like(m.rem, hour), pc, None),
        lambda pc, m, k: (j.full_like(m.rem, market), j.full_like(m.rem, passive), pc, None),
        override=True,
    )
    out = jax.vmap(lambda e: T.run_episode(
        pol, e, jax.random.PRNGKey(5), b, p._replace(max_gross=cap)
    )[0])(ep)
    return (out.parents, out.steps.rem_frac[:, ::24], out.bad.sum(),
            out.gross_bound, out.max_gross)

for cap in (2., 1e6):
    for hour in (0.5, 1.):
        _, _, _, flags, peak = probe(hour, 0.5, 0.5, cap)
        print(j.where(flags)[0], peak.max())
```

## Verdict

**(a) Choosing the next cycle.** No automatic go decision from this summary.
The committed plan treats implementation defects as invalidating the numbers
(`docs/hrl-search-cycles.md:80–87`). Record the defects and retain the run.
Use it for engineering diagnostics only. A clean provenance and failure audit
can distinguish unaffected artifacts from ones needing a rerun. Reconstruct
the final-checkpoint comparison against validation TWAP before following the
branch rule. Do not select a design on survivor D or use this SD for power.

**(b) Before any freeze.** Close findings 1–4 and 8–11 with negative tests,
verify full evidence and per-leg accounting, and resolve the validation rule.
Run matched-pace and common-clock sensitivities, strengthen the flat challenger,
and check the champion on the common development set with all planned seeds.
Implement and rehearse the separate guarded runner, including the per-seed
path design, size and power checks, all invalidity gates and the bound.
The exploration runner cannot substitute for it.

**(c) Programme changes before confirmation.** By dated tightening only,
ratify the conventions in finding 12, fix the checkpoint and tuning procedure
in advance and require the strongest parity-compliant flat challenger.
The current one-MRE champion tolerance can consume the entire minimum win
(`docs/hrl-search.md:386–390`). Require the pace, trace-horizon and passive
sensitivities as attribution checks. Add explicit positive-price and gross
gates and disclose residual and passive contributions by size and deadline.
Keep the original controls, endpoint and alpha spending. A pass would support
a comparison of the frozen policies under this simulator's assumptions.
Attributing it to hierarchy requires showing that the simpler explanations
above do not account for it.
