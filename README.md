# Streamlined Hierarchical Reinforcement Learning for Algorithmic Trading: revision v2

*Architecture Simplification and Empirical Validation*. Alessio Rocchi, AlphaPulse Research.

v1 is SSRN 5458097 (8 September 2025, 42 pages). It has errors. This repository produces a v2
that is scientifically coherent, verifiable and reproducible. The aim is to fix errors and report
what the evidence supports, including null and negative results, not to make the results look better.

**Status.** The state of the release, and what was checked for it, is in [`docs/release-checklist.md`](docs/release-checklist.md).
The author read and approved the paper and the errata on 2026-12-29 ([`docs/decisions.md`](docs/decisions.md)).
The repository, <https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper>, is public, and so are its releases.
Not everything in it is free to reuse: see [Licences](#licences).
The first two empirical studies of v2 are negative: no learned agent beat cash on the synthetic simulator, and
17 preregistered trials of simple rules on real data found no credible edge. A later exploratory search for
an execution task on which the hierarchy beats a flat agent ended on 2026-12-22 without a candidate or a
confirmation attempt: no confirmed advantage under that budget, which is not evidence that a hierarchy
cannot help ([`docs/hrl-search-results.md`](docs/hrl-search-results.md)). A new preregistered study of the same
question stopped at its futility check on 2026-12-25: it is uninformative and says nothing on which agent executes
better ([`docs/exec-study-results.md`](docs/exec-study-results.md)). No full-scale comparison of a
hierarchical and a flat agent was made on real data.

## Layout

| Path | What it is |
|---|---|
| `v1/` | The original material, unchanged: every manuscript variant, compiled PDFs, `.bak` files, fix scripts. Never edited. |
| `manuscript/paper.tex` | The v2 source. It starts as a copy of `v1/paper_overleaf_safe.tex`, the source of the SSRN PDF. |
| `docs/review/` | The adversarial reviews. The first is `2026-12-17-revision-plan-v2.md`. |
| [Independent review of v2](docs/review/2026-12-24-hrl-v2/) | Italian review of `cbda581`, with [reproduction scripts](docs/review/2026-12-24-hrl-v2/verifica/LEGGIMI.md), exploratory diagnostics and a [prompt for ORACLE](docs/review/2026-12-24-hrl-v2/PROMPT-ORACLE.md). |
| `docs/errata.md` | Every error found in v1 and how v2 resolves it. |
| `docs/decisions.md` | Decisions, with date and reason. Protocol amendments go here too. |
| `docs/release-checklist.md` | Release gates and Definition of Done, with status and evidence. |
| `docs/ai-use-statement-draft.md` | Record behind the paper's AI-use statement, and its text. |
| `docs/arxiv-submission.md` | Requirements of arXiv and SSRN, and the author's steps at upload. |
| `docs/arxiv-endorsement-request.md` | How to ask for an arXiv endorsement, and a message to a possible endorser. |
| `docs/public-release-*.md` | What was checked before the repository was opened, and the author's decisions. |
| `LICENSE`, `LICENSES/`, `NOTICE` | Licence texts, rights holder, sources and credits. The map of files to licences is [below](#licences). |
| `checks/` | One script per derivation or table, with its expected output. `checks/run_all.sh` runs them. |
| `metrics/metrics.yaml` | Register of the headline numbers, audited by `checks/economics.py`. |
| `docs/hrl-search-results.md` | The HRL search as it ended; its rules and amendments are in `docs/hrl-search.md`. |
| `docs/exec-study-results.md` | The execution study as it stopped, for futility; its frozen protocol is `docs/exec-study-protocol.md`. |
| `docs/v1-baseline-supplement.md` | The lists of Section 9.6 of the paper (v1 baseline study) before it was shortened. |
| `experiments/`, `results/` | Code, protocols' grids, ledgers and campaign records of the two first v2 studies, of the HRL search and of the execution study. |

The tag `v1-ssrn-5458097` marks the import. Work happens on branch `v2`, the default branch.

## Where v1 came from

`v1/` is a copy of `papers/hrl-algorithmic-trading/manuscript` in
[research-papers](https://github.com/AIgen-Solutions-s-r-l/research-papers) at commit `6d70d33`.
That folder was in turn copied from `AlphaPulse/docs/paper` on 2026-09-08. AlphaPulse is a private
repository. This one holds verbatim copies of the three files that v1's results need most, all at
commit `7e29554d`: the simulator and the result file (`checks/data/`) and the baseline strategies
(`experiments/m1/reference/`).

## Build

```sh
cd manuscript && latexmk -pdf paper.tex
```

Built with TeX Live 2025 (pdfTeX 1.40.28, latexmk 4.87): exit 0, no undefined reference, no overfull
box. It needs TikZ (`texlive-pictures`). Without `lm` or `cm-super`, TeX uses bitmap fonts; install
one of them for the released PDF.

## Reproduce

One command re-runs every check that needs only committed files and compares each output with the
committed one (about a minute on CPU; needs `git` and [`uv`](https://docs.astral.sh/uv/)):

```sh
checks/run_all.sh
```

It trains nothing and backtests nothing. The steps below go further back towards the raw data.

| Step | Command | Needs | Last run |
|---|---|---|---|
| Statistics from committed files | `checks/run_all.sh` | nothing else | 2026-12-26, working copy: passes. Numbers are compared within 1e-9 relative or 1e-12 absolute and everything else exactly (`checks/compare_outputs.py`), so rounding residuals on another CPU do not fail the run; `--strict` compares byte for byte |
| ELTRA by scenario (post hoc) | header of `checks/m1_eltra_by_scenario.py` | the primary archive of the release `m1-campaign-2026-12-18`, 139 MB; CPU, under a minute | 2026-12-24 |
| M1 selection and tables from the raw test outputs | header of `checks/m1_results.py` | release [`m1-campaign-2026-12-18`](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/releases/tag/m1-campaign-2026-12-18), 430 MB, checksums in `results/m1/m1-campaign-raw-SHA256SUMS` | 2026-12-18, clean clone: statistics identical |
| M1, the replications of amendment A9 from the raw episodes | header of `checks/m1_replica_a9_raw.py` | releases `m1-campaign-2026-12-18` and [`m1-replica-a9-2026-12-25`](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/releases/tag/m1-replica-a9-2026-12-25), 430 MB each, checksums in `results/m1/m1-campaign-raw-SHA256SUMS` and `results/m1/m1-replica-a9-raw-SHA256SUMS`; CPU, a few minutes | 2026-12-25 |
| Basis audit from the Binance archive | header of `checks/basis_audit.py` | network; 259 files, checksums in `checks/basis_audit_manifest.json` | 2026-12-18, clean clone: all 259 files fetched again, same checksums, output identical except the access time |
| Tests of the experiment code | `uv run pytest` in `experiments/m1` and `experiments/data`; edge tests as in `experiments/edge/README.md` | market data for some tests | 2026-12-18, clean clone without market data: M1 64 passed; data and environments 128 passed, 26 skipped; edge 79 passed, 7 skipped |
| Real-data backtests E1, E4, E5 | `experiments/data/README.md`, then `experiments/edge/README.md` | about 4 GB (spot) and 6 GB (perpetuals) from the Binance archive; CPU | not re-run for this release |
| HRL search: counts, cycle statistics and pass conditions of its write-up, from the committed summaries and ledger | `python checks/hrl_search_results.py` (part of `checks/run_all.sh`) | nothing else | 2026-12-22 |
| HRL search: the summaries themselves, from the raw fits and evaluations | `experiments/xl/run_mandate.py --stage merge` at the run's commit (`SOURCE_COMMIT`) with its options (`config.json`), both in `results/hrl-search/runs/*/` | releases `hrl-search-mandate-sim-*` (checksums in each run's `raw-SHA256SUMS`) with the run's committed manifests; the merge accepts only the manifest's environment (GPU backend, locked dependencies, source as an archive of the commit) and needs `NSHARDS=3` and a `LAUNCH_ID`; `mandate-sim-09` also the encoder (`--xl1`) | not verified: not re-run |
| Execution study: selection, analysis and report from the raw fits | `experiments/xl/run_exec.py`, commands in `docs/exec-study-runbook.md` | release [`exec-study-2026-12-25`](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/releases/tag/exec-study-2026-12-25), 172 MB. The futility check and the verdict need only committed files (`checks/run_all.sh`) | not re-run from the raw files |
| Exploratory campaign XL: the numbers of `docs/xl-results.md` | header of `checks/xl_results.py` | release `xl-2026-12-21`, 347 MB | 2026-12-21 |
| HRL search: training | plans and settings in `docs/hrl-search-cycles.md`, `experiments/xl/configs/` | RTX 4090 GPUs, 97 GPU-hours for the ten simulator cycles; `mandate-sim-09` also needs an encoder from the XL release | not re-run |
| M1 training and test evaluation | `docs/protocol-m1.md` §15 from tag `m1-protocol-frozen` | RTX 4090 GPUs, 20 seeds, three campaigns: one GPU per seed in the primary, three seeds per GPU in the two cost campaigns | not re-run with the same bars; replicated on consistent bars on 2026-12-24 and 25 (amendments A9 and A10, `49dc927`, one GPU per seed) |

### From tables to artifacts

Table numbers are those of the PDF built from this commit. "Commit" is the commit of the code that
produced the numbers; a script in `checks/` is at the current commit.

| In the paper | Script and output (`checks/`) | Data | Commit |
|---|---|---|---|
| Table 1 (related work) | none: `docs/bibliography-check.md` | abstracts of the cited works | – |
| Table in §6.3 (returns per horizon) | `economics.py` → `.out` | `checks/data/alphapulse_results_20250906_133138.json` | AlphaPulse `7e29554d` |
| Table 2 (baseline ranking), Table 4 (by market condition) | `economics.py` → `.out` | same | AlphaPulse `7e29554d` |
| Table 3 (Sharpe, drawdown) | `execution_units.py` → `.out` (asserts every cell in the manuscript) | same | AlphaPulse `7e29554d` |
| Table in §8.2.3 (latency bounds); counts of §8.2 | `complexity.py` → `.out` (counts; the bounds are the decision intervals) | – | – |
| Table 5 (regime parameters), matrix $P$ | `regime_generator.py` → `.out` | transcribed from `checks/data/alphapulse_market_simulator_7e29554d.py` | AlphaPulse `7e29554d` |
| Table 6 (theory and what M1 ran); parameters, training cost per step and GAE weights in §10 | `m1_systems.py` → `.out` (code lines, one simulated episode per architecture) | `experiments/m1/`, `accounting.json` | `a171847` |
| Table 7 (H1–H5), Table 8 (all methods), cost sensitivity, learning check, exposure regressions | `m1_results.py` → `.out` | `results/m1/m1-campaign-2026-12-18*/`; raw files in the release | `a171847` (tag `m1-protocol-frozen`) |
| Table 9 (accounting), §10.2, the flat agent's two modes and H1 with a seed left out (post hoc) | `m1_exposure_modes.py` → `.out` | `results/m1/m1-campaign-2026-12-18/per_seed.json` | `a171847` |
| Table 10 (ELTRA by scenario, post hoc) | `m1_eltra_by_scenario.py` → `.out` | primary archive of the release `m1-campaign-2026-12-18` | `a171847` |
| Table 11 and §10.5 (replication on consistent bars, sensitivity analysis) | `m1_replica_a9.py` → `.out` (asserts the rows of the table in the manuscript); criteria from the single episodes, integrity check and ELTRA: `m1_replica_a9_raw.py` → `.out` | `results/m1/m1-campaign-2026-12-18*/`, `results/m1/replica-a9-*/`; raw files in two releases | `49dc927` (replicas), `a171847` (originals) |
| §10.2 and §10.4, what the regime predicts (post hoc) | `m1_regimes.py` → `.out` | parameters in `experiments/m1/m1/config.py` | `a171847` |
| §10.4, bars with the open outside the range; §10.1, next open against the close | `m1_bars.py` → `.out` | simulator of the comparison | `a171847` |
| §10.1, round-trip costs | `experiments/m1/tools/round_trip_cost.txt` | simulator of the comparison | – |
| §10.2, compute and latency | none: read from `accounting.json` and `throughput.json` | `results/m1/m1-campaign-2026-12-18*/` | `a171847` |
| §6.2, power of the controlled comparison | `m1_power.py` → `m1_power_eoa_gru.out` | `results/m1/pilot-val-eoa-gru-2026-12-17/` | `c7a3a2b` |
| §6.2, v1's power analysis | `power_units.py` → `.out` | – | – |
| Table 12, row E1 | `e1_stats.py` → `.out` | `results/edge/e1/ledger.jsonl.gz` | prereg. `1133bb2`, runner `77ebc3b` (the ledger holds the hashes from before a rebase; map in `docs/e1-results.md`) |
| Table 12, row E4; Table 13, row 1 | `e4_stats.py` → `.out` | `results/edge/e4/ledger.jsonl.gz` | prereg. `823c2dd`, runner `f7da96a` |
| Table 12, row E5; Table 13, rows 2 and 3 | `e5_stats.py` → `.out` | `results/edge/e5/ledger.jsonl.gz` | prereg. `b89bc9f`, runner `d9f1183` |
| Tables 12 and 13, monthly Sharpe ratios; §11.3, sensitivity to time scale, restarts and benchmark (post hoc) | `edge_sharpe_sensitivity.py` → `.out` | the four ledgers of `results/edge/` | – |
| Table 13, row 2, Sharpe ratio as first found (post hoc) | `e4_stats.py` → `.out` | `results/edge/e4/diag_markfill/ledger.jsonl.gz` | `0d3ff76`, run from a tree recorded as not clean |
| Trial thresholds SR*(K) | `e5_prereg.py` → `.out` | `results/edge/trials.json` | – |
| Table 14 (basis audit) | `basis_audit.py` → `.out` | `checks/basis_audit_manifest.json` | protocol `f5ac560`, report `0cb1772` |
| §12, counts of the HRL search and the two pairs of cycles | `hrl_search_results.py` → `.out` (asserts the counts in the manuscript) | `results/hrl-search/ledger.jsonl`, `results/hrl-search/runs/*/summary.json` | each run's `SOURCE_COMMIT` (the ledger row names the reservation's commit) |
| Table 15 and §13 (execution study) | `exec_paper.py` → `.out` (asserts every number of the section); verdict recomputed by `exec_results.py` → `.out` | `results/exec-study/`, `experiments/xl/tools/exec_sizing.json` | code digest in `results/exec-study/freeze.json`; E1a ran at `c5dfa52` (its `SOURCE_COMMIT`) |
| Table 16 (TCA metrics) | definitions, no numbers | – | – |
| Appendix A examples | `var_cvar_example.py` → `.out` | – | – |
| Appendix B example | `execution_units.py` → `.out` | – | – |
| Appendix C, table and schedules | `almgren_chriss.py` → `.out` | – | – |
| §9.3, theory (counterexamples, counts) | `m6_theory.py` → `.out`; register in `docs/claims.md` | – | – |
| §9, scope of the v1 study (three price paths) | `leakage_audit.py` → `.out` | `checks/data/` | AlphaPulse `7e29554d` |
| §9.2, regime shares of the v1 runs | `v1_regime_shares.py` → `.out` | `checks/data/` | AlphaPulse `7e29554d` |
| §11.4, the two carry variants rejected without a backtest | `carry_variants.py` → `.out` | `checks/e5_stats.out`; one external input (staking yield) | – |
| Figures 1 and 2 | diagrams, TikZ in `manuscript/paper.tex` | – | – |

The headline numbers are also in `metrics/metrics.yaml`. `checks/economics.py` fails if one of them
is missing from its source or from the manuscript. Not every number in the text is in the register.

### Environments

| What | Environment |
|---|---|
| Checks | Python 3.13, NumPy 2.5.5, SciPy 1.18.1, pandas 2.3.3, PyYAML 6.0.5, PyTorch 2.16.0 (pinned in `checks/run_all.sh`) |
| E5 checks, E1/E4/E5 runs, basis audit | `experiments/data/uv.lock`, Python 3.12, JAX 0.12.1 on CPU. SciPy is added with `--with scipy` and is not in the lock; 1.18.1 was used for the checks |
| M1 campaigns | `experiments/m1/uv.lock`, Python 3.11.10, JAX 0.10.2, RTX 4090, image `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` (`results/m1/*/config.json`, `tools/runpod_run.py`) |

### What cannot be reproduced, and why

- **The v1 baseline runs.** The script that ran them and the rest of AlphaPulse are private. The
  simulator, the strategies and the result file are here, so the prices and the tables can be
  recomputed, but the runs have not been repeated. Their trade counts were not stored, so no net
  return can be given.
- **v1 figures with no artifact at all.** They were removed from the paper on 2026-12-21 (regime
  detection accuracy, adverse selection, the crash table, VaR validation, crypto spreads and impact
  parameters, compliance and infrastructure costs, adaptation frequency, worst drawdowns, 17,424
  data points, v1's seed list and runtime). The errata list each with its v1 page.
- **The M1 campaigns bit by bit.** Training runs on a GPU, and whether a second run gives the same
  weights was not tested. The stored raw outputs reproduce every statistic. Decision latencies depend
  on the machine and were measured once per campaign.
- **The HRL search's training runs bit by bit.** They are GPU runs. The record shows that they differ:
  the flat agent's tuning fits in cycles 02 and 03 have the same configuration and seed and ended at different
  validation values (`docs/hrl-search-cycles.md`). The raw outputs are in the releases. The shares of parents by liquidity and the tail measure pool parents that
  only the raw outputs hold, so the check reads them from the summaries. A few numbers of the write-up come
  from other records, which it names (the replay cost bound, XL's fit counts).
- **Some commits named in the search's ledger.** Rows of four CPU cycles name commits from before a rebase:
  `mandate-build` (pull request #51), `mandate-review3` (six rows, runs repeated at the rebased commit),
  `mandate-real-build` (map in `docs/decisions/XL.md`) and `mandate-prereq-08-09` (`docs/hrl-search-cycles.md`).
- **Discarded outputs of failed M1 jobs.** The ELTRA encoders of cost 0.5x seeds 15–17, if they were
  written, are lost. The logs are kept (protocol amendment A8).
- **The real-data panel, if Binance changes its archive.** Market data are not redistributed here. The
  SHA-256 of every source file is committed, so a change would be detected, not repaired.
- **The staking yield of 2.98% a year** behind one of the two rejected carry variants (§11.4) is an
  external figure quoted by a model's review and is not checked here; `checks/carry_variants.py`
  checks only the arithmetic. The oracle bound of +0.078 pp that a review derived is no longer
  cited (`docs/decisions/M1.md`).
- **What stays private.** This repository and its releases are public. AlphaPulse and `research-papers` are private: links to
  them, and commits cited from them (`7e29554d`, `548d622c`, `6d70d33`), cannot be opened from outside.

## Licences

Decided by the author on 2026-12-22, and on 2026-12-29 for the execution study and the two releases of 2026-12-25
(`docs/decisions.md`). **Rights holder for the code and the results: AIgen Solutions
S.r.l.** The author remains the author of the paper. Sources, credits and terms are in [`NOTICE`](NOTICE).

| Label | What it means |
|---|---|
| Apache-2.0 | Reuse, commercial use included. Whoever passes it on includes the licence and `NOTICE` and marks changed files: [`LICENSE`](LICENSE) |
| CC BY 4.0 | Reuse, commercial use included, with credit, a link to the licence and a note of changes: [text](LICENSES/CC-BY-4.0.txt) |
| CC BY-NC-SA 4.0, Binance Vision | Credit to "Binance Vision", **non-commercial use only**, and the same licence on any adaptation you share: [text](LICENSES/CC-BY-NC-SA-4.0.txt). The archive's own terms apply too. The `BINANCE-NOTICE.md` in the folder gives the credit |
| Source named | Material of others, unmodified. We name the source and claim nothing |
| No licence | All rights reserved. You may read it, and fork it on GitHub under GitHub's terms |

**How to read the map.** A folder's row covers everything in it. When several rows match a file, **the last one counts**. `*`
stands for any characters except `/`, and `**/` for any folders or none. A path that no row matches has no licence.
The map was checked on the current files. An older version of a file follows the row of its path, with one exception: anything computed from Binance data
is under the Binance row's conditions in every version, whatever its path.

| Path | Licence | What it is, or why |
|---|---|---|
| `.gitignore`, `NOTICE`, `tools/` | Apache-2.0 | Launch tools; the notice that goes with the code |
| `LICENSE`, `LICENSES/` | Source named | Licence texts of the Apache Software Foundation and of Creative Commons |
| `README.md`, `CLAUDE.md`, `docs/` | No licence | Documents, the reviews written by models included. Figures from Binance data that they repeat stay under the Binance row's conditions (`docs/BINANCE-NOTICE.md`) |
| `manuscript/` | No licence | The paper. For arXiv the author has chosen its non-exclusive distribution licence. The tables and figures from Binance data that it repeats stay under the Binance row's conditions |
| `v1/` | No licence | Texts and PDFs of the first version |
| `v1/tools/*.py` | Apache-2.0 | Conversion scripts, from AlphaPulse (same rights holder) |
| `checks/` | Apache-2.0 | Scripts, and the AlphaPulse simulator in `checks/data/` (same rights holder) |
| `checks/*.out`, `checks/data/alphapulse_results_20250906_133138.json` | CC BY 4.0 | Outputs from simulated data or stated assumptions; AlphaPulse's result file of the v1 baselines, simulated (same rights holder) |
| `checks/basis_audit.out`, `checks/basis_audit_manifest.json`, `checks/carry_variants.out`, `checks/e1_stats.out`, `checks/e4_stats.out`, `checks/e5_stats.out`, `checks/edge_sharpe_sensitivity.out` | CC BY-NC-SA 4.0, Binance Vision | Statistics, and a list of source files |
| `checks/e5_prereg.out`, `checks/hrl_search_results.out`, `checks/xl_results.out` | CC BY-NC-SA 4.0, Binance Vision | Mixed with thresholds, Treasury rates or simulated results: the stricter label covers the file |
| `metrics/` | CC BY-NC-SA 4.0, Binance Vision | Mixed register of headline numbers: the stricter label covers the file |
| `experiments/` | Apache-2.0 | Code, tests, settings and lock files. Includes the AlphaPulse strategies in `experiments/m1/reference/` and the ports `experiments/m1/m1/simulator.py`, `experiments/m1/m1/baselines.py` and `experiments/envs_xl/src/envs_xl/config.py` (same rights holder) |
| `experiments/**/*.md` | No licence | Documents |
| `experiments/envs_xl/bench/results/`, `experiments/m1/tools/*.txt`, `experiments/xl/tools/*.txt`, `experiments/xl/tools/*.json`, `experiments/xl/xl/*.json`, `experiments/xl/runs/` | CC BY 4.0 | Timings, sizing and calibration from the simulators |
| `experiments/xl/runs/README.md` | No licence | Document |
| `experiments/xl/runs/real-smoke-2026-12-21/`, `experiments/xl/runs/smoke-2026-12-17/xl3/` | CC BY-NC-SA 4.0, Binance Vision | Smoke tests on the replay of historical data (the second beside simulated runs) |
| `experiments/data/build_report.json`, `experiments/data/build_report_perp.json`, `experiments/data/gap_audit.json`, `experiments/data/manifest.json`, `experiments/data/manifest_perp.json`, `experiments/data/perp_universe.json`, `experiments/data/universe.json` | CC BY-NC-SA 4.0, Binance Vision | Lists of files and contracts, counts. Uncertain (the terms do not mention lists): stricter label |
| `experiments/data/riskfree/` | Source named | Daily Treasury Bill Rates, U.S. Department of the Treasury, and their list |
| `experiments/edge/grid_e4.json`, `experiments/edge/grid_e5.json` | CC BY-NC-SA 4.0, Binance Vision | Settings that quote a few figures from the data. Uncertain: stricter label |
| `experiments/envs_carry/bench_cpu.json`, `experiments/envs_real/bench_cpu.json` | CC BY-NC-SA 4.0, Binance Vision | Timings measured on the Binance panel. Uncertain: stricter label |
| `results/.gitignore` | Apache-2.0 | |
| `results/m1/`, `results/xl/`, `results/hrl-search/` | CC BY 4.0 | Simulated results, configurations, logs, trained policies of the pilots |
| `results/exec-study/` | CC BY 4.0 | Execution study: simulated results with their generated report, configurations, logs. The policies trained in it are in the release `exec-study-2026-12-25`, same licence |
| `results/m1/CAMPAIGN-2026-12-18.md`, `results/m1/**/PROVENANCE.md`, `results/m1/**/README.md` | No licence | Documents |
| `results/edge/` | CC BY-NC-SA 4.0, Binance Vision | The four ledgers of E1, E4 and E5, run records, logs, trial index |
| `results/hrl-search/cpu-real-*/` | CC BY-NC-SA 4.0, Binance Vision | Controls, smoke tests and timings on the replay of historical data |
| `results/hrl-search/ledger.jsonl` | CC BY-NC-SA 4.0, Binance Vision | Mixed: rows on the replay beside simulated runs. The stricter label covers the file |
| `results/xl/xl3c-2026-12-21/` | CC BY-NC-SA 4.0, Binance Vision | XL-3 (c), policies replayed on historical data |
| `results/xl/xl3c-2026-12-21/README.md` | No licence | Document |
| `**/BINANCE-NOTICE.md` | CC BY-NC-SA 4.0, Binance Vision | The notices travel with the results they credit |

- **Releases.** The files attached to the fourteen data releases (`m1-campaign-2026-12-18`, `m1-replica-a9-2026-12-25`,
  `xl-2026-12-21`, `exec-study-2026-12-25` and the ten `hrl-search-mandate-sim-*`) hold simulated results and policies trained on them: CC BY 4.0.
- **Scripts that quote results.** `checks/carry_variants.py` and `checks/e5_prereg.py` quote a few published figures
  computed from Binance data. Apache-2.0 covers the script. The figures are excluded from it and stay under the Binance row's conditions (`checks/BINANCE-NOTICE.md`).
- **Running the code on Binance data** makes new results that Binance's terms govern, whatever the licence of the code.

## Revision plan

The plan is in `docs/review/2026-12-17-revision-plan-v2.md` and was written by the author. Each item (M1–M6, A–G) is a GitHub
issue. P0 = error or central claim without support, P1 = substantial methodological revision,
P2 = clarity, reproducibility, editing.
