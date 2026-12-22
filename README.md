# Streamlined Hierarchical Reinforcement Learning for Algorithmic Trading: revision v2

*Architecture Simplification and Empirical Validation*. Alessio Rocchi, AlphaPulse Research.

v1 is SSRN 5458097 (8 September 2025, 42 pages). It has errors. This repository produces a v2
that is scientifically coherent, verifiable and reproducible. The aim is to fix errors and report
what the evidence supports, including null and negative results, not to make the results look better.

**Status: not released.** What blocks a release is in [`docs/release-checklist.md`](docs/release-checklist.md).
Both empirical studies of v2 are negative: no learned agent beat cash on the synthetic simulator, and
17 preregistered trials of simple rules on real data found no credible edge. A later exploratory search for
an execution task on which the hierarchy beats a flat agent ended on 2026-12-22 without a candidate or a
confirmation attempt: no confirmed advantage under that budget, which is not evidence that a hierarchy
cannot help ([`docs/hrl-search-results.md`](docs/hrl-search-results.md)). No full-scale comparison of a
hierarchical and a flat agent was made on real data.

## Layout

| Path | What it is |
|---|---|
| `v1/` | The original material, unchanged: every manuscript variant, compiled PDFs, `.bak` files, fix scripts. Never edited. |
| `manuscript/paper.tex` | The v2 source. It starts as a copy of `v1/paper_overleaf_safe.tex`, the source of the SSRN PDF. |
| `docs/review/` | The adversarial reviews. The first is `2026-12-17-revision-plan-v2.md`. |
| `docs/errata.md` | Every error found in v1 and how v2 resolves it. |
| `docs/decisions.md` | Decisions, with date and reason. Protocol amendments go here too. |
| `docs/release-checklist.md` | Release gates and Definition of Done, with status and evidence. |
| `docs/ai-use-statement-draft.md` | Draft of the AI-use statement. Not approved by the author. |
| `checks/` | One script per derivation or table, with its expected output. `checks/run_all.sh` runs them. |
| `metrics/metrics.yaml` | Register of the headline numbers, audited by `checks/economics.py`. |
| `docs/hrl-search-results.md` | The HRL search as it ended; its rules and amendments are in `docs/hrl-search.md`. |
| `experiments/`, `results/` | Code, protocols' grids, ledgers and campaign records of the two v2 studies and of the HRL search. |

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
| Statistics from committed files | `checks/run_all.sh` | nothing else | 2026-12-22, working copy: outputs identical (2026-12-18, clean clone: the same, without the checks added since) |
| M1 selection and tables from the raw test outputs | header of `checks/m1_results.py` | release [`m1-campaign-2026-12-18`](https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper/releases/tag/m1-campaign-2026-12-18), 430 MB, checksums in `results/m1/m1-campaign-raw-SHA256SUMS` | 2026-12-18, clean clone: statistics identical |
| Basis audit from the Binance archive | header of `checks/basis_audit.py` | network; 259 files, checksums in `checks/basis_audit_manifest.json` | 2026-12-18, clean clone: all 259 files fetched again, same checksums, output identical except the access time |
| Tests of the experiment code | `uv run pytest` in `experiments/m1` and `experiments/data`; edge tests as in `experiments/edge/README.md` | market data for some tests | 2026-12-18, clean clone without market data: M1 64 passed; data and environments 128 passed, 26 skipped; edge 79 passed, 7 skipped |
| Real-data backtests E1, E4, E5 | `experiments/data/README.md`, then `experiments/edge/README.md` | about 4 GB (spot) and 6 GB (perpetuals) from the Binance archive; CPU | not re-run for this release |
| HRL search: counts, cycle statistics and pass conditions of its write-up, from the committed summaries and ledger | `python checks/hrl_search_results.py` (part of `checks/run_all.sh`) | nothing else | 2026-12-22 |
| HRL search: the summaries themselves, from the raw fits and evaluations | `experiments/xl/run_mandate.py --stage merge` at the run's commit (`SOURCE_COMMIT`) with its options (`config.json`), both in `results/hrl-search/runs/*/` | releases `hrl-search-mandate-sim-*` (checksums in each run's `raw-SHA256SUMS`) with the run's committed manifests; the merge accepts only the manifest's environment (GPU backend, locked dependencies, source as an archive of the commit) and needs `NSHARDS=3` and a `LAUNCH_ID`; `mandate-sim-09` also the encoder (`--xl1`) | not verified: not re-run |
| Exploratory campaign XL: the numbers of `docs/xl-results.md` | header of `checks/xl_results.py` | release `xl-2026-12-21`, 347 MB | 2026-12-21 |
| HRL search: training | plans and settings in `docs/hrl-search-cycles.md`, `experiments/xl/configs/` | RTX 4090 GPUs, 97 GPU-hours for the ten simulator cycles; `mandate-sim-09` also needs an encoder from the XL release | not re-run |
| M1 training and test evaluation | `docs/protocol-m1.md` §15 from tag `m1-protocol-frozen` | RTX 4090 GPUs, 20 seeds, three campaigns: one GPU per seed in the primary, three seeds per GPU in the two cost campaigns | not re-run |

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
| Table 6 (H1–H5), Table 7 (all methods), cost sensitivity, learning check, exposure regressions | `m1_results.py` → `.out` | `results/m1/m1-campaign-2026-12-18*/`; raw files in the release | `a171847` (tag `m1-protocol-frozen`) |
| §10.1, round-trip costs | `experiments/m1/tools/round_trip_cost.txt` | simulator of the comparison | – |
| §10.2, compute and latency | none: read from `accounting.json` and `throughput.json` | `results/m1/m1-campaign-2026-12-18*/` | `a171847` |
| §6.2, power of the controlled comparison | `m1_power.py` → `m1_power_eoa_gru.out` | `results/m1/pilot-val-eoa-gru-2026-12-17/` | `c7a3a2b` |
| §6.2, v1's power analysis | `power_units.py` → `.out` | – | – |
| Table 8, row E1 | `e1_stats.py` → `.out` | `results/edge/e1/ledger.jsonl.gz` | prereg. `1133bb2`, runner `77ebc3b` (the ledger holds the hashes from before a rebase; map in `docs/e1-results.md`) |
| Table 8, row E4; Table 9, row 1 | `e4_stats.py` → `.out` | `results/edge/e4/ledger.jsonl.gz` | prereg. `823c2dd`, runner `f7da96a` |
| Table 8, row E5; Table 9, rows 2 and 3 | `e5_stats.py` → `.out` | `results/edge/e5/ledger.jsonl.gz` | prereg. `b89bc9f`, runner `d9f1183` |
| Table 9, row 2, Sharpe ratio as first found (post hoc) | `e4_stats.py` → `.out` | `results/edge/e4/diag_markfill/ledger.jsonl.gz` | `0d3ff76`, run from a tree recorded as not clean |
| Trial thresholds SR*(K) | `e5_prereg.py` → `.out` | `results/edge/trials.json` | – |
| Table 10 (basis audit) | `basis_audit.py` → `.out` | `checks/basis_audit_manifest.json` | protocol `f5ac560`, report `0cb1772` |
| §12, counts of the HRL search | `hrl_search_results.py` → `.out` (asserts the counts in the manuscript) | `results/hrl-search/ledger.jsonl`, `results/hrl-search/runs/*/summary.json` | each run's `SOURCE_COMMIT` (the ledger row names the reservation's commit) |
| Table 11 (TCA metrics) | definitions, no numbers | – | – |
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
- **Access.** This repository and its releases are private today. Nobody outside the organization can
  run any of this until the author publishes them.

## Revision plan

The plan is in `docs/review/2026-12-17-revision-plan-v2.md`. Each item (M1–M6, A–G) is a GitHub
issue. P0 = error or central claim without support, P1 = substantial methodological revision,
P2 = clarity, reproducibility, editing.
