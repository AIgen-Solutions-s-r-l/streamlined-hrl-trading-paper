# Streamlined Hierarchical Reinforcement Learning for Algorithmic Trading: revision v2

*Architecture Simplification and Empirical Validation*. Alessio Rocchi, AlphaPulse Research.

v1 is SSRN 5458097 (8 September 2025, 42 pages). It has errors. This repository produces a v2
that is scientifically coherent, verifiable and reproducible. The aim is to fix errors and report
what the evidence supports, including null and negative results, not to make the results look better.

## Layout

| Path | What it is |
|---|---|
| `v1/` | The original material, unchanged: every manuscript variant, compiled PDFs, `.bak` files, fix scripts. Never edited. |
| `manuscript/paper.tex` | The v2 source. It starts as a copy of `v1/paper_overleaf_safe.tex`, the source of the SSRN PDF. |
| `docs/review/` | The adversarial reviews. The first is `2026-12-17-revision-plan-v2.md`. |
| `docs/errata.md` | Every error found in v1 and how v2 resolves it. |
| `docs/decisions.md` | Decisions, with date and reason. Protocol amendments go here too. |

The tag `v1-ssrn-5458097` marks the import. Work happens on branch `v2`, the default branch.

## Where v1 came from

`v1/` is a copy of `papers/hrl-algorithmic-trading/manuscript` in
[research-papers](https://github.com/AIgen-Solutions-s-r-l/research-papers) at commit `6d70d33`.
That folder was in turn copied from `AlphaPulse/docs/paper` on 2026-09-08. The AlphaPulse code
and the simulator are not in this repository yet: several review items (M1, M2, M4, M5, B, G)
need them.

## Build

```sh
cd manuscript && latexmk -pdf paper.tex
```

## Revision plan

The plan is in `docs/review/2026-12-17-revision-plan-v2.md`. Each item (M1–M6, A–G) is a GitHub
issue. P0 = error or central claim without support, P1 = substantial methodological revision,
P2 = clarity, reproducibility, editing.
