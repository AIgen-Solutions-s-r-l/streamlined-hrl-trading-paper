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

## 2026-12-17: E, result file copied into `checks/data/`

The experiment figures of item E can only be traced to
`comprehensive_validation_results_20250906_133138.json` in AlphaPulse (commit `7e29554d`; the file was
later deleted from `main`). A verbatim copy is kept in `checks/data/`, so that the check runs without
access to that repository's history. No experiment was rerun.

## 2026-12-17: E, report 11,904 observations and keep unmatched Sharpe values

11,904 replaces 17,424 because it is the count the result file supports. Sharpe values that differ
from the file are daggered, not replaced: they sit in table rows whose other columns are item M5's
to rebuild, and replacing one column would give rows that mix two sources.
