# Errata v1 → v2, review item E (metric consistency)

> **2026-12-21.** v1 figures that these rows leave in the paper marked "unverified" have since been removed or, where committed files allow, recomputed. The current resolution is in the rows of `docs/errata.md` dated 2026-12-21.

Page numbers refer to `v1/paper_overleaf_safe.pdf`. "Result file" is
`checks/data/alphapulse_results_20250906_133138.json`, copied verbatim from AlphaPulse commit
`7e29554d`. Numbers are from `checks/execution_units.out`.

| Item | v1 location | Problem | v2 resolution | Status |
|---|---|---|---|---|
| E | abstract; p. 24, §9.2 | "17,424 hourly observations". One run per scenario is nominally 12,192 rows; the code drops 24 rows per run, and the result file holds 11,904. The source of 17,424 is not found in the code, the result file or the paper. | Abstract and §9.2 give 11,904 with rows per run and warm-up; 17,424 is named as unverified. | fixed (origin of 17,424: unverified) |
| E | p. 24, §9.2 | Market regime distribution (34.2/31.8/19.4/8.9/5.7%) is a share of an unexplained total; the result file has no regime counts. | Marked unverified in text. | unverified |
| E | p. 28, §9.4; p. 29; p. 32 (experimental setup) | "Means across 10 Monte Carlo runs per scenario", "10 independent seeds". The script behind the result file makes one run per scenario with seed 42. | Text states one run; the 10-run claim is named as unverified; "consistency across runs" removed. | fixed (10-run claim: unverified) |
| E | p. 28, ranking table | Column "Sharpe Ratio" (0.82) is the mean of 12 total returns over their population standard deviation: not annualized, no risk-free rate, mixed horizons. It is not a Sharpe ratio. | Column renamed "Mean/Std Ratio" and defined. Values unchanged. | fixed |
| E | abstract; p. 28, second table; p. 29; conclusion | 1.67 called "Sharpe ratio" without saying it is the mean of 12 per-run values, hourly, annualized with $\sqrt{8760}$, zero risk-free rate. | Named and defined. Values unchanged. | fixed |
| E | p. 28, both tables | Ratio for Random, Buy and Hold, MA (10,50), MA (5,20) (0.14, -0.18, -0.66, -1.40) differs from the result file (-0.51, -0.59, -0.91, -1.03). Mean Sharpe for Buy and Hold, MA (10,50), MA (5,20) repeats those ratios (-0.18, -0.66, -1.40); the file has -0.31, -1.04, -3.27. | Values kept and daggered as unverified. Replacing them belongs with the rest of the table (mean returns, M5). | unverified |
| E | p. 39, eq. (77) | $(100.125-100)/100$ given as 0.125; it is 0.00125 = 0.125% = 12.5 bps (the percent sign was swallowed by a LaTeX comment). | Equation corrected. No other number in the paper derives from it. | fixed |
| E | p. 39, B.1, slippage | 0.035 is a price difference per share; "3.5 bps" did not say relative to what (3.5 bps of arrival price; 3.497 bps of market VWAP). | Units and base stated; example labelled illustrative (backtests fill at the close without costs). | fixed |
| E | p. 15, §6.3, eq. for $C_{\text{impact}}$ | $\lambda(\lvert q\rvert/V)^\gamma\sigma$ is a return fraction, added to $C_{\text{spread}}$, a currency amount. Horizon of $\sigma$ not stated. | Factor $P\lvert q\rvert$ added; $\sigma$ on the daily horizon of $V$. | fixed |
| E | p. 15, §6.3, eq. for $C_{\text{spread}}$ | Spread quoted in % but used as a currency amount per unit. | Units stated. | fixed |
| E | p. 15, §6.3, annual transaction cost estimate | Percent signs and results ($5,000, $10,000, 0.15%) were lost in the PDF (`\\%` and unescaped `$`). The rates 0.025% and 0.05% have no source. | Typesetting fixed; rates labelled as assumed. | fixed |
| E | p. 24, "Market Conditions Applied" | Volatility scaling given as 15% to 35%, while the four conditions listed in v1's own experimental design include 12% (sideways) and the line above says 12% to 35%. | 12% to 35%. "Realistic volatility clustering" is removed: realism was not assessed. | fixed |
| E | p. 28, risk-adjusted table; p. 29, "Risk-Return Trade-offs" | No drawdown in the table matches the result file (Mean Reversion: 4.2% mean and 8.9% worst in v1, 1.8% mean in the file), and three Sharpe consistency values do not either. v2 had kept them unmarked. The file's field `worst_drawdown` is below the mean for every strategy, so it is not a worst case. | All marked unverified. The file's values are given in the text and printed by `checks/execution_units.py`, which asserts the mismatch. | unverified |
