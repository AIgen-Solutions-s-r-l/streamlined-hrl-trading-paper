# Errata v1 → v2, review item F (editing)

> **2026-12-21.** v1 figures that these rows leave in the paper marked "unverified" have since been removed or, where committed files allow, recomputed. The current resolution is in the rows of `docs/errata.md` dated 2026-12-21.

Page numbers refer to `v1/paper_overleaf_safe.pdf`. Lost symbols are restored from `v1/paper.md`, the
text before the conversion to LaTeX.

| Item | v1 location | Problem | v2 resolution | Status |
|---|---|---|---|---|
| F | whole source | `latexmk -pdf` exited with 12 and 95 errors, left by the markdown-to-LaTeX conversion: 2 equations never closed, 9 stray or misplaced `\end{equation}`, 3 `\1` fragments, `\sigma` and `\alpha` outside math, unescaped `$` before amounts, `\&` as an alignment mark, `_` outside math. | All causes fixed; exit 0, 0 errors, no undefined reference. No number or claim changes. | fixed |
| F | p. 15 (power analysis) | `\\%` starts a LaTeX comment, so the rest of each line was missing from the PDF ("annually with statistical confidence, we require", "of required statistical power"). | Escaped; the passage was then rewritten under item M4. | fixed |
| F | p. 9, eq. for $\pi_{EOA}$; pp. 26–27; pp. 37–40, App. A–B | `\_` inside math printed an underscore instead of a subscript ($a\_{EOA}$, $\tau\_{\max}$, $q\_k$). | Subscripts restored. | fixed |
| F | p. 18 (power, bandwidth); p. 33 (test scenarios); p. 40, App. B.2 | Lost symbols: ×, ≈, Σ, Δ and −. | Restored on the lines edited here. The others are restored in the row on lost characters below. | fixed |
| F | pp. 6–7 (two Mermaid diagrams) | Printed as source code. | Redrawn as vector figures (TikZ) with the same components and arrows; captions and references added. | fixed |
| F | p. 18 (crash scenarios), p. 28 (three tables), p. 40 (TCA metrics) | Five tables printed as `\|`-separated text. | LaTeX tables with captions and references. `checks/economics.py` compares the ranking table in its new form. Values unchanged. | fixed |
| F | pp. 21, 32, 37, 39, 40 (`##` headings); all `*` lists | Markdown headings and lists printed as text. | Numbered (sub)sections, a real appendix, and nested lists. The validation techniques, metrics and computational items had been cut off from the backtesting list they belong to; they are back under it. | fixed |
| F | throughout | Section and appendix numbers typed by hand ("Section 5.3", "A.4"), several wrong after the renumbering. | `\ref` to labels. Citation numbers `[n]` are still typed by hand; they match the list. | fixed in part |
| F | throughout | Lost characters: "regime n" (classification), "asset nce" (class), "MeanVariance", "RockafellarUryasev", "OptionCritic", "z-score threshold 2.0" (±2.0), "2-5 quoted spreads" (2–5×), braces around sets, en-dashes in ranges, minus signs. The indicator function printed as another symbol because the font has no double-struck 1. | Restored from `v1/paper.md`; the indicator is written $\mathbb{I}$. | fixed |
| F | throughout | Lines past the right margin (25 overfull boxes before this pass). | None left: long paths break, three equations are split, tables resized. | fixed |
| F | p. 12, §5.2; pp. 38–40, appendices | Leftovers of the earlier three-level architecture: "EMA", "L1 risk layer", "L2/L3 agents", "L3 reward". | Replaced by the agents that have those roles in the two-level design (SPA, EOA). | fixed |
| F | throughout §§3–5 and §9 | Unsupported wording: "comprehensive", "sophisticated", "true hierarchical control", "eliminating the need for", "to validate the proposed ... system". | Removed, or restated as a design aim that was not measured. The section of v1's runs is titled as a baseline study. No number changes. | claim withdrawn |
| F | p. 11, risk safeguards | Claim about resilience through knowledge sharing supported by a bare DOI, missing from the reference list. | The DOI is Fatemi and Hu (2024), a stock-prediction framework (title, authors and pages checked on Crossref). It is now in the list, and the text says that it is not evidence for the claim. | fixed |
| F (with M6) | none: not in v1. v2 §"Approximation Capacity" | "Hypothesis H1" named both M6's approximation hypothesis and the first hypothesis of the controlled comparison. | The former is now "approximation hypothesis". | fixed |
| F (with M1, B) | none: not in v1. v2 abstract, §§10.4, 11, 12 | Reviews written by language models were called "external" or "independent" reviews, which reads as human referees. The abstract gave the simulator's missing edge without saying that the bound behind it is unverified. | Each review names its model at first mention; the abstract states the caveat. | fixed |
| F (with M5) | p. 30, "Technical Analysis Limitations" (v2 wording) | "The two moving average rules had the lowest mean returns": Buy and Hold is second lowest (Table 3). | MA (5,20) lowest, MA (10,50) third lowest. | fixed |
