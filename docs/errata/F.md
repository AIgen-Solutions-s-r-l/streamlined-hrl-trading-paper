# Errata v1 → v2, review item F (editing)

Page numbers refer to `v1/paper_overleaf_safe.pdf`. Lost symbols are restored from `v1/paper.md`, the
text before the conversion to LaTeX.

| Item | v1 location | Problem | v2 resolution | Status |
|---|---|---|---|---|
| F | whole source | `latexmk -pdf` exited with 12 and 95 errors, left by the markdown-to-LaTeX conversion: 2 equations never closed, 9 stray or misplaced `\end{equation}`, 3 `\1` fragments, `\sigma` and `\alpha` outside math, unescaped `$` before amounts, `\&` as an alignment mark, `_` outside math. | All causes fixed; exit 0, 0 errors, no undefined reference. No number or claim changes. | fixed |
| F | p. 15 (power analysis) | `\\%` starts a LaTeX comment, so the rest of each line was missing from the PDF ("annually with statistical confidence, we require", "of required statistical power"). | Escaped; the passage was then rewritten under item M4. | fixed |
| F | p. 9, eq. for $\pi_{EOA}$; pp. 26–27; pp. 37–40, App. A–B | `\_` inside math printed an underscore instead of a subscript ($a\_{EOA}$, $\tau\_{\max}$, $q\_k$). | Subscripts restored. | fixed |
| F | p. 18 (power, bandwidth); p. 33 (test scenarios); p. 40, App. B.2 | Lost symbols: ×, ≈, Σ, Δ and −. | Restored on the lines edited here. Others remain (see the pull request, issue #12). | fixed in part |
| F | from p. 6 (two Mermaid diagrams), tables on pp. 18, 28 and 40, `##` headings (pp. 21, 32, 37, 39, 40), `*` lists | Raw markup printed as text. It causes no LaTeX error. | Not changed. | open |
