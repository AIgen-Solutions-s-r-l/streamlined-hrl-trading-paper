# Errata v1 → v2: item A

| Item | v1 location | Problem | v2 resolution | Status |
|---|---|---|---|---|
| A | pp. 35–37, references [23], [25]–[30] | Real titles with wrong authors in all seven, and wrong venue, year, volume or title in most. | Metadata replaced from Crossref/arXiv (`docs/bibliography-check.md`). | fixed |
| A | p. 36, reference [24] (Han, Liu & Chen, J. Financial Data Science) | No record found; page range overlaps another article of the same issue. | Removed; the sentence is replaced by verified work (EarnHFT; Han et al., arXiv:2301.10724). | fixed |
| A | pp. 35–37, references [14]–[16], [18]–[22] | Lost accents and en-dashes, garbled page ranges. | Restored. End page of [20] (471) not confirmed. | fixed; [20] end page unverified |
| A | pp. 2–3, §2 (LLMs, gradient boosting, HRL) | [2] cited for LLMs, [3] for XGBoost/regimes, [4] (Deng et al.) for hierarchical RL; none supports the sentence. | Sentences rewritten to what the sources report. | fixed |
| A | p. 3, §2 (multi-agent, risk-aware RL) | Performance claims with no reference or beyond the cited work. | Removed or restricted to the cited results. | claim withdrawn |
| A | p. 4, §2 (Recent Integrated Systems) | [9]–[12] cited for improved exploration and learning stability. | Restated per reference. | fixed |
| A | p. 2, introduction | Tactical level and LSTM/LLM/gradient-boosting integration, absent from the proposed architecture. | Aligned with the two-level, single-LSTM design. | fixed |
| A | App. B.1 | Execution-only price difference attributed to Perold (1988) without restriction to complete fills. | Restricted to completely filled orders. | fixed |
| A | p. 4, §2.1 "Research Gaps and Positioning" | "First comprehensive integration" of LSTM, LLM and gradient boosting in HRL, "novel" shared knowledge base, "validated through comprehensive empirical testing"; gaps (price/volume data only, isolated components) contradicted by existing work. No HRL system was evaluated. | Replaced by a comparison table and a scoped contribution without priority claim. | claim withdrawn |
| A | pp. 1–2, introduction | "Novel" system, "next-generation" blueprint. | Removed. | fixed |
| A | p. 12, backtesting; App. A.2, C | [14, 15] cited for hierarchical agents, [22] for transaction costs, [19] for small-φ behaviour. | Citations restricted to what the sources cover. | fixed |
| A | §2, formulation, App. A: [7], [8], [15], [21], [22] | Support could not be checked against the source text. | Citations kept. | unverified |
