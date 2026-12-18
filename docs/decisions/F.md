# Decisions, review item F (editing)

| Date | Decision | Reason |
|---|---|---|
| 2026-12-18 | The two Mermaid diagrams become TikZ figures in the source, with the same components and arrows. | They stay editable with the text and need no external renderer or binary file. |
| 2026-12-18 | Formatting, wording and corrected values are in separate commits. | The formatting commit can be checked to change no number: only hand-typed section numbers disappear. |
| 2026-12-18 | L1/L2/L3 and EMA become SPA and EOA in the appendices. | They are the roles of the abandoned three-level design. In v2 the SPA owns risk limits and the EOA executes. |
| 2026-12-18 | The second "Empirical Validation" section is titled "Baseline Study of v1 on Synthetic Data". | It does not validate the proposed system, and the paper had two sections with nearly the same title. |
| 2026-12-18 | Table 4 keeps v1's values, marked unverified, and the text gives the result file's values. | This follows what item E did for the mean Sharpe column. Replacing the column is left to the author's decision on unverified figures (`docs/release-checklist.md`). |
| 2026-12-18 | Generic sections (§§5–8) are not cut, and citation numbers stay typed by hand. | Both go beyond an editing pass that must change no claim. They are listed as residual in the checklist. |
| 2026-12-18 | `lmodern` is loaded only if it is installed. | The build must not depend on a font package that is missing on some machines; the released PDF should have scalable fonts. |
