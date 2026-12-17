# Instructions for agents working on this repository

The goal is a corrected v2 of the paper. Read `docs/review/2026-12-17-revision-plan-v2.md` first:
it is the plan, and its Definition of Done is ours.

- Never edit anything under `v1/`. It is the historical record.
- Edit `manuscript/paper.tex` (and new files beside it). It must still build with `latexmk -pdf`.
- Never invent or adjust a result. A number, table or claim that cannot be traced to an artifact
  (code, data, log, derivation) is marked "unverified" in `docs/errata.md` and in the text, or
  removed. If the evidence is weaker than the claim, weaken the claim.
- No significance, equivalence or superiority from absence of evidence.
- Every fix gets an entry in `docs/errata.md`: review item, v1 location (page, equation), what was
  wrong, what v2 does. Every decision gets an entry in `docs/decisions.md` with date and reason.
- One review item per pull request. Mathematics gets a derivation and, where the review asks for
  one, a numerical check (script under `checks/` with its expected output).
- Do not commit LaTeX build artifacts.
