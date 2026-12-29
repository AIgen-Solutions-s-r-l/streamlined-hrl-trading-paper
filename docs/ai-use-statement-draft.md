# AI-use statement: record and text

> **Status (2026-12-29): complete, in the paper.** The author read the whole manuscript and the errata and approved them on
> 2026-12-29 (`docs/decisions.md`). The two sentences that waited for this are in the paper, and the sentence on human review is
> corrected. Nothing is pending. The status below is the earlier one, kept as a record; its "pending" no longer holds.

> **Status (2026-12-21).** The author answered the open questions on 2026-12-21 (below). The
> statement is now in the paper as the unnumbered section "Use of AI Tools", without the sentences
> on the author's reading, approval and responsibility. Those stay here, marked **pending**, until
> the approval exists. The record below was first compiled on 2026-12-18 up to commit `b448695` and
> updated on 2026-12-21 to commit `c348707` (pull request #44). **Update of 2026-12-22**: the next section
> takes it to commit `886c07f` (pull request #85), and the statement in the paper is changed to match.
> On the same day the author said that he wrote the plan of the revision himself: answer 2 and the statement say so now.

## What the record shows

- **Pull requests.** 30 of the 31 pull requests merged up to `c348707` (#14–#44) end with a line
  naming the model that carried out the task:

  | Model named in the pull request | Pull requests | Number |
  |---|---|---:|
  | Claude Opus 5.5 (`claude-opus-5-5`) | 14, 16, 18, 20, 21, 24–27, 31–34, 36, 37, 39, 41–44 | 20 |
  | Claude Sonnet 5.5 (`claude-sonnet-5-5`) | 15, 17, 19, 22, 30, 38 | 6 |
  | Codex (`gpt-6.3-astra`) | 23, 28, 40 | 3 |
  | Gemini 4 Carbon high (`gemini-4-carbon-high`), through `agy` | 29 | 1 |
  | no such line (the protocol freeze; its text says "Generated with Claude Code") | 35 | 1 |

  The pull request of this change (2026-12-21) is carried out by Claude Opus 5.5 too.
- **Commits.** All 100 non-merge commits up to `c348707` carry the author's Git identity. 58 of them
  also name a Claude model as co-author (51 Opus 5.5, 7 Sonnet 5.5). The Git identity therefore does
  not show who wrote a change.
- **What the models did**, according to those pull requests: the corrections of the mathematics and
  of the text; the experiment code, the data pipeline and the checks; the protocols, their
  amendments and the analysis; the launch tools and the recomputation of the campaign statistics;
  the write-up of the results; the bibliography check (metadata and abstracts, no full texts).
- **Reviews were by models.** The plan of the revision, a review of v1, was written by the author (below). Codex and Gemini wrote the reviews kept in
  `docs/m1-gpu-sizing-review-codex.md`, `docs/edge-review-codex.md`, `docs/edge-review-agy.md` and
  `docs/autoresearch-review-1.md`. Several pull requests report further reviews by Codex, Gemini or
  Claude; #22 names Claude Fable. The footers name only the model that ran the task, not its
  reviewers or sub-agents. The author of the reviewed text and the reviewer were in some cases the
  same model family.
- **Human decisions on record.** `docs/protocol-m1.md` §13 (questions resolved before the freeze)
  and §16 (freeze signed off by the author on 2026-12-18, with 20 seeds); the request for an
  autonomous search with a target Sharpe ratio of 1.5 (`docs/autoresearch.md`; the cap of 24 trials
  is a rule of the programme, not attributed to the author); the decisions of 2026-12-21
  (`docs/decisions.md`: removal of the unsourced v1 figures, venues, preparation of the public
  release, this statement). These records were themselves written by models: the freeze commit
  `a171847` has a Claude co-author line. The record does not show a human review of the
  mathematics, the code or the manuscript.
- **Figures that rested on models' arithmetic.** The oracle bound of a model's review is no longer
  cited (removed on 2026-12-21). The two figures of the rejected carry variants, also a model's
  arithmetic, are now repeated by `checks/carry_variants.py`.

## Update of 2026-12-22: pull requests #45 to #85 (the HRL search)

- **Pull requests.** 41 were merged after `c348707`. Two kinds of ending:

  | Named in the pull request | Pull requests | Number |
  |---|---|---:|
  | Claude Opus 5.5 (`claude-opus-5-5`) | 45, 46, 50, 51, 56, 57, 62, 63 | 8 |
  | Codex (`gpt-6.3-astra`) | 54, 59 | 2 |
  | Claude Opus 5.6 (`claude-opus-5-6`) | 79 | 1 |
  | no model, only "Generated with Claude Code"; every one has a commit that names Claude Fable 5.2 as co-author | 47–49, 52, 53, 55, 58, 60, 61, 64–78, 80–85 | 30 |

  The pull request of this update is carried out by Claude Opus 5.6.
- **Commits.** All 181 non-merge commits up to `886c07f` carry the author's Git identity. 133 name an AI
  co-author: Opus 5.5 in 86, Fable 5.2 in 35, Sonnet 5.5 in 7, "Claude Code" without a model in 5.
- **The operator.** The records of the HRL search call "the operator" the agent that planned the GPU cycles,
  reserved their budget, launched and closed them, wrote their as-run records and proposed changes to
  the rules. By the co-author lines of those pull requests it was Claude Fable 5.2. It proposed
  amendments A5 and A6 after seeing exploration outcomes (`docs/hrl-search-results.md`, Section 2).
- **Reviews by a different model.** Codex reviewed the programme, the real-data infrastructure, the
  mandate task (simulator and replay), the implementation again (`docs/hrl-search-review-impl-3.md`), the
  replay endpoint (`docs/hrl-search-replay-endpoint.md`), amendments A3 and A5, the last configurations,
  and the write-up of the search. Claude Sonnet 5.5 reviewed the XL write-up, because Codex was not
  available. The as-run records and amendments A6 and A7 have no review on record.
- **Human decisions on record.** To look for a positive result, with its definition and a budget of 1,000
  USD (2026-12-21); to withdraw the real-data venue (A4); the common reference pace (A5, which then failed
  its acceptance); the change of the clock rule (A6); the final round and the stop (A7). Models wrote
  these records too. The record still shows no human review of the mathematics, the code or the manuscript.

## Update of 2026-12-25: the external review and the execution study

- **The review of 2026-12-24** (pull request #93) was written by Codex. It proposed the question of the execution study. The author decided to
  run the study (`docs/review/2026-12-24-hrl-v2-oracle/CONTRO-REVIEW.md`, last section).
- **The execution study** (pull requests #98 to #122, except #107 to #109). AI agents wrote the protocol, the code, the reviews and the records, and launched the GPU
  runs. The pull requests and decisions that name a model name Claude Opus 5.6, Claude Sonnet 5.6 (one step; one review), Codex (`gpt-6.3-astra`) and
  Gemini 4 Hydrogen and Carbon (reviews). Sonnet 5.6 and Hydrogen are new in the statement.
- **Human decisions on record.** The author's answers to the protocol's five open decisions (the default in each) and the sign-off of the
  freeze, both of 2026-12-25 (protocol, Section 13; comment on pull request #119, written by the operator with the author's words).
- **The write-up** is by Claude Opus 5.6, reviewed by other models. No human review of the study's code or text is on record.

## Update of 2026-12-29: the author's approval

- **Human reading on record.** The author's answer "Letto tutto, approvo", for the paper (75 pages) and the errata, on `v2` at commit
  `a183a75` (`docs/decisions.md`, 2026-12-29). The author said nothing more specific, so the statement claims a reading and an
  approval, not a check of the code, of the results or of the derivations.
- **What has no human review on record:** the code, the result files, and an independent recomputation of the derivations. Checked in this file, the
  decision log, the release checklist and the reviews and comments of all 112 pull requests: every review is by a model or a bot. The scripts in `checks/` that recompute
  derivations were written by models.
- **Pull requests #123 to #126** (write-up of the execution study, second review, answer to it, two sentences) name Claude Opus 5.6, Claude Sonnet 5.6, Claude Fable 5.2 and
  Codex (`gpt-6.3-astra`). The second review (#124) is by Codex. All are already in the statement.
- **This change** is by Claude Opus 5.6.

## The author's answers (2026-12-21)

1. **v1.** AI tools were used extensively for v1, for the text and the code. The record does not
   name the tools, so the statement names none for v1.
2. **The revision plan** (`docs/review/2026-12-17-revision-plan-v2.md`) was written by a person. Made
   precise on 2026-12-22: by the author himself (`docs/decisions.md`).
3. **What the author personally does.** The author will read the whole manuscript and the errata
   before the release. Until that has happened, the statement does not say that they were read or
   approved. *Happened on 2026-12-29.*
4. **Venues.** SSRN and arXiv. arXiv asks authors to report significant use of generative AI tools
   in the work, says that such tools are not authors, and makes the authors responsible for all of
   the content (citations in `docs/arxiv-submission.md`). SSRN's own wording was not checked.

## Text in the paper (since 2026-12-21, updated on 2026-12-22, 2026-12-25 and 2026-12-29)

> **Use of AI Tools.** AI tools were used extensively for the first version of this paper (v1, SSRN 5458097),
> for its text and its code; the record does not show which tools. This version was prepared with extensive use
> of AI agents: Claude Opus 5.5, Claude Opus 5.6, Claude Sonnet 5.5, Claude Sonnet 5.6 and Claude Fable 5.2
> (Anthropic), Codex (OpenAI; model recorded as gpt-6.3-astra) and Gemini 4 Carbon and Gemini 4 Hydrogen
> (Google). They drafted and revised the text, derived and checked the corrected mathematics, wrote the code of
> the experiments and of the checks, ran the analyses, checked the references against public records, and
> reviewed one another's work. In the search of Section 12 an AI agent also launched and recorded the GPU runs
> and proposed changes to the rules; the decisions recorded as the author's are in `docs/hrl-search.md`. The
> study of Section 13 answers a review by Codex; AI agents wrote its protocol and code, ran it and wrote it up,
> and the author answered the protocol's five open decisions and signed its freeze. The reviews of the changes
> made for this version were by models. Apart from the author's reading stated at the end of this section, the
> record shows no human review: none of the code or of the result files, and no independent recomputation of the
> derivations by a person. The author wrote the plan of the revision, set its goals, approved the frozen protocols of the controlled
> comparison and of the execution study, and took the decisions attributed to the author in the repository's
> decision log (`docs/decisions.md`), among them the removal of the figures of v1 that had no source. No AI tool
> is an author of this paper. The author read the whole manuscript and the errata (`docs/errata.md`,
> `docs/errata/`) and approved them on 29 December 2026. The author takes full responsibility for the content,
> including any error.
