# AI-use statement: DRAFT, not approved

> **DRAFT. Needs the author's approval.** Compiled on 2026-12-18 from the repository record (commits
> and pull requests #14–#43, up to commit `b448695`). It is not in the paper. The author must check
> it, complete the points marked **[author]** and decide the final text.

## What the record shows

- **Pull requests.** 29 of the 30 pull requests merged up to `b448695` end with a line naming the model that
  carried out the task:

  | Model named in the pull request | Pull requests | Number |
  |---|---|---:|
  | Claude Opus 5.5 (`claude-opus-5-5`) | 14, 16, 18, 20, 21, 24–27, 31–34, 36, 37, 39, 41–43 | 19 |
  | Claude Sonnet 5.5 (`claude-sonnet-5-5`) | 15, 17, 19, 22, 30, 38 | 6 |
  | Codex (`gpt-6.3-astra`) | 23, 28, 40 | 3 |
  | Gemini 4 Carbon high (`gemini-4-carbon-high`), through `agy` | 29 | 1 |
  | no such line (the protocol freeze; its text says "Generated with Claude Code") | 35 | 1 |

- **Commits.** All 89 non-merge commits up to `b448695` carry the author's Git identity. 47 of them also name a Claude model
  as co-author. The Git identity therefore does not show who wrote a change.
- **What the models did**, according to those pull requests: the corrections of the mathematics and
  of the text; the experiment code, the data pipeline and the checks; the protocols, their
  amendments and the analysis; the launch tools and the recomputation of the campaign statistics;
  the write-up of the results; the bibliography check (metadata and abstracts, no full texts).
- **Reviews were mostly by models.** Codex and Gemini wrote the reviews kept in
  `docs/m1-gpu-sizing-review-codex.md`, `docs/edge-review-codex.md`, `docs/edge-review-agy.md` and
  `docs/autoresearch-review-1.md`. Several pull requests report further reviews by Codex, Gemini or
  Claude; #22 names Claude Fable. The footers name only the model that ran the task, not its
  reviewers or sub-agents. The author of the reviewed text and the reviewer were in some cases the
  same model family.
- **Human decisions on record.** `docs/protocol-m1.md` §13 (questions resolved before the freeze)
  and §16 (freeze signed off by the author on 2026-12-18, with 20 seeds); the request for an
  autonomous search with a target Sharpe ratio of 1.5 (`docs/autoresearch.md`; the cap of 24 trials is a
  rule of the programme, not attributed to the author). These records were themselves written by
  models: the freeze commit `a171847` has a Claude co-author line. The record does not show a human review of
  the mathematics, the code or the manuscript.
- **The models are also a subject of caution in the results**: the oracle bound cited in the paper is
  a model's derivation and is stated there as not verified.

## What the record does not show: the author must say

1. **[author]** Whether and how AI tools were used for v1 (text, code, figures). Nothing in this
   repository says so.
2. **[author]** Who wrote `docs/review/2026-12-17-revision-plan-v2.md`, the plan of this revision, and
   with which tools.
3. **[author]** What the author personally read, checked or decided beyond the decisions above.
4. **[author]** Whether the target venue has its own wording or forbids some uses.

## Draft text for the paper

> **Use of AI tools.** This version was prepared with extensive use of AI agents: Claude Opus 5.5 and
> Claude Sonnet 5.5 (Anthropic; Claude Fable for some reviews), Codex (OpenAI; model recorded as gpt-6.3-astra) and Gemini 4 Carbon (Google). They drafted and
> revised the text, derived and checked the corrected mathematics, wrote the code of the experiments
> and of the checks, ran the analyses, checked the references against public records, and reviewed
> one another's work. The author set the goals of the revision, approved the frozen protocol of the
> controlled comparison, and **[author: state what was reviewed personally]**. AI tools are not
> authors. The author takes full responsibility for the content, including any error.

The last two sentences are a commitment only the author can make. They must not be published without
approval.
