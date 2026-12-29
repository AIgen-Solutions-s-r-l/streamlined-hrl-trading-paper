# Submission to arXiv and SSRN: requirements, state of the manuscript, author's steps

Checked on 2026-12-21 against arXiv's own pages (links below). Status words: **verified** = read
on the cited page on that date; **unverified** = the page could not be read or does not say, so
the point must be checked again at submission. The pages were read through a fetching tool that
returns summaries, so quotes are as returned by that tool and should be re-read on the page itself.
Nothing has been submitted. On 2026-12-29 the pages on endorsement, cross-lists and the cs category were read again,
in their own text, and the category descriptions for the first time.

## arXiv requirements and the manuscript

| Requirement | Source | Status | Manuscript (`manuscript/paper.tex`) |
|---|---|---|---|
| A PDF produced from TeX is not accepted; the TeX source must be submitted ("We do not accept dvi, PS, or PDF created from TeX/LaTeX source") | [submit](https://info.arxiv.org/help/submit/index.html), [submit_pdf](https://info.arxiv.org/help/submit_pdf.html) | verified | Submit `paper.tex` only. It is a single file: no `\input`, no image files, no `.bib` (references are typed in the file), so no `.bbl` is needed |
| TeX Live 2025 is the default (2023 also offered); only packages in TeX Live are available | [submit_tex](https://info.arxiv.org/help/submit_tex.html), [00README](https://info.arxiv.org/help/00README.html) | verified | Builds locally with TeX Live 2025 (`latexmk -pdf`, exit 0, no undefined reference). Packages: `inputenc`, `fontenc`, `lmodern`, AMS, `graphicx`, `array`, `tikz`, `url`, `geometry`, all in TeX Live |
| Do not use `\pdfoutput` to change the output format; the processor is detected from the source; a `00README` is rarely needed | [submit_tex](https://info.arxiv.org/help/submit_tex.html), [00README](https://info.arxiv.org/help/00README.html) | verified | No `\pdfoutput`, no `00README`. If detection picks the wrong engine, a `00README` can force pdfLaTeX |
| File names: no spaces or special characters; case-sensitive | [submit](https://info.arxiv.org/help/submit/index.html) | verified | `paper.tex` |
| Do not upload unnecessary files (templates, letters); the uploader flags extraneous files | [submit_tex](https://info.arxiv.org/help/submit_tex.html), [submit](https://info.arxiv.org/help/submit/index.html) | verified | Upload `paper.tex` alone, not `.aux`, `.log`, `.out` or the PDF |
| arXiv recommends against `\today` in `\date` | [submit_tex](https://info.arxiv.org/help/submit_tex.html) | verified | Changed on 2026-12-21: `\date{December 2026}`. The author sets the release date |
| Fonts: outline (Type 1/TrueType), not bitmap (Type 3) | [submit_pdf](https://info.arxiv.org/help/submit_pdf.html) (stated for PDF submissions) | verified for PDFs; for TeX source an inference | The source loads `lmodern` when it is installed, as it is in arXiv's TeX Live, so arXiv's build should use Type 1 fonts. The local build here lacks `lmodern` and has 16 Type 3 fonts; the PDF for SSRN must be built where `lmodern` or `cm-super` is installed. Check the fonts of arXiv's preview PDF |
| Figures under pdfLaTeX: JPEG, PNG or PDF | [submit_tex](https://info.arxiv.org/help/submit_tex.html) | verified | No image files; the two figures are TikZ, drawn by TeX. arXiv says nothing about TikZ (unverified), which is part of TeX Live |
| Layout: margins at least 1 inch, 10–14 pt type | [format requirements](https://info.arxiv.org/help/policies/format_requirements.html) | verified | `11pt`, `geometry` margin 1in |
| No JavaScript; no copyright statement that impairs arXiv's licence | [submit_pdf](https://info.arxiv.org/help/submit_pdf.html) | verified | No JavaScript. §9.7 states the licences of the repository and of the results from Binance data; it does not limit arXiv's right to distribute the paper (judgement, not arXiv's) |
| Size limit | [sizes](https://info.arxiv.org/help/sizes.html) gives no byte limit; warning for images over 34 megapixels | unverified (no current byte limit found) | The source is about 200 kB |
| Generative AI: not an author; authors take full responsibility for all content "irrespective of how the contents were generated"; significant use of text-to-text generative AI must be reported in the work | [arXiv blog, 31 January 2023](https://blog.arxiv.org/2023/01/31/arxiv-announces-new-policy-on-chatgpt-and-similar-tools/); current text on [moderation](https://info.arxiv.org/help/moderation/index.html) | verified for the blog post; the moderation page could not be read separately | Section "Use of AI Tools" added on 2026-12-21. The author's responsibility and approval sentences were added on 2026-12-29 (`docs/ai-use-statement-draft.md`). arXiv's responsibility rule applies to the author at submission whatever the text says |
| Licence: chosen at submission, **irrevocable** for that version: arXiv non-exclusive distribution licence 1.0, CC BY 4.0, CC BY-SA 4.0, CC BY-NC-SA 4.0, CC BY-NC-ND 4.0, CC0 | [licence](https://info.arxiv.org/help/license/index.html) | verified | **Decided on 2026-12-22: arXiv's non-exclusive distribution licence 1.0** (the basic one), all other rights reserved (`docs/decisions.md`) |
| Metadata: ASCII only; abstract at most 1,920 characters; title not in capitals, no Unicode; authors as "Firstname Lastname"; comments give pages and figures; no copyright statement in comments | [prep](https://info.arxiv.org/help/prep.html) | verified | The paper's abstract is longer than 1,920 characters; a shorter ASCII abstract is below |
| Endorsement before a first submission to arXiv or to a new category, also for some institutional accounts | [endorsement](https://info.arxiv.org/help/endorsement.html) | verified, again on 2026-12-29 | Author's step: the author has none yet. Since 21 January 2026 an institutional address alone is not enough. Steps and a message: `docs/arxiv-endorsement-request.md` |
| Moderation may decline submissions without original or substantive research, naming "research proposals" among examples; arXiv may reclassify | [moderation](https://info.arxiv.org/help/moderation/index.html) | verified | Risk: the title calls the paper "An Architectural Proposal". The paper also reports preregistered empirical work: the controlled comparison, the trials on real data and the execution study, stopped for futility. The abstract below opens with the architecture and gives the results from its first sentence on |
| cs category: review articles and position papers need prior peer review (since 31 October 2025) | [arXiv blog, 31 October 2025](https://blog.arxiv.org/2025/10/31/attention-authors-updated-practice-for-review-articles-and-position-papers-in-arxiv-cs-category/) | verified | The author will ask for a cross-list in cs.LG (2026-12-29), so this may matter if a moderator reads it as a position paper; whether the rule is applied to cross-lists is not stated (unverified). It reports original experiments, so it is presumably a research paper (judgement, not arXiv's) |
| Prior publication elsewhere does not guarantee acceptance | [moderation](https://info.arxiv.org/help/moderation/index.html) | verified | v1 is on SSRN (5458097). Nothing on arXiv's pages addresses SSRN specifically (unverified) |
| Replacements: a corrected article replaces the original rather than being a new submission; at most about once a week; all versions stay public; announced articles cannot be removed | [replace](https://info.arxiv.org/help/replace.html), [withdraw](https://info.arxiv.org/help/withdraw.html) | verified | v2 would be the first arXiv version; later corrections are replacements |
| Hand-typed bibliography (`enumerate`, no `thebibliography`) | [submit_tex](https://info.arxiv.org/help/submit_tex.html) speaks of `\begin{thebibliography}` "or similar" | unverified | The references are an `enumerate` list under `\section*{References}`; nothing on arXiv's pages forbids it |

## Categories (decided on 2026-12-29)

**Primary: q-fin.TR** (Trading and Market Microstructure). **Cross-list: cs.LG** (Machine Learning). The author's decision, `docs/decisions.md`.

- From the [taxonomy](https://arxiv.org/category_taxonomy): q-fin.TR covers "automated trading", among others; cs.LG covers "all aspects of machine
  learning research (supervised, unsupervised, reinforcement learning, ...)".
- One cross-list is within arXiv's advice: "It is rarely appropriate to add more than one or two cross-lists", and "Bad cross-lists will be removed"
  ([cross](https://info.arxiv.org/help/cross.html)).
- **The cs rule on position papers** (table above) may apply because of cs.LG: position papers and reviews need documented peer review first, or "will be likely to be rejected". The title says "An
  Architectural Proposal", which invites that reading. The abstract gives the preregistered comparisons and their negative results; the
  comments field can say that the paper reports original experiments.
- Not verified: whether the cross-list to cs.LG needs an endorsement of its own (`docs/arxiv-endorsement-request.md`).

## Metadata draft (ASCII, 1,761 characters)

Title: `Streamlined Hierarchical Reinforcement Learning for Algorithmic Trading: An Architectural Proposal and a Preliminary Synthetic Study`

Author: `Alessio Rocchi`

Abstract:

```
We propose a two-level hierarchical reinforcement learning architecture for trading, with a multi-task LSTM (ELTRA) informing a strategic and an execution agent, and report negative results. In a preregistered comparison on a synthetic regime-switching simulator, with costs and 20 paired seeds, no learned agent beat cash, and the two-level hierarchy did not differ significantly from a flat agent (+0.041 pp per 30 days, Holm-adjusted p = 0.053; +0.044 pp and p = 0.0095 in a later replication on repaired price bars, "materially different" by preset criteria and supporting no claim). It was non-inferior to a three-level variant within 0.25 pp, both near cash. It beat loss-making buy-and-hold by 0.17 pp, below the relevant effect, with a bootstrap interval over market paths containing zero. Differences between arms largely follow exposure (exploratory): the flat agent ended near cash or near full investment, depending on the seed. Within a scenario ELTRA forecast 24-hour return and volatility poorly, with little signal in the regime, so this comparison says little about the architecture. In 17 preregistered trials of 16 simple rules on real cryptocurrency data (development data, assumed costs), no credible edge was found; the best-looking, a hedged carry, averaged 2.41% a year when Treasury bills paid 4.08%. An exploratory search for an execution task favouring a hierarchy ended without a confirmation attempt, its one apparent advantage sensitive to the advantage estimator's time scale. A preregistered execution study stopped for futility and supports no comparison: after tuning, neither agent beat a passive rule on validation data, though a hand-written rule using the signal did. This version corrects the first version (SSRN 5458097).
```

Every number in it is in the paper's abstract, except the SSRN number of v1, which the paper gives
in "Use of AI Tools". Comments: page and figure count of the final build (2 figures; the local build has
75 pages).

## SSRN

v1 is SSRN 5458097. SSRN's pages were read on 2026-12-22; quotes and links are in `docs/public-release-audit.md`, "Terms read on
the providers' pages". That only PDF files are accepted is still unverified.

- **Licence: no Creative Commons licence** (decided on 2026-12-22). SSRN calls it "entirely optional", and one that is applied "is
  permanent". SSRN also offers no ShareAlike licence, which the Binance terms ask for on derived works. **Check first which licence v1 shows today**; that
  was not checked. If v1 has a Creative Commons licence, a revision may keep it, and option B below is then the way to have none on v2 (not verified).
- **AI use:** SSRN wants material use of generative AI disclosed in the PDF. The section "Use of AI Tools" does it.
- **How to post v2: option B** (the author's decision of 2026-12-24). It matters for the arXiv abstract too, which names v1's number.

| Option | What it does |
|---|---|
| A. "Revise" on 5458097 | The v2 PDF **replaces the v1 PDF** on SSRN: "Previous versions will not be saved." One paper, one page. v1 stays readable in this repository (`v1/paper_overleaf_safe.pdf`), not on SSRN. That the number 5458097 stays the same is not verified |
| **B. A separate paper, grouped with v1** (chosen by the author on 2026-12-24) | v2 gets its own page and number, and **the v1 PDF stays on SSRN**. The author asks SSRN to put both in a "Version Group". Until that is done, a reader of v1 is not led to the corrected version |

The abstract above calls v1 "the first version (SSRN 5458097)". Under option B, the one chosen, that number keeps leading to v1.

## What the author must do at submission

Done on 2026-12-29: the approval of the manuscript and the errata, the two sentences in "Use of AI Tools", the choice of the categories.

1. **Get the arXiv endorsement** for q-fin.TR (`docs/arxiv-endorsement-request.md`). It depends on other people, so start with it. The request starts from a
   new submission on arXiv, which can stay unfinished until the endorsement is there (inference from the page's steps).
2. Check that the repository is public, without logging in: the paper (§9.7) says that it is and gives its address. The operator switches the visibility
   after the change of 2026-12-29 merges, on the author's authorisation (`docs/release-checklist.md`, step 5).
3. Set the date in `\date{...}` to the day of the upload, then check, build and tag (`docs/release-checklist.md`, steps 3 and 4).
4. Look up the licence of v1 on SSRN. v2 is posted there as a separate paper, grouped with v1 (option B, 2026-12-24).
5. On arXiv choose **q-fin.TR** as primary category and **cs.LG** as cross-list, and the **non-exclusive distribution licence 1.0** (irrevocable for the version).
6. Upload `manuscript/paper.tex` alone; check that arXiv's build has no error, no undefined
   reference and only Type 1 fonts (`pdffonts` on the preview).
7. Paste the metadata above (title, author, abstract) and fill in the comments field.
8. For SSRN: build the PDF with `lmodern` or `cm-super` installed (no Type 3 fonts), post it as a separate paper, ask SSRN to group it with v1, and select **no
   Creative Commons licence**.
