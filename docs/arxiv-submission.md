# Submission to arXiv and SSRN: requirements, state of the manuscript, author's steps

Checked on 2026-12-21 against arXiv's own pages (links below). Status words: **verified** = read
on the cited page on that date; **unverified** = the page could not be read or does not say, so
the point must be checked again at submission. The pages were read through a fetching tool that
returns summaries, so quotes are as returned by that tool and should be re-read on the page itself.
Nothing has been submitted.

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
| Generative AI: not an author; authors take full responsibility for all content "irrespective of how the contents were generated"; significant use of text-to-text generative AI must be reported in the work | [arXiv blog, 31 January 2023](https://blog.arxiv.org/2023/01/31/arxiv-announces-new-policy-on-chatgpt-and-similar-tools/); current text on [moderation](https://info.arxiv.org/help/moderation/index.html) | verified for the blog post; the moderation page could not be read separately | Section "Use of AI Tools" added on 2026-12-21. The author's responsibility and approval sentences are pending (`docs/ai-use-statement-draft.md`): arXiv's responsibility rule applies to the author at submission whatever the text says |
| Licence: chosen at submission, **irrevocable** for that version: arXiv non-exclusive distribution licence 1.0, CC BY 4.0, CC BY-SA 4.0, CC BY-NC-SA 4.0, CC BY-NC-ND 4.0, CC0 | [licence](https://info.arxiv.org/help/license/index.html) | verified | **Decided on 2026-12-22: arXiv's non-exclusive distribution licence 1.0** (the basic one), all other rights reserved (`docs/decisions.md`) |
| Metadata: ASCII only; abstract at most 1,920 characters; title not in capitals, no Unicode; authors as "Firstname Lastname"; comments give pages and figures; no copyright statement in comments | [prep](https://info.arxiv.org/help/prep.html) | verified | The paper's abstract is longer than 1,920 characters; a shorter ASCII abstract is below |
| Endorsement before a first submission to arXiv or to a new category, also for some institutional accounts | [endorsement](https://info.arxiv.org/help/endorsement.html) | verified | Author's step |
| Moderation may decline submissions without original or substantive research, naming "research proposals" among examples; arXiv may reclassify | [moderation](https://info.arxiv.org/help/moderation/index.html) | verified | Risk: the title calls the paper "An Architectural Proposal". The paper also reports two preregistered empirical studies; the abstract should lead with them if moderation is a concern (author's choice) |
| cs category: review articles and position papers need prior peer review (since 31 October 2025) | [arXiv blog, 31 October 2025](https://blog.arxiv.org/2025/10/31/attention-authors-updated-practice-for-review-articles-and-position-papers-in-arxiv-cs-category/) | verified | Applies only if the paper is listed in cs and read as a position paper. It reports original experiments, so it is presumably a research paper (judgement, not arXiv's) |
| Prior publication elsewhere does not guarantee acceptance | [moderation](https://info.arxiv.org/help/moderation/index.html) | verified | v1 is on SSRN (5458097). Nothing on arXiv's pages addresses SSRN specifically (unverified) |
| Replacements: a corrected article replaces the original rather than being a new submission; at most about once a week; all versions stay public; announced articles cannot be removed | [replace](https://info.arxiv.org/help/replace.html), [withdraw](https://info.arxiv.org/help/withdraw.html) | verified | v2 would be the first arXiv version; later corrections are replacements |
| Hand-typed bibliography (`enumerate`, no `thebibliography`) | [submit_tex](https://info.arxiv.org/help/submit_tex.html) speaks of `\begin{thebibliography}` "or similar" | unverified | The references are an `enumerate` list under `\section*{References}`; nothing on arXiv's pages forbids it |

## Categories (author's choice)

From the [taxonomy](https://arxiv.org/category_taxonomy): q-fin.TR (automated trading) fits the
subject; cs.LG (machine learning, including reinforcement learning) and q-fin.PM (investment
strategies, performance measurement) are possible cross-lists. arXiv advises "rarely ... more
than one or two cross-lists" ([cross](https://info.arxiv.org/help/cross.html)). If cs.LG is chosen
as primary or cross-list, the cs policy on position papers above applies.

## Metadata draft (ASCII, 1,914 characters)

Title: `Streamlined Hierarchical Reinforcement Learning for Algorithmic Trading: An Architectural Proposal and a Preliminary Synthetic Study`

Author: `Alessio Rocchi`

Abstract:

```
This paper proposes a streamlined hierarchical reinforcement learning architecture for algorithmic trading and reports two negative empirical studies. The design combines a multi-task LSTM (ELTRA) that forecasts price and volatility and estimates regime probabilities with two decision levels, a strategic agent that sets allocation and risk limits and an execution agent, with no tactical level between them. In a preregistered comparison on the regime-switching simulator of the first version, with 20 paired seeds and a protocol frozen before evaluation, the two-level hierarchy, a three-level variant, a flat recurrent agent, two ablations and six rule baselines were compared after transaction costs. No learned agent beat holding cash: the hierarchical agents converged to low exposure, and every learned agent lost 0.03-0.07 percentage points per 30 days. Of five Holm-adjusted hypotheses, the two-level hierarchy did not differ significantly from the flat agent; it was non-inferior to the three-level variant within 0.25 points, a comparison between near-cash policies; it beat buy-and-hold by 0.17 points, less than the prespecified relevant effect; neither ablation showed a significant difference. How much any policy could earn in this simulator after costs is not known, and the results say nothing about real markets. Separately, 17 preregistered rule-based trials on Binance spot and perpetual-futures data (2022 to mid-2026, development data, assumed costs) found no strategy that supports a net Sharpe ratio above 1.5; the best-looking one, a hedged BTC/ETH carry, earned 2.41% a year while Treasury bills paid 4.08%. A later exploratory search for an execution task on which a hierarchy beats a flat agent found no confirmed advantage, which is not evidence that a hierarchy cannot help. No full-scale HRL comparison was made on real data. This version corrects the first version (SSRN 5458097).
```

Every number in it is in the paper's abstract, except the SSRN number of v1, which the paper gives
in "Use of AI Tools". Comments: page and figure count of the final build (2 figures; the local build has
66 pages).

## SSRN

v1 is SSRN 5458097. SSRN's pages were read on 2026-12-22; quotes and links are in `docs/public-release-audit.md`, "Terms read on
the providers' pages". That only PDF files are accepted is still unverified.

- **Licence: no Creative Commons licence** (decided on 2026-12-22). SSRN calls it "entirely optional", and one that is applied "is
  permanent". SSRN also offers no ShareAlike licence, which the Binance terms ask for on derived works. **Check first which licence v1 shows today**; that
  was not checked. If v1 has a Creative Commons licence, a revision may keep it, and option B below is then the way to have none on v2 (not verified).
- **AI use:** SSRN wants material use of generative AI disclosed in the PDF. The section "Use of AI Tools" does it.
- **How to post v2: open, the author chooses at upload**, before the arXiv abstract is final, because that abstract names v1's number.

| Option | What it does |
|---|---|
| A. "Revise" on 5458097 | The v2 PDF **replaces the v1 PDF** on SSRN: "Previous versions will not be saved." One paper, one page. v1 stays readable in this repository (`v1/paper_overleaf_safe.pdf`), not on SSRN. That the number 5458097 stays the same is not verified |
| **B. A separate paper, grouped with v1** (chosen by the author on 2026-12-24) | v2 gets its own page and number, and **the v1 PDF stays on SSRN**. The author asks SSRN to put both in a "Version Group". Until that is done, a reader of v1 is not led to the corrected version |

The abstract above calls v1 "the first version (SSRN 5458097)". Under option A that number may lead to v2: check the sentence then.

## What the author must do at submission

1. Approve the manuscript and the errata, then add the two pending sentences of
   `docs/ai-use-statement-draft.md` to "Use of AI Tools".
2. Set the date in `\date{...}` to the release date.
3. Switch the repository to public **before** any upload: the paper (§9.7) says that it is public and gives its address. The
   order of the day is in `docs/release-checklist.md`, "The day of the release".
4. On arXiv choose the **non-exclusive distribution licence 1.0** (irrevocable for the version).
5. Look up the licence of v1 on SSRN and choose option A or B above, before the metadata of point 8 are final.
6. Obtain arXiv endorsement for the chosen primary category if the account has none.
7. Upload `manuscript/paper.tex` alone; check that arXiv's build has no error, no undefined
   reference and only Type 1 fonts (`pdffonts` on the preview).
8. Paste the metadata above (title, author, abstract) and fill in the comments field.
9. For SSRN: build the PDF with `lmodern` or `cm-super` installed (no Type 3 fonts), post it by the option chosen, and select **no
   Creative Commons licence**.
