# Before the repository becomes public: eight decisions

2026-12-22. For the author. Evidence and sources: [`public-release-audit.md`](public-release-audit.md), section "Update of
2026-12-22". This is not legal advice. Nothing here has been decided or carried out.

> **Answered on 2026-12-22.** The answers are in the last table; what each implies is in [`decisions.md`](decisions.md). The rest of this
> sheet is the text on which the author decided, unchanged. The author's steps are now in [`release-checklist.md`](release-checklist.md).

**Nothing urgent.** No password or key was found, and nothing found has to be removed for security.

**Why this order.** Deleting a file today does not delete its old versions: whoever opens the repository can read all of its past. So
whatever must stay private (questions 1 to 3) can only be kept out by publishing a *new* repository, which is question 4. Everything is prepared
while the repository is still private. Making it public is the last step, and it cannot be undone: others can copy it at once.

**Recommended path.** Get the organisation's yes on AlphaPulse (1), confirm who wrote the review plan (2), get Binance's answer on four
files (3), then plan to open this repository as it is (4), with its pull requests and logs (5, 6), choose the licences (7), and
open at release, after your approval of the paper (8). If an answer to 1, 2 or 3 is "must stay private", or you do not want your
personal e-mail to be public, the choice in 4 becomes D.

## 1. May the AlphaPulse material be public?

AlphaPulse belongs to the organisation, so the organisation must agree. It concerns: three copied files (the simulator, the baseline strategies,
one result file); our rewritten versions of the first two, and the market parameters taken from them; the folder `v1/` (33 files: drafts, PDFs,
scripts); and the trained models and simulated results in the releases, which were made with that simulator. Ask two things: may we **publish** it on
GitHub (whose terms let others copy it there and let GitHub use it to train its AI), and may others **reuse** it (needed in 7)?

| Option | What it makes public, or breaks | Work, and who |
|---|---|---|
| **A. Yes, all of it** | A simple market simulator, textbook strategies, the v1 drafts with an older company e-mail address. Nothing breaks | You get the organisation's yes and record it in `docs/decisions.md` |
| B. Yes, except some of it (for example the v1 drafts, or the original files but not our versions) | Needs a new repository (4D). Without `v1/`, readers can compare v2 with v1 only on SSRN. Without the original files, the checks of the v1 tables stop working | You say which; an agent prepares it |
| C. No | Needs a new repository. The new experiments are built on the rewritten simulator: their code no longer runs, and the releases need the same decision. The paper must say so | You decide; an agent prepares it and edits the paper |

**Recommendation: A.** The paper rests on these files and says that the repository holds them.

## 2. Who wrote the review plan, and do they agree?

`docs/review/2026-12-17-revision-plan-v2.md` was written by a person. The repository does not say who.

| Option | What it makes public, or breaks | Work, and who |
|---|---|---|
| **A. You wrote it, or the writer agrees** to its publication on GitHub | A severe review of v1, in Italian. Nothing breaks | You confirm; if it is someone else, ask them, and ask whether they want to be named |
| B. The writer does not agree | Needs a new repository without it. The documents that cite the plan point to nothing | An agent prepares it |

**Recommendation: A**, with the answer written in `docs/decisions.md`. Only you can answer this.

## 3. The results computed from Binance data

Binance's terms cover its data archive and what is calculated from it. They allow **non-commercial use only**. Works derived from the data
that we pass on need credit to "Binance Vision" and Binance's own licence (CC BY-NC-SA 4.0: reuse with credit, not commercially, under the same
licence). Free, non-commercial publication of summary figures is allowed, so the tables in the paper are the easy part. Passing on the data, or series
derived from them, as a feed is not allowed, even for free.

- **The four files in doubt** are the detailed results ("ledgers") of studies E1, E4 (two) and E5. They hold daily series, among them the daily
  return of simply holding Bitcoin, and Ether in E1. A reader can rebuild much of the price history from them.
- **First establish that the research is non-commercial.** The terms allow academic and non-commercial open research, and the organisation
  builds trading systems. That alone does not decide it. What counts is whether the data or results serve a product, clients or sales.
  Commercial use needs a written agreement with Binance.

| Option | What it makes public, or breaks | Work, and who |
|---|---|---|
| **A. Ask Binance first; publish the four files only after a clear yes** | With a yes: everything stays checkable. No answer, or an unclear one, means B or waiting | You write to data.licensing@binance.com (what the research is, what the company does, the four files, our lists of source files, the use of AI services); an agent drafts the letter and adds the notices |
| B. Leave the four files out | Needs a new repository. Tables 8 and 9 of the paper can no longer be checked from it, and the one-command check and some tests fail until they are adapted | An agent prepares it and edits the README and the paper |
| C. Publish without asking | A licence notice does not make a forbidden download allowed. You carry the risk | An agent adds the notices |

**Recommendation: A.** One letter now is cheaper than withdrawing files later.

## 4. Your personal e-mail, and which history to publish

Every saved change (a "commit") carries its author's address: your personal one in **147**, your work one in 49. Each commit also has an
identifier. The paper cites one commit and two tags (names given to a commit); 158 files cite 70 commits, among them the records that say which
code produced which result. Those records are frozen evidence and must not be edited. (The letters are those of the audit; E is new.)

| Option | What it makes public, or breaks | Work, and who |
|---|---|---|
| **A. This repository, as it is** | Your personal e-mail, for good, and all of the past: old logs, pull requests, the full name of one internal server. Every link that works today keeps working (48 of the 92 rows of the HRL search's ledger already name commits that no longer exist; the README says so). Readers can see when rules and results were recorded | You switch the visibility |
| B. Rewrite the past inside this repository | Does **not** reliably hide the address: GitHub keeps the old commits under 74 pull requests. The citations break anyway | Not worth doing |
| C. New repository with only today's files | Hides the past. The cited commits and tags lead nowhere, the dates of rules and results are gone from view, and most stored runs can no longer be recomputed, because the older versions of the code are missing | An agent prepares it, copies the approved ones of the 12 releases (2.9 GB) and edits the paper and the README. You keep this repository private as the archive |
| D. New repository with a cleaned copy of the past | Hides the address and any file you exclude. Nearly every commit gets a new identifier. The records keep the old ones, and we publish a table from old to new. Pull requests and issues stay behind | As C, plus the table, new tags, and a test of what can still be recomputed |
| E. New repository with the same past, unchanged | Your e-mail is public, as in A, and every identifier still works. Only the pull requests, issues and other GitHub pages stay private | As C, without editing the citations |

**Recommendation: A, if you accept that the address becomes public.** The value of this repository is that its numbers can be traced, and A keeps
the most of that. If you do not accept the address, or something in 1 to 3 must stay out, take **D**, not C. If only the pull requests trouble you, take E.

## 5. The texts of the pull requests (only with 4A)

42 of 74 contain the full instructions given to the AI agents, with the name of an internal machine. There are no secrets in them. They are
frank, for example about wanting a positive result; the search's own documents say that too. The comments become public as well.

| Option | What it makes public, or breaks | Work, and who |
|---|---|---|
| **A. Leave them** | How the work was really done. This backs the paper's statement on AI use, whose record refers to these pull requests | None |
| B. Shorten them | GitHub keeps the old text visible until each old version is deleted too | An agent can edit the 42 texts; the deletions may have to be done by hand on the site |
| C. Keep them private | Outsiders cannot check the AI-use record against them | Choose 4E. GitHub also has an "archive" function that hides a pull request; whether it works on merged ones is not verified |

**Recommendation: A.** Read two or three first (#46, #62 and #86 are typical) to be sure that you are comfortable with them.

## 6. Technical traces in the logs

Identifiers of rented machines that were shut down, internal machine names, folder paths (one with your login name), the address of one rented
machine, and, in 18 logs, the balance of the account with the GPU provider on that day (about $100 to $200). None of these gives access to anything.

| Option | What it makes public, or breaks | Work, and who |
|---|---|---|
| **A. Leave them** | The traces above. The logs stay exactly as they were produced | None |
| B. Blank them out in a new commit | With 4A or 4E the old versions stay readable, so little is gained, and the logs are no longer the originals | An agent |
| C. Blank them out in a new repository (4C or 4D) | Removes them, if every kept version is treated. The altered logs must be marked as such; the originals stay in the private archive | An agent, together with 4 |

**Recommendation: A with 4A or 4E. With 4C or 4D, C for the balance and your login name only.** The program that printed the balance is already fixed.

## 7. Licences

Without a licence, others may read the repository and copy it within GitHub, but not reuse it. A licence cannot be taken back from those who
already use it. First establish **who holds the rights** to each part, you or the organisation (this depends on your contract): that name goes in the file.

| Part | Options | Recommendation | What it must leave out |
|---|---|---|---|
| Code | Apache-2.0; MIT; none | **Apache-2.0**: free reuse with the notice kept, and contributors also allow the use of their own patents on it | The three AlphaPulse copies, our rewritten versions and `v1/`, unless the organisation says yes to reuse in 1. Without the rewritten versions others cannot reuse the main experiments |
| The paper | arXiv's basic licence (arXiv may distribute it, you keep all other rights); CC BY 4.0 (free reuse with credit); CC BY-NC-SA 4.0 | **arXiv's basic licence; on SSRN, no Creative Commons licence.** You can be more generous in a later version, not less. Say in the paper which tables come from Binance data, with the credit | Tables from Binance data, if a freer licence is chosen |
| Documents in the repository | the same Creative Commons choices; none | **None for now**, for the same reason | The review plan, if someone else wrote it |
| Our simulated results | CC BY 4.0; CC0 (no conditions); none | **CC BY 4.0**, if the organisation agrees in 1 | Everything calculated from Binance data |
| Results from Binance data | CC BY-NC-SA 4.0 with credit; leave out | **CC BY-NC-SA 4.0**, naming "Binance Vision", with links to the source and the licence, and a note of what we changed. It is the safe choice; whether each table strictly needs it is not settled | – |
| U.S. Treasury rate files | – | **Name the source, claim nothing** | – |

The choice on arXiv is final for each version. SSRN does not list CC BY-NC-SA, and a Creative Commons licence chosen there is permanent; check
which one v1 has today. An agent can write the licence files and the list of exceptions once you have chosen; you approve them.

## 8. Open before or after your approval of the paper?

On 2026-12-21 you decided to open at release, after this check. Option B would change that.

| Option | What it makes public, or breaks | Work, and who |
|---|---|---|
| **A. After** you have read and approved the paper, the errata and the AI-use statement | A finished state. Nothing breaks | Your reading, which is needed anyway, and the rest of `docs/release-checklist.md` |
| B. Before | Drafts marked "not approved" and a paper that says that the repository is private. Errors found later are corrected in public. Answers to 1 to 7 are needed all the same | You switch the visibility; an agent corrects that sentence |

**Recommendation: A.** Before the day, an agent corrects the sentence in the paper (§9.7) and the README, and repeats the scan on the final state. On
the day, you switch the visibility; the 12 releases become readable at that moment, even those marked "pre-release".
**On SSRN, "Revise" does not keep the v1 PDF.** If v1 should stay readable there, post v2 as a separate paper and ask SSRN to group the two versions. This
matters most if `v1/` is left out in 1.

## Your answers

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Recommended | A | A | A | A (else D) | A | A (C with 4D) | see table | A |
| Yours (2026-12-22) | A | A: the author wrote it | **C** | A | A | A (follows from 4; not asked separately) | as recommended; code and results belong to AIgen Solutions S.r.l. | A |

Write them in `docs/decisions.md` with the date. After that an agent can prepare everything except the steps marked "you".
