# Public-release audit of the repository

| | |
|---|---|
| Date | 2026-12-21 |
| Repository | `AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper` (private, no licence file, 0 forks) |
| Commit audited | `c34870716be8646dd9eeb1a4c58f4abbe9e53342` (`origin/v2` = local `HEAD` when the audit started) |
| Refs scanned | `origin/v2` `c348707`, `origin/main` `4feb25d`, `origin/data/m1-campaign` `660c9cd`, `origin/data/m1-pilot-val` `7a0bc9b`; tags `v1-ssrn-5458097` `4feb25d`, `m1-protocol-frozen` `a171847`, `m1-campaign-2026-12-18` `badeef6`; 7 local `oracle/*` branches; the 31 `refs/pull/*/head` on GitHub (fetched into a temporary namespace, deleted afterwards) |
| Objects | 139 commits on the remote (107 non-merge, 32 merge), 1,028 distinct blobs, pack 57 MB. Every commit of `refs/pull/*` is also reachable from `origin/*` or a tag: the pull refs add no object. |
| GitHub content | 31 pull requests (all merged), 13 issues, 4 issue comments, 48 review comments, 10 reviews (no body), 0 commit comments, 1 release with 4 assets, 134 Actions runs (not scanned, see Limits) |
| Concurrent work | The change that adds this file committed on its branch while the audit ran (not yet pushed then). Those commits were scanned afterwards with the same tools; no finding. |

This document reports; it decides nothing. Visibility, licence and history are the owner's decisions.

> **Updated on 2026-12-22**: the section "[Update of 2026-12-22](#update-of-2026-12-22)" at the end covers everything
> added since and can be read alone. The text from here to that section is the record of 2026-12-21, unchanged. The open
> decisions, in plain words, are in [`public-release-decisions.md`](public-release-decisions.md).
>
> **Decided on 2026-12-22**: the author answered all eight questions ([`decisions.md`](decisions.md)). In the two tables of third-party
> files, the rows that the answers settle carry a mark in bold brackets, "Resolved 2026-12-22". The marks, this paragraph and the closing section, "[After the
> author's decisions](#after-the-authors-decisions-2026-12-22)", are the only additions; no other text is changed.

## Method

- **Secret scanner:** gitleaks 8.30.1, official release binary (checksum verified against the release's
  `checksums.txt`), run in a temporary directory outside the repository:
  `gitleaks git --log-opts=--all` over every ref (107 non-merge commits; merge commits carry no new
  content here), `gitleaks dir` over the working tree, and `gitleaks dir --max-archive-depth 2` over the
  downloaded release assets. Result: **no leaks found** in any of the three.
- **Regex scan of every blob** (all 1,028, all versions, `.gz` members decompressed, pickles read as
  bytes without loading) for: private keys, AWS/GCP/Azure keys, GitHub/OpenAI/Anthropic/HF/Slack/Discord
  tokens, credentials in URLs, `password`/`secret`/`api_key`/`token` assignments, RunPod and Binance key
  names, kubeconfig and `known_hosts` markers, ssh/scp commands, e-mail addresses, `/home/<user>`,
  `/root`, `/tmp` paths, `*.aigensolutions.it`, node names (`s0N`, `runner`), IPv4 addresses, host:port,
  phone numbers, `oracle` task/branch markers, cost/billing strings, `.env` file names.
- **Commit metadata and messages** of all commits (author, committer, trailers, signatures).
- **GitHub text** via `gh`: PR titles, bodies and head branch names, issues, issue comments, review
  comments, reviews, labels, events.
- **Release assets:** downloaded into a fresh `mktemp -d /tmp/relaudit.XXXX` directory, verified
  against `results/m1/m1-campaign-raw-SHA256SUMS` (all three OK; the release's own `SHA256SUMS` is
  identical to the committed file), members listed, read with `tarfile` under `python3 -I` without
  extraction or execution; pickles inspected with `pickletools.genops` (opcodes only, never
  unpickled). The directory was deleted afterwards.
- **PDFs** in `v1/`: `pdfinfo` metadata, `pdftotext` text and `strings`.
- No repository content was sent to any external service.

## Summary

- **No credential was found** in any commit, ref, pull ref, PR/issue text or release asset. The one
  scanner hit (`RUNPOD_API_KEY` in a committed `.pyc`) is the variable name; the key is read from a
  local file at run time.
- **Blocker for publication as is (a decision, not a leak):** the repository holds verbatim copies of
  files from the private AlphaPulse repository (simulator, result file, baselines), JAX ports of them,
  and `v1/`, which came from AlphaPulse via the private `research-papers` repository. Publishing them
  is the organisation's decision, and it has not been recorded.
- **Should fix before opening (infrastructure and personal data, none secret):**
  - commit metadata: 97 remote commits carry the author's personal webmail address, 11 the author's work address;
  - 30 of 31 PR bodies end with an orchestration footer: task UUID, agent model and internal node
    name (`s01`, `s02`, `s03`); the same 30 bodies hold the full internal agent brief;
  - launch logs and scripts hold the RunPod account balance, about 35 pod IDs, one pod IP and SSH
    port, and absolute paths of the agent hosts, including the author's local user name;
  - one compiled `.pyc` lives in the history (tag `m1-campaign-2026-12-18`, branch
    `data/m1-campaign`).
- **History:** nothing found requires a rewrite for security reasons. A rewrite or a clean snapshot
  is needed **only if** the owner wants to remove the personal e-mail from the commit metadata or the
  AlphaPulse files from the history. Either one orphans the 28 commits of this repository cited in 46
  files, the tags and the per-row commit fields of the ledgers.
- **Licence:** none exists. The options for code, text and data are listed below. Files from
  AlphaPulse and data derived from Binance or the US Treasury cannot be relicensed by this repository
  alone.

## Findings by category

### 1. Secrets and credentials

| Finding | Location | Assessment |
|---|---|---|
| gitleaks over all refs, working tree, release assets | – | no leaks found |
| `RUNPOD_API_KEY` string | `tools/__pycache__/runpod_run.cpython-314.pyc` (blob `9e6af062`), added in `badeef6`; only in tag `m1-campaign-2026-12-18` and branch `data/m1-campaign`, not in `v2` | **false positive**: the variable name. `tools/runpod_run.py:20` reads the key from `~/.config/runpod/env`; no key value was found anywhere. The `.pyc` is a build artifact (Python 3.14) and should not be published (see section 6). |
| `password`/`pass:` hits | `manuscript/paper.tex`, `v1/*.tex`, `experiments/xl/README.md`, `experiments/xl/tests/test_market.py` | **false positives**: LaTeX text ("Pass:") and Python `pass` statements |
| `secret`/`token`/`api_key` assignments, private keys, cloud keys, vendor tokens, webhook URLs, credentials in URLs, `.env` files, kubeconfig, `known_hosts` | all blobs | none |
| SSH options | `tools/runpod_run.py:27` | `StrictHostKeyChecking=no`, `UserKnownHostsFile=/dev/null`. Not a secret; a reader may object to it as practice. Note only. |
| Pickle files | 60 in `HEAD` (`results/m1/pilot-val*/raw/*.pkl`), 420 in the release assets | Opcode inspection shows only `numpy._core.multiarray._reconstruct` and `numpy.ndarray`, no other global. Pickle is unsafe to load from an untrusted source; a public repo may want a note in the README or a safer format. Note only. |

### 2. Personal data

| Finding | Location | Assessment |
|---|---|---|
| Commit identities | all refs | 3 author identities: the author with a personal webmail address (97 remote commits), the author with the work address at `aigensolutions.it` (11), `oracle-aigen[bot]` with a GitHub noreply address (31 merges). Committers: the same two human addresses plus GitHub's noreply (31 web merges). Trailers: `Co-Authored-By` Claude Opus 5.5 / Sonnet 5.5 at an Anthropic noreply address (66). 108 commits unsigned, 31 signed by GitHub. **The personal address becomes public with the history.** |
| Work e-mail address in the author block | `manuscript/paper.tex` (current and 28 earlier versions), `v1/paper_overleaf_safe.tex`, `v1/paper_overleaf_safe.pdf` | Intended contact address of a paper; it is already on SSRN. Note only. |
| Older e-mail address at another company domain | `v1/paper.md`, 12 of the `v1/*.tex`/`.bak` files, `v1/tools/create_comprehensive_latex.py`, `v1/paper_final.pdf`, `v1/paper_clean_v2.pdf` | Historical record; `v1/` must not be edited (project rule). If the address is not to be public, only a history rewrite or a snapshot without these files removes it. Should fix or accept. |
| Local user name in an absolute path | `results/edge/e4/run_attempt1.log:71` (`/home/<local user>/.oracle/worktrees/<uuid>/…`) | Reveals the author's workstation login and the orchestrator's directory layout. Should fix. |
| GitHub logins | PR/issue authors: the author's personal login, `oracle-aigen[bot]`, `github-code-quality[bot]` | Public by nature once the repo is public. Note. |
| Names of other people | – | None found other than cited authors in the bibliography and the model vendors. Heuristic check only (see Limits). |
| Phone numbers | – | none |

### 3. Internal hosts, paths, infrastructure

| Finding | Location | Count | Assessment |
|---|---|---|---|
| Orchestrator footer with node name | PR bodies #14–#44 except #35: "ORACLE task `<uuid>` · attempt 1 · <agent> (<model>) on node `s0N`" | 30 PRs; `s01` 15, `s03` 10, `s02` 5; PR #37 also names `s02`, `s03` in the text | Internal node names, task ids and agent/model per task. **Should fix** (PR bodies are editable; see section 6 on edit history). |
| Full internal agent briefs | the same 30 PR bodies ("Read first", "Rules shared with the other review tasks running in parallel", "PR title:", "Before the PR: git fetch…") | 30 | Internal process text. Not secret; reveals the working method, which `docs/ai-use-statement-draft.md` discloses anyway. Owner's call. |
| Branch names `oracle/<slug>-<id>` | 31 merge commit messages, PR head names, `results/m1/smoke-2026-12-17{,-recurrent-eoa}/config.json:67` | 31 + 2 | Names the internal orchestrator. Note. |
| Labels `oracle:auto-merge`, `oracle:merge-blocked`, `needs-alphapulse-code`; bot comment on PR #16 | GitHub | – | Note. |
| Agent job directory on a host | `tools/campaign.sh:6`, `tools/campaign_packed.sh:6` (`cd /home/ubuntu/.claude/jobs/<id>/tmp/frozen`), `results/m1/campaign-launch-logs/campaign-primary-attempt1.log` (5 lines), `…/failed-attempts/…-cost0.5-b-s3-r1.launcher.log:3` | 4 files | Host path of the run machine. The scripts do not run elsewhere as written. Should fix (parametrise, or note). |
| Orchestrator worktree path on a host | `results/edge/e5/run_attempt1.log:59–63`, `results/edge/e5/run_attempt2.log` (`/home/ubuntu/oracle-data/worktrees/<uuid>/…`) | 2 files | Same class. Should fix or accept as raw logs. |
| RunPod pod IDs | `results/m1/campaign-launch-logs/**` (`deployed {'id': '10gz…', 'costPerHr': 0.89, 'cloud': 'SECURE'}`) | ~35 distinct, 18 files | Pods are terminated; an ID alone grants nothing. Note. |
| Pod public IP and SSH port | `results/m1/campaign-launch-logs/failed-attempts/m1-campaign-2026-12-18-cost0.5-b-s3-r1.launcher.log:3` (`root@211.…`, port `56…`) | 1 | Terminated community pod. Low risk. Note. |
| RunPod account balance and spend | every launcher log: "spent $…; balance $…" (balance between about $100 and $200); printed by `tools/runpod_run.py:200` | 18 logs | **Billing data of the organisation's account.** Should fix (redact in logs, stop printing the balance) or accept. Campaign costs in docs (`docs/m1-sizing.md`, PR #23, #33, #34) are research cost estimates, not account data. |
| RunPod account GPU cap | `results/m1/CAMPAIGN-2026-12-18.md`, PR #37 ("16-GPU account cap") | – | Account property. Note. |
| `*.aigensolutions.it` hosts, `runner.*`, `s04`, CI runner labels, internal URLs | all blobs, commit messages | 0 | Only the e-mail domain. `runner` hits are the experiment "runner" scripts (false positives); `S01`/`s06`/`S07` hits are bytes inside pickles (false positives). |
| IPv4 hits | `experiments/*/uv.lock` (version numbers), `tools/test_runpod_run.py` (`1.2.3.4`, test fixture) | – | false positives |
| Container paths `/root/…` | `results/m1/*/logs/campaign.log`, failed-attempt logs, `tools/runpod_run.py` | – | Paths inside pods. Harmless. |
| Release tar member owner | all 3 assets: `ubuntu/ubuntu` | 483 members | Harmless. |
| Links to private repositories | `README.md`, `checks/execution_units.py:7`, `docs/m2-regimes.md`, `experiments/m1/reference/README.md` (AlphaPulse, research-papers: both private) | 5 links | Dead for outside readers. Note; `docs/release-checklist.md` item 4 already says so. |

### 4. Release assets (`m1-campaign-2026-12-18`, pre-release)

| Asset | Size | Checksum | Content | Findings |
|---|---|---|---|---|
| `m1-campaign-2026-12-18-raw.tar.gz` | 145.4 MB | OK | 161 entries: 140 `.pkl`, 20 `throughput_a_shardN.json`, 1 dir | none |
| `m1-campaign-2026-12-18-cost0.5-raw.tar.gz` | 145.4 MB | OK | same layout | none |
| `m1-campaign-2026-12-18-cost2-raw.tar.gz` | 141.7 MB | OK | same layout | none |
| `SHA256SUMS` | 314 B | identical to `results/m1/m1-campaign-raw-SHA256SUMS` | – | – |

The regex scan hit only e-mail-shaped byte sequences inside pickles (false positives). The JSON
members hold timings and throughput only. Release assets become public with the repository.

### 5. Size

Largest blobs in the history (all are also in `HEAD` except older versions of the same paths):
`experiments/data/manifest_perp.json` 7.4 MB, `experiments/data/manifest.json` 7.2 MB,
`results/edge/e1/ledger.jsonl.gz` 6.0 MB, `results/edge/e4/ledger.jsonl.gz` 5.8 MB,
`results/edge/e5/ledger.jsonl.gz` 1.7 MB, `results/edge/e4/diag_markfill/ledger.jsonl.gz` 1.7 MB,
then pilot pickles of 0.75–1.13 MB and `per_seed.json` files of 0.78 MB. Pack size 57 MB. No size
problem for GitHub; the 430 MB of raw outputs are release assets, not blobs.

## Third-party and AlphaPulse files

| Path (current tree) | What it is | Origin | Redistribution question |
|---|---|---|---|
| `checks/data/alphapulse_market_simulator_7e29554d.py` | v1 simulator, verbatim | AlphaPulse (private, organisation-owned) `…/simulation/market_simulator.py` @ `7e29554d` | Publishing AlphaPulse code is the organisation's decision; no licence covers it. **[Resolved 2026-12-22: may be published and reused, the author confirms that the organisation agrees; `decisions.md`, answer 1.]** |
| `checks/data/alphapulse_results_20250906_133138.json` | v1 result file, verbatim | AlphaPulse @ `7e29554d` | same **[Resolved 2026-12-22: may be published and reused, the author confirms that the organisation agrees; `decisions.md`, answer 1.]** |
| `experiments/m1/reference/alphapulse_baselines_7e29554d.py` | v1 baseline strategies, verbatim | AlphaPulse `…/experiments/baselines.py` @ `7e29554d` | same **[Resolved 2026-12-22: may be published and reused, the author confirms that the organisation agrees; `decisions.md`, answer 1.]** |
| `experiments/m1/m1/simulator.py`, `experiments/m1/m1/baselines.py` (and `experiments/xl/` code that imports them) | JAX ports reproducing the AlphaPulse simulator and baselines | written here, derived from the AlphaPulse files | Derived works of AlphaPulse code: same decision applies. **[Resolved 2026-12-22: may be published and reused, the author confirms that the organisation agrees; `decisions.md`, answer 1.]** |
| `v1/` (33 files: `.tex`, `.bak*`, `paper.md`, 5 PDFs, `v1/tools/*.py`, `README.md` in Italian) | The v1 paper material and its conversion scripts | `research-papers` @ `6d70d33` (private) ← `AlphaPulse/docs/paper` (private) | Organisation's decision (AlphaPulse material). The SSRN PDF is already public on SSRN; whether SSRN's terms restrict re-posting is **unverified** (author copyright is usually retained on SSRN, not checked here). **[Resolved 2026-12-22: may be published and reused, the author confirms that the organisation agrees; `decisions.md`, answer 1.]** |
| `docs/review/2026-12-17-revision-plan-v2.md` | The adversarial review that drives v2 (Italian) | written by a person, per `docs/ai-use-statement-draft.md:52`; the author is not named | If the reviewer is not the author, publishing it needs the reviewer's consent. Owner to confirm. **[Resolved 2026-12-22: written by the author; `decisions.md`, answer 2.]** |
| `docs/edge-review-agy.md` | Review generated by Gemini 4 Carbon (via `agy`) | model output | Vendor terms on outputs (generally assigned to the user) **unverified**; copyright status of model output is unsettled. Disclosed in the AI-use statement. |
| `docs/edge-review-codex.md`, `docs/m1-gpu-sizing-review-codex.md`, `docs/autoresearch-review-1.md` | Reviews generated by Codex (gpt-6.3-astra) | model output | same |
| Most other code and docs | written in this repository, largely by Claude models (Co-Authored-By trailers) | model output under the author's direction | same note on vendor terms |
| `experiments/data/riskfree/*.csv` (55 files) and `manifest.json` | Daily Treasury Bill Rates, monthly CSV downloads, verbatim | U.S. Department of the Treasury, `home.treasury.gov` | Works of the US federal government are generally public domain in the US (17 U.S.C. §105); the site's terms were **not checked**. |
| `results/edge/e1/`, `e4/`, `e5/` ledgers (`*.jsonl.gz`), `results/edge/trials.json`, `checks/basis_audit*.{out,json}`, `checks/e*_stats.out` | Results computed from Binance data; the E4/E5 ledgers carry per-block aggregated funding-rate series and BTC price moves | derived from `data.binance.vision` (spot klines, USDⓈ-M funding/premium/mark data) | Binance's terms for the public data archive were **not checked**. No raw kline file is committed; the ledgers hold derived series. Owner to check the archive's terms before attaching any licence to these files. |
| `experiments/data/manifest.json`, `manifest_perp.json`, `checks/basis_audit_manifest.json`, `universe.json`, `perp_universe.json`, `gap_audit.json` | File lists, checksums, symbol lists of the Binance archive | derived from `data.binance.vision` listings | Facts/metadata; same terms question, lower weight. |
| `experiments/*/uv.lock` | Dependency pins | PyPI metadata | Not vendored code; dependency licences apply at install time. |
| Fonts, images, PDFs of other authors | – | – | None committed. |

## What should not be published as it stands

1. **AlphaPulse files and their ports, and `v1/`**, until the organisation decides to publish them (or
   to keep them private, in which case they must leave the public tree and, to be fully gone, the
   history).
2. **The personal e-mail address in commit metadata** (97 remote commits), unless the author accepts it.
   Only a rewrite or a snapshot removes it; a `.mailmap` changes the display in `git log`, not the
   objects, and GitHub ignores it.
3. **PR bodies with the orchestrator footer and internal node names** (30 PRs). Editing a PR body on
   GitHub keeps an edit history that readers of a public repo can open; deleting a revision from the
   history is possible per revision in the web UI (behaviour to re-check at the time).
4. **RunPod account balance and spend lines** in 18 launcher logs, and the printing of the balance in
   `tools/runpod_run.py:200`.
5. **Host paths** with the local user name and agent job directories: `results/edge/e4/run_attempt1.log`,
   `results/edge/e5/run_attempt{1,2}.log`, `tools/campaign{,_packed}.sh`, two launch logs.
6. **`tools/__pycache__/runpod_run.cpython-314.pyc`** (history only: tag `m1-campaign-2026-12-18`,
   branch `data/m1-campaign`): a build artifact. No secret inside.
7. **Drafts marked as not approved:** `docs/ai-use-statement-draft.md` (status "approval pending"),
   and the README's "Status: not released". They can be public as drafts, but the owner should decide
   whether the repository opens before or after the approvals in `docs/release-checklist.md`.
8. **Agent instructions:** `CLAUDE.md` (project rules for agents). Harmless; listed for completeness.

Items 4–6 can be fixed forward by a commit, but the old blobs stay in the history unless it is
rewritten or replaced by a snapshot.

## History: open as is, or a clean snapshot

Facts that constrain the choice:

- 28 commits of this repository are cited by hash in 46 files (docs, results, checks, `README.md`
  with 11 hashes; `manuscript/paper.tex` cites `f5ac560` and the tags `m1-protocol-frozen` and
  `m1-campaign-2026-12-18`). Three cited commits (`90d88e8`, `5ac07f5`, `660c9cd`) exist only on branch
  `data/m1-campaign`.
- Every row of the edge ledgers and every `run.json` records `prereg_commit`/`runner_commit`; the
  campaign configs record commits and branch names. A rewrite would leave these fields pointing to
  commits that no longer exist in the public repository, and the files cannot be changed without
  changing the "frozen" evidence.
- `7e29554d` and `548d622c` are AlphaPulse commits; `6d70d33` is a `research-papers` commit. They are
  unresolvable for outsiders under every option while those repositories stay private.
- GitHub keeps `refs/pull/*/head` for every PR and they cannot be deleted or force-pushed by users.
  After a force-push in the same repository the old commits stay reachable through the PR pages and
  `git fetch origin refs/pull/*` (removal needs GitHub Support).

| Option | What happens | Consequences |
|---|---|---|
| **A. Open as is** (optionally after forward-fix commits for items 4–6 and edited PR bodies) | Visibility switched to public | All hashes, tags, PRs, issues, release keep working. Everything in the history becomes public: the personal e-mail in metadata, the AlphaPulse files, the `.pyc`, the balance lines in old blobs. PR body edit histories are public. |
| **B. Rewrite in place** (`git filter-repo` with a mailmap and path removals, force-push all branches and tags) | New hashes for every commit after the first changed one | 28 cited commits, the 2 tags in the paper and README, the ledgers, `run.json` and campaign configs all go stale; the paper and docs must be updated and the frozen evidence would cite dead commits. The old objects **remain reachable through the 31 `refs/pull/*`** on GitHub, so the rewrite does not by itself remove the e-mail or the AlphaPulse files from what becomes public. The release must be re-pointed to the new tag commit. |
| **C. New public repository from one squashed tree** (the current tree after forward fixes, one commit) | Private repository kept as the archive | Clean metadata (one identity of the owner's choice), no PR footers, no history blobs. All commit citations orphaned for outsiders: the paper's "commit X produced the numbers" becomes unverifiable unless the citations are mapped (e.g. "private repository, commit X") or the private repository is opened later. No PRs, issues, review comments or release are carried over; the 430 MB assets must be re-uploaded. The project rule "never edit `v1/`" is unaffected if `v1/` is copied or deliberately left out. |
| **D. New public repository with a curated history** (e.g. filter-repo into a new repository, without refs/pull) | New hashes, no PR refs | Removes the old objects from public view (unlike B). Same citation breakage as B; PRs and issues are not carried over, as in C. |

## Licence options

No licence file exists. Without one, all rights are reserved: making the repository public grants
only what GitHub's Terms of Service give other users (viewing and forking within GitHub), not the
right to reuse, modify or redistribute. The choice belongs to the author and the organisation; none
is made here. Code, text and data can carry different licences (state the split in `README.md` and,
where useful, SPDX headers).

### Code (`checks/`, `experiments/`, `tools/`)

| Licence | Permits | Patent grant | Conditions | Notes |
|---|---|---|---|---|
| MIT | use, modify, redistribute, sublicense, commercial use | none explicit | keep the copyright and licence notice | shortest; widest reuse |
| Apache-2.0 | same | **explicit** patent licence, terminated on patent litigation | notice, `NOTICE` file if any, state changes | compatible with GPL-3.0 (one way), not with GPL-2.0 |
| BSD-3-Clause | same as MIT | none explicit | notice; no use of names for endorsement | |
| GPL-3.0 | same, but derivatives distributed must be GPL-3.0 with source | implicit patent licence | copyleft | limits reuse in proprietary code, including the organisation's own private code if it ever imports public GPL code |

### Text (`manuscript/`, `docs/`, `README.md`)

| Licence | Permits | Attribution | Notes |
|---|---|---|---|
| CC BY 4.0 | copy, adapt, commercial use | required | default for open-access papers; offered by arXiv |
| CC BY-SA 4.0 | same, adaptations under the same licence | required | offered by arXiv |
| CC BY-NC-ND 4.0 | copy unchanged, non-commercial only | required | most restrictive CC; offered by arXiv |
| All rights reserved | nothing beyond law and GitHub ToS | – | compatible with arXiv's non-exclusive distribution licence |

### Data and results (`results/`, `checks/*.out`, `experiments/data/*.json`)

| Licence | Permits | Notes |
|---|---|---|
| CC BY 4.0 | reuse with attribution | |
| CC0 1.0 | waiver to the extent possible; no conditions | common for research data; maximises reuse |

### Constraints that apply whatever is chosen

- **arXiv** (as last known; **re-check the list on arXiv's site at submission**): arXiv's non-exclusive
  distribution licence, CC BY 4.0, CC BY-SA 4.0, CC BY-NC-SA 4.0, CC BY-NC-ND 4.0, CC0. A CC licence on the
  arXiv version cannot be withdrawn for copies already made. The repository's text licence should not
  be narrower than the one chosen on arXiv for the same text, or the two will conflict for readers.
- **SSRN:** v1 is on SSRN. Whether SSRN's terms allow or restrict re-posting the v1 PDF and posting a
  v2 under a CC licence is **unverified** here.
- **AlphaPulse files and the ports** (table above): a licence in this repository does not cover them
  unless the organisation, which owns AlphaPulse, decides so explicitly. Otherwise they need a carve-out
  ("not covered by the licence of this repository") or removal.
- **Binance-derived data:** governed by Binance's terms for the public data archive (not checked).
  Licensing derived ledgers as CC BY or CC0 presumes those terms allow it.
- **US Treasury CSVs:** generally public domain in the US; a CC0 or CC BY label adds nothing for them
  and should not claim ownership.
- **Model-generated text:** vendor terms (Anthropic, OpenAI, Google) on outputs were not checked; the
  AI-use statement already discloses the models.

## What the author must decide or do

1. Decide whether AlphaPulse material (3 verbatim files, the JAX ports, `v1/`) may be published.
   Record the decision in `docs/decisions.md`.
2. Decide whether the personal e-mail in 97 remote commits may be public. If not, option A is excluded.
3. Choose option A, B, C or D for the history (table above). If B or D, plan the update of 28 cited
   commits, the tags, and the frozen ledgers' and configs' commit fields; if C, plan how the
   paper cites commits of a private archive.
4. Edit or accept the 30 PR bodies with the orchestrator footer and internal briefs; decide on the edit
   history.
5. Remove or redact the RunPod balance lines and stop printing the balance; parametrise the host paths in
   `tools/campaign{,_packed}.sh`; decide on host paths in raw logs.
6. Confirm who wrote `docs/review/2026-12-17-revision-plan-v2.md` and whether it may be published.
7. Check the Binance data-archive terms and SSRN's terms.
8. Choose licences for code, text and data (or none), and add the carve-outs for third-party and
   AlphaPulse files.
9. Decide whether to open before or after the approvals still open in `docs/release-checklist.md`
   (manuscript, errata, AI-use statement).

## Limits of this audit

- **Pickles were not unpickled.** Their opcodes and byte strings were scanned; numeric arrays could hide
  nothing readable, but this is not proof of absence.
- **PDFs:** text extracted with `pdftotext` and `strings`; embedded images and fonts were not inspected.
- **Names of people:** checked with simple patterns (titles, acknowledgements, logins); no named-entity
  pass over all text.
- **Actions run logs** (134 runs: CodeQL, Code Quality, Dependabot graph updates, all on GitHub-hosted
  `ubuntu-latest`) become visible when the repository is public; they were not downloaded or scanned.
  No workflow file exists in the repository.
- **Code-scanning and Dependabot alerts, repository settings, Actions secrets, deploy keys, webhooks,
  projects** (`has_projects` is true) were not inspected. The wiki is enabled but has no content
  (`.wiki.git` not found).
- **Edited PR/issue text:** only current bodies were scanned; earlier revisions in GitHub's edit history
  were not.
- **The commits of this change** were made during the audit and scanned afterwards; uncommitted
  changes in the working tree at the end of the audit were only grep-checked.
- **Legal points** (SSRN, Binance, Treasury, vendor output terms, licence compatibility) are stated as
  general knowledge or marked unverified; they are not legal advice.
- The regex patterns are heuristic: a secret in an unusual format could escape both them and gitleaks.

---

# Update of 2026-12-22

| | |
|---|---|
| Commit audited | `2732742` (`origin/v2`, pull request #87) |
| New since the first audit | 131 commits, 839 distinct file versions (blobs), pull requests #45 to #87 (43, all merged), 11 releases |
| Repository | still private, no licence, 0 forks. Remote branches: `v2`, `main`, `data/m1-campaign`, `data/m1-pilot-val`; the branches of merged pull requests are deleted |

This section can be read without the first audit. It reports findings and leaves the decisions to the author. It is not legal advice.

## Result in short

- **No credential was found** in the material examined, new or old. **Nothing found requires a history rewrite
  or a snapshot for security.** Either one would be a matter of preference.
- **New and most important: the Binance archive has explicit terms.** Its data, and data derived from them, are
  under CC BY-NC-SA 4.0 with further conditions: non-commercial use only, attribution to "Binance Vision", same licence for
  redistributed derivative works, no hosting of the data or of derivative feeds. The first audit had not checked this. The results
  computed from Binance data must stay outside any broader licence (MIT, CC BY, CC0) unless it is established, item by item, that they are not
  derivative works; and a licence notice does not by itself permit a download that the terms forbid.
- **Correction to the first audit:** it reported no server host name in the organisation's domain. There is one: the
  annotated tags `m1-protocol-frozen` and `v1-ssrn-5458097` carry a tagger address of the form `ubuntu@<server>.<domain>`. The
  name resolves in DNS. It is not a credential.
- The items of the first audit that keep growing: commits with the personal e-mail (97 to 147), pull request bodies with the
  orchestrator's footer and the full task text (30 to 42), pod identifiers (35 to 71).
- The account balance did **not** spread: still the same 18 launch logs of the M1 campaign. `tools/runpod_run.py` no longer reads or
  prints it (this change).
- The AlphaPulse question is unchanged in kind and wider in reach: the HRL search and XL are built on the ports.

## What was scanned

| Material | Amount | Method | Result |
|---|---|---|---|
| All refs: 4 branches, 14 tags, 74 `refs/pull/*/head`, in a fresh mirror clone outside the repository | 270 commits (131 new); the pull refs add no commit of their own | gitleaks 8.30.1 (checksum verified), `git --log-opts=--all`: 192 commits scanned (270 less 78 merges, which it skips; the next rows cover every file version) | one hit, a **false positive**: `experiments/xl/runs/real-smoke-2026-12-21/report.json:87`, a cache key that the code computes as a digest of its inputs |
| Working tree | – | gitleaks `dir` | the same hit |
| Every blob | 1,867 (1,028 old, 839 new), `.gz` decompressed | regular expressions: the first audit's classes, rewritten, plus the new ones below | no credential; findings below |
| Commit metadata and messages, tag objects | 270 commits, 14 tags | listing | below |
| Pull requests, issues, comments, reviews, releases | 74 pull requests, 13 issues, 30 issue comments, 88 review comments, 21 reviews, 12 release texts | same expressions | below |
| New releases | 17 archives in 11 releases, 2.45 GB packed, 3.65 GB unpacked | below | no credential |
| GitHub Actions logs (not scanned by the first audit) | 314 runs, 708 files, 68 MB | gitleaks and the same expressions | nothing; GitHub-hosted runners' own paths only |
| Repository settings | – | GitHub API | no Actions secret or variable, deploy key, webhook, ruleset, artifact or deployment; no open secret-scanning, code-scanning or Dependabot alert listed |

New expressions: pod, machine and data-centre ids, `root@<ip>` and SSH ports, container host names, account and user ids,
balance and spend lines, reservation and claim paths, agent job directories, `/tmp` work directories, node names, ORACLE task ids.
The mirror, the downloads and the logs were kept in a private temporary directory outside the repository and deleted. No
repository content went to an external service, with one exception that the task asked for: the review of this
change by Codex (OpenAI), which read the repository's text as earlier reviews did.

## Findings

### Secrets and credentials

None. The new launchers name `RUNPOD_API_KEY` and `RUNPOD_POD_ID` as variables; no value is in any file. Reservation ids (32
hexadecimal digits in the ledger, `config.json` and `job.log`) are random row identifiers of this project, not access tokens.

### Personal data

| Finding | 2026-12-21 | Now |
|---|---:|---:|
| Commits with the author's personal webmail address | 97 | **147** (50 new) |
| Commits with the author's work address | 11 | **49** (38 new) |
| Merge commits by the orchestrator's bot (GitHub noreply address) | 31 | 74 |
| Commits signed with a key of the author | 0 | 0 |
| Files with the local user name of the author's workstation in a path | 1 | 1 (`results/edge/e4/run_attempt1.log`) |

AI co-author lines: 94 Claude Opus 5.5, 38 Claude Fable 5.2, 7 Claude Sonnet 5.5, 8 "Claude Code". No personal address is in a
new file; the work address stays in the paper's author block. No phone number and no other person's name was found (simple
patterns only).

### Infrastructure identifiers and host paths (at `v2`)

| What | Where | New since the first audit? | Assessment |
|---|---|---|---|
| Pod ids: 71 distinct in 35 files | M1 launch logs (18 files), `results/hrl-search/ledger.jsonl`, `runs/*/spend.jsonl`, `runs/mandate-sim-c04/job.log`, `results/xl/xl-2026-12-21/launcher-spend.jsonl`, `checks/xl_results.out`, `docs/protocol-m1.md` | 36 of them (all the pods billed in the ledger) | By the records each pod was terminated by the launcher, a test or its own timer (not checked with the provider); the id alone opens nothing |
| Provider machine ids: 6 | `spend.jsonl` of cycles 04b, 06, 07, 08, 09, 10; a seventh in the text of pull request #72 | yes | Machines of the provider, not ours |
| Data centres (2) and countries | the same files (cycle 06 has a country and no centre), `docs/hrl-search-cycles.md`, pull request #72 | yes | Harmless |
| Container host names | `bench.json` of the rate pilot (1), lease files in 9 releases (9) | yes | Dead containers |
| Internal node names `s01`, `s02`, `s03` | 18 files (`bench.json`, the ledger, `docs/hrl-search-cycles.md`, `results/xl/xl3c-2026-12-21/README.md`, `checks/xl_results.out`) and 42 pull request bodies | in files: yes (the first audit found none); in bodies: 12 more | Names only |
| Full host name of a server | tagger field of 2 annotated tags | no, **missed by the first audit** | See "Result in short". The M1 campaign's configurations record the id of the tag object `m1-protocol-frozen` as their commit, so re-creating that tag would break that link |
| Pod IP address and SSH port | 1 M1 log | no; none in the new material | Terminated pod |
| Absolute paths on hosts | 9 files. New: the ledger (4 rows, `source` field, and 30 versions of it in the history) and `runs/mandate-sim-c04/job.log` | 2 of 9 | An agent job directory; no secret |
| `/tmp` work directories | 10 files under `results/hrl-search` | yes | Harmless |
| Account balance | 18 M1 launch logs, between about $100 and $200 | **no new one** | Billing data of the organisation's account |
| Spend of runs | ledger, `spend.jsonl`, documents: 98.33 USD of a 1,000 USD cap | yes | Published on purpose as the cost of the study |
| Provider account id, user id, e-mail | – | – | none found |
| Claim and state paths | `tools/runpod_job.py` and its test (`~/.local/state/hrl-search`) | yes | Default paths relative to the home directory, no user name |

There is no `launch1.log` in the committed run records; the raw `job.log` of cycle 04 is the only new file with the launcher's own output.

### GitHub text

- **42 of 74 pull request bodies** (30 before) end with "ORACLE task `<uuid>` … on node `s0N`" **and** contain the whole task
  text in a "Prompt" block. New ones: #45, #46, #50, #51, #54, #56, #57, #59, #62, #63, #79, #86. The nodes are `s01` in 16, `s03` in
  14, `s02` in 12. The pull request of this change will be the 43rd if it is opened the same way. The other 32 were opened
  by the author's account and have neither.
- The task texts hold no credential. They are candid about the work: for example, one says that the author wants "a positive result
  for the hierarchy that a hostile reader cannot explain away". That the author looked for a positive result is stated openly in `docs/hrl-search.md`.
- **GitHub lists no edit** of any pull request or issue body, so there are no hidden earlier versions today.
- Comments by bots: `chatgpt-codex-connector` (22 issue comments, 4 review comments), `github-code-quality` (84 review
  comments), the orchestrator (3). They become public too. Four Codex findings and most code-quality remarks have no written answer.
- Branch names: 12 of the 43 new ones have the orchestrator's form `oracle/<slug>-<id>`.

### Releases

Every downloaded archive matches its release's `SHA256SUMS`, and each `SHA256SUMS` is identical to the committed `raw-SHA256SUMS`.

| Release | Archives | Size, MB | Content |
|---|---:|---:|---|
| `xl-2026-12-21` | 7 | 363.6 | 196 pickles, throughput files |
| `hrl-search-mandate-sim-c01` | 1 | 88.3 | 39 pickles |
| `-c02`, `-c03`, `-c04b` | 1 each | 220.5 each | 44 pickles each |
| `-c05` | 1 | 221.1 | 44 pickles |
| `-c06` | 1 | 220.8 | 44 pickles |
| `-c07` | 1 | 222.8 | 44 pickles |
| `-c08` | 1 | 260.4 | 44 pickles |
| `-c09` | 1 | 200.8 | 44 pickles |
| `-c10` | 1 | 211.9 | 44 pickles |

- 631 pickles, read as opcodes only and never loaded. The only globals are NumPy's array constructors and two plain state classes
  of the public library `optax`. No absolute path, no link and no path outside the archive's own folder. Owner of the members: `ubuntu`.
- All eleven are marked as pre-releases. With `m1-campaign-2026-12-18` (0.43 GB) the releases hold 2.88 GB. All come from the
  simulator; none holds market data.

## Third-party and AlphaPulse files: additions to the table

| Path | What it is | Origin | Question |
|---|---|---|---|
| `experiments/envs_xl/src/envs_xl/config.py` (and `tests/m2_reference.py`, `checks/regime_generator.py`) | the regime process with its parameters, transcribed | AlphaPulse simulator @ `7e29554d` | In the repository before, not in the first table. Written here, but its numbers are AlphaPulse's: same decision **[Resolved 2026-12-22: may be published and reused, the author confirms that the organisation agrees; `decisions.md`, answer 1.]** |
| `experiments/xl/` (new since the first audit: the mandate task, the replay task and their two campaign scripts) | imports M1's package (features, encoder, networks, PPO) | written here. `m1.market` imports the port of the simulator | If the ports had to go, M1, XL and the HRL search would no longer run as committed **[Resolved 2026-12-22: may be published and reused, the author confirms that the organisation agrees; `decisions.md`, answer 1.]** |
| Release `xl-2026-12-21`, file `…-xl1-raw.tar.gz` | trained weights of the XL-1 encoder | trained here on simulated paths that use AlphaPulse's regime parameters. The architecture is the paper's, not an AlphaPulse file | Same decision, weaker link. No weights are committed to the repository **[Resolved 2026-12-22: may be published and reused, the author confirms that the organisation agrees; `decisions.md`, answer 1.]** |
| Releases `hrl-search-mandate-sim-*`, `m1-campaign-*` | trained policies and evaluations | same; cycle 09 uses the XL-1 encoder | same **[Resolved 2026-12-22: may be published and reused, the author confirms that the organisation agrees; `decisions.md`, answer 1.]** |
| `checks/v1_regime_shares.py` | reads the verbatim AlphaPulse copies | written here | fails without them **[Resolved 2026-12-22: may be published and reused, the author confirms that the organisation agrees; `decisions.md`, answer 1.]** |
| `results/hrl-search/cpu-real-*` (7 folders), `results/xl/xl3c-2026-12-21/`, `experiments/xl/runs/real-smoke-2026-12-21/`, `docs/xl-results.md` and the matching ledger rows | costs, returns and timings computed on the Binance replay | derived from `data.binance.vision` | Aggregates; no price series. Binance's terms below |
| `docs/hrl-search-review-impl-3.md`, `docs/hrl-search-replay-endpoint.md` | reviews written by Codex | model output | OpenAI's terms below |
| `docs/hrl-search*.md`, `docs/xl-results.md`, `docs/arxiv-submission.md`, most new code | written by Claude models | model output | Anthropic's terms below |
| Treasury files | unchanged: 55 files, none new | – | below |

The first table also needs one precision. The four ledgers of the edge search (`results/edge/e1/`, `e4/`, `e4/diag_markfill/` and `e5/`,
`ledger.jsonl.gz`) hold **daily time series**, not only summary figures: the daily results of every simulated strategy, including
the controls that simply hold BTC (all four) or ETH (E1), from which the daily price path can largely be rebuilt. E4 and E5 add funding
rates averaged across contracts and a BTC trend series. E5 also holds a daily USDT/USD series. That matters for the Binance terms.

## What should not be published as it stands

Old items, in the first audit's numbering:

| # | Item | Change |
|---|---|---|
| 1 | AlphaPulse files, ports, `v1/` | Undecided. More depends on them |
| 2 | Personal e-mail in commits | 97 to 147 |
| 3 | Pull request bodies | 30 to 42 |
| 4 | Balance lines | Same 18 logs. The tool is fixed |
| 5 | Host paths | 7 to 9 files |
| 6 | Compiled `.pyc` in the history | Unchanged; now ignored by git |
| 7 | Drafts not approved | Unchanged |

New items:

8. **Results derived from Binance data, without the attribution and licence notice that Binance's terms require** for redistributed
   derivative works; and the four ledgers with daily series, whose status is unclear (below).
9. The full server name in two tag objects. Accept it, or avoid it with a new repository.

**Is a rewrite or a snapshot necessary now?** For security, no. It becomes necessary only if the author decides that something
already in the history must not be public: the AlphaPulse files, the review plan, the Binance series or the e-mail address. Deleting a
file in a new commit does not remove it from the history.

## Facts that constrain the history options, recounted

| Fact | 2026-12-21 | Now |
|---|---:|---:|
| Commits of this repository cited by hash in files | 28 | **70** |
| Files that cite them (with the compressed ledgers) | 46 (49) | **155 (158)**, of which 72 in `results/hrl-search` and 28 in `results/xl` |
| JSON files with a commit field | not counted | 159 |
| `refs/pull/*` that GitHub keeps | 31 | 74 |
| Releases and tags | 1 release, 3 tags | 12 releases, 14 tags |

- **Paper:** commit `f5ac560`, tag `m1-protocol-frozen`, release `m1-campaign-2026-12-18`, and "its other releases". It also says that the
  repository and the releases are private; that sentence must change at release. **README:** 11 commits, 5 tags or release
  names (one a pattern for the ten HRL releases).
- **Ledger of the HRL search:** 92 rows with 28 distinct commits. **48 rows (8 commits) already name commits that do not exist on the
  remote**, because branches were rebased before merging: `mandate-build` 10 rows, `mandate-real-build` 14, `mandate-review3` 12,
  `mandate-prereq-08-09` 12. `README.md` lists them (its "six rows" for `mandate-review3` are six runs, twelve rows). The 11 `SOURCE_COMMIT` files of the GPU runs all
  name commits on `v2`.
- Five cited commits are not on `v2`: `90d88e8`, `5ac07f5` and `660c9cd` (branch `data/m1-campaign`), `7a0bc9b` (branch
  `data/m1-pilot-val`), `badeef6` (tag `m1-campaign-2026-12-18`). Those two branches and that tag must stay.
- `experiments/edge/tests/test_trials_index.py` checks that the preregistration commits are ancestors of the current one. When they are missing
  it is **skipped**, with a message, instead of failing, so after a rewrite, a snapshot or a curated history it would no longer check anything.
- `git filter-repo` writes a table from old to new hashes. Publishing it would let readers follow the citations of a rewritten
  history without touching the frozen files. It does not make the programs that compare a stored commit identifier accept the new one; that
  would have to be tested. A one-commit snapshot has no such table. It also lacks the older
  versions of the code: the runners of the HRL search accept a stored run only with the code that produced it (`README.md`, "Reproduce"), so
  the summaries of most cycles could not be rebuilt from the releases with the public code.
- An option that the first audit did not list (**E** in the decision sheet): a new repository that receives the same branches and tags unchanged.
  All hashes keep working and the e-mail addresses stay public, while pull requests, issues, reviews and Actions logs stay behind.
- The dated history and the pull requests are evidence of when protocols and results were recorded. They do not prove that nobody had seen
  results earlier, and the paper names exceptions (E5, the basis audit). A snapshot removes it
  from public view. A curated history keeps the commit dates, which anyone can set, but not GitHub's own records.

## Terms read on the providers' pages (2026-12-22)

All pages were read on 2026-12-22. Quotes were matched against the page's own text unless marked. This is a reading of public pages,
**not legal advice**.

### Binance public data archive

[Binance Vision Dataset Terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md), version 1.1, "Last
Updated: December 21, 2026" (also on [the archive](https://data.binance.vision/Binance_Vision-Terms_of_Use.pdf)), and its
[FAQ](https://github.com/binance/binance-public-data/blob/master/FAQ.md). Our data were downloaded on 2026-12-17 and 2026-12-18, under
[version 1.0](https://github.com/binance/binance-public-data/blob/bd110bb04caad6ad964a0098809f18343b1e104b/TERMS_AND_CONDITIONS.md) of 2026-08-26, and §1.4 says that a later
amendment "does not affect your rights to Datasets already downloaded under the terms in effect at the time of download." So version 1.0
governs our copies and 1.1 any new download. The clauses below are in both with the same meaning, except where noted. The FAQ is of
2026-12-21.

- **They cover this archive** (§2.1: data "made available through https://data.binance.vision/") **and derived data** (§2.4): "Use of any
  data derived from, calculated with, or extracted from the Datasets (including charts, models, and derivative analytical indicators) is
  strictly governed by these Vision Dataset Terms."
- **Licence** (§3.1): "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International Public License".
- **Permitted** (§4.1): "limited to academic research, non-monetized open educational projects, algorithmic historical backtesting for
  purely personal non-production research, and non-commercial open-source data science evaluations."
- **Commercial use** (§3.5) "requires a separate, written enterprise data license agreement executed with Binance". Version 1.1 adds a
  permission for trading with one's own funds.
- **No hosting** (§4.4; §4.3 in 1.0): not to "license, sub-license, sell, rent, lease, host, or commercially exploit the Datasets or any
  derivative real-time or historical data feeds".
- **Redistributed derivative works** (§4.7; §4.5 in 1.0): "appropriate attribution to Binance Vision and remains licensed under the
  identical `CC BY-NC-SA 4.0` terms."
- **Publishing results** (FAQ 15): "Non-commercial publication of aggregate statistics and charts is permitted where the material is
  free, carries no advertising, has no paywall or subscription, and is not intended to generate client instructions, leads or product
  sales." FAQ 16: "Whether an output is an adaptation requires assessment."

What this means here: the tables and summary results fit the FAQ's case if the publication is non-commercial. No raw price file is in the
repository.

**External services.** Version 1.1 (§4.6) lets a storage or AI provider process the data only as a processor, without retention or use for
training. Version 1.0 has no such clause. Agents and reviewers of three AI vendors worked in this repository, where the derived results are. Which
Binance-derived material reached which service, and under which account terms, was not established. It belongs in the question to Binance.

**Not stated by the terms:** whether file lists and checksums may be published (FAQ 8 only recommends keeping them), and
whether the daily series in the four edge ledgers are "aggregate statistics" or a "derivative … data feed". **Not verified:** the
general Terms of Use on binance.com, which did not open to an automated reader. Whether research by a company that builds trading
systems is "non-commercial" is for the author to settle, with Binance if in doubt (the terms give data.licensing@binance.com).

### SSRN

- **Revision** ([page](https://www.elsevier.support/ssrn/answer/how-do-i-revise-a-submission), updated 6 November 2026): the author uses "Revise".
  "Previous versions will not be saved." To keep both, one posts a separate submission and SSRN can group the two in a "Version Group". So
  a plain revision **replaces v1's PDF on SSRN**. That the abstract number stays the same is **not verified** (no page read says it).
- **Copyright** ([page](https://www.elsevier.support/ssrn/answer/copyright-policy), 3 August 2026): "You do not transfer copyright for any papers (or
  other documents) you post on SSRN. When you upload a paper, you give SSRN the non-exclusive right to post and distribute your paper."
- **Posting elsewhere** ([page](https://www.elsevier.support/ssrn/news/welcome-to-ssrn-elseviers-preprint-server), 3 August 2026): "You hold the copyright
  to your manuscript and are free to post it to other sites". GitHub is not named. Nothing was found about re-posting the PDF *as
  downloaded from SSRN*, with its stamp: **not verified**. The copies in `v1/` are the author's own builds, not that download.
- **Licence** ([page](https://www.elsevier.support/ssrn/answer/cc-licensing), 21 July 2026): "Applying a CC license is entirely optional." The options
  read there are CC BY, CC BY-NC, CC BY-NC-ND, CC0 and no reuse without permission; **no ShareAlike licence** ([SSRN's blog](https://blog.ssrn.com/2026/07/20/ssrn-will-now-allow-you-to-choose-the-licence-thats-right-for-your-work/) of 20 July 2026 also
  names CC BY-ND). Which licence v1 has today was not checked. "Once you apply a Creative
  Commons license to your work, it is permanent." Changes go only "from a more restrictive license to a less restrictive one."
- **AI use** ([page](https://www.elsevier.support/ssrn/answer/AI), 3 August 2026): "authors must disclose any material use of generative AI", in the PDF;
  AI tools "must not be listed or cited as authors". The paper's section "Use of AI Tools" is that disclosure.

### U.S. Treasury

- The rates are "indicative closing market bid quotations on the most recently auctioned Treasury Bills in the over-the-counter market as
  obtained by the Federal Reserve Bank of New York"
  ([page](https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics), no date shown).
- **Not verified:** a licence or public-domain statement for these files. The [site policies](https://home.treasury.gov/subfooter/site-policies-and-notices)
  page contains neither "copyright" nor "public domain". Works of the federal government are generally not under copyright in the
  United States, which is general knowledge and not a statement of that page. Name the source and claim no licence over the files.

### arXiv

[Licence page](https://info.arxiv.org/help/license/index.html) (no date shown). Offered: CC BY 4.0, CC BY-SA 4.0, CC BY-NC-SA 4.0,
CC BY-NC-ND 4.0, arXiv's perpetual non-exclusive licence 1.0, CC Zero. This confirms the first audit's list. "The license chosen is
irrevocable and cannot be changed." The page does not mention SSRN; the submitter must have the right to grant the licence.

### GitHub

- Opening a repository ([page](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/setting-repository-visibility)):
  "Actions history and logs will be visible to everyone." Closing it again does not recall copies: public forks stay public.
- After a force-push ([page](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository)),
  `refs/pull/` cannot be overwritten, "since GitHub marks those as read-only", and "GitHub Support won't remove non-sensitive data". An
  e-mail address may well count as non-sensitive, so a rewrite in place cannot be relied on to hide it.
- [Archiving a pull request](https://docs.github.com/en/communities/moderating-comments-and-conversations/archive-pull-requests) leaves it "only
  visible to people with triage access or higher". This is an option that the first audit did not have. Not verified: that it works on merged pull
  requests, and whether `refs/pull/*` stays readable.
- What a public repository grants GitHub ([terms of service](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service), section D): "use of
  Your Content to develop, train, and improve artificial intelligence and machine learning models and technologies of GitHub and our Affiliates
  is within the scope of this license". Other users may view it and fork it on GitHub. Whoever consents to publication should know this. The terms
  of the organisation's own GitHub plan were not checked.
- An edited body keeps its [edit history](https://docs.github.com/en/communities/moderating-comments-and-conversations/tracking-changes-in-a-comment);
  the content of a past revision can be deleted, revision by revision.
- [Issues](https://docs.github.com/en/issues/tracking-your-work-with-issues/administering-issues/transferring-an-issue-to-another-repository): "A private
  repository issue cannot be transferred to a public repository."

### Terms on model outputs

Anthropic ([commercial terms](https://www.anthropic.com/legal/commercial-terms), 17 June 2025): the customer "owns its Outputs". OpenAI
([terms of use](https://openai.com/policies/row-terms-of-use/), 1 January 2026): "you … own the Output", "to the extent permitted by applicable law".
Google ([Gemini API terms](https://ai.google.dev/gemini-api/terms), 23 March 2026): "Google won't claim ownership over that content." Which of each
vendor's terms governs the accounts used here was not checked. Whether model output is protected by copyright at all is a separate and
unsettled question.

## Two fixes made with this update

- `tools/runpod_run.py` estimates the spend of a run from its pods' prices and hours, rejected pods included, as `tools/runpod_job.py` does. It no
  longer asks the provider for the account balance. Tests: `tools/test_runpod_run.py`. The old logs are untouched.
  If one of the run's own pods is still listed at the end, it says so.
- `.gitignore` at the root now covers `__pycache__/` and `*.pyc`.

## Limits of this update

- The regular expressions are heuristic. Pickled arrays were not decoded. The PDFs of `v1/` have not changed and were not read again.
- The first audit's exact expressions were not kept in the repository. Its classes were rewritten and run over old and new blobs alike.
- Names of people were searched with simple patterns only.
- Projects, organisation settings and GitHub's cached pages were not inspected.
- The commits of this change came after the scan of the history; gitleaks was run again on the working tree that holds them.
- Legal points: only what the cited pages say.

---

# After the author's decisions (2026-12-22)

The author answered the eight questions the same day (`docs/decisions.md`). The licences are in `LICENSE`, `LICENSES/`, `NOTICE` and
`README.md` ("Licences"). The text above stays as the record on which the author decided.

## Final scan

| | |
|---|---|
| Commit scanned | `93145b6` (this change, on top of `origin/v2` `499438d`), with every other ref |
| Refs | 4 branches, 14 tags, 75 `refs/pull/*/head` in a fresh mirror clone, and this commit: 277 commits, 14 of them new since `2732742` |
| gitleaks 8.30.1 (checksum verified), all refs | 198 commits scanned (277 less 79 merges): the one known **false positive**, the cache key at `experiments/xl/runs/real-smoke-2026-12-21/report.json:87` |
| gitleaks, working tree | the same hit |
| Regular expressions, all 1,912 blobs, `.gz` decompressed | **no credential** |
| The same expressions on GitHub text: 75 pull requests, 13 issues, 30 issue comments, 89 review comments, 12 releases, the review of #88 | no credential |

- **Method.** The expressions were rewritten from the classes that the audit names, because the earlier ones were not kept. The fifteen for
  credentials and telephone numbers were first tried on a file with invented examples, and each found its own.
- **New since the update above:** nothing of a new kind. Two more commits on `v2`, and those of this change, carry the author's personal address,
  which the author accepts (answer 4). The orchestrator's footer is now in 43 pull request bodies, which stay as they are (answer 5).
- **The commit that adds this section** comes after the scan. It changes only this file; gitleaks was run on the working tree that holds it.
- **Not repeated:** the archives of the 12 releases (none was added since the update) and the logs of GitHub Actions.

## Corrections to the text above, found while applying the licences

- **A file missing from the table of Binance-derived results.** `experiments/xl/runs/smoke-2026-12-17/xl3/summary.md` holds returns of a smoke test on
  the historical replay ("Sim-to-real"), beside simulated ones. The folder is under CC BY-NC-SA 4.0 with the Binance credit.
- **The daily USDT/USD series in E5's ledger is not market data.** It is an assumed path of the stress scenarios (`experiments/edge/e5.py`, `usdt_usd`).
- **Clause number.** The sentence on commercial use quoted above as §3.5 is §3.4 in version 1.0, which governs our copies. The notices cite 1.0.
