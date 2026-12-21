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
| `checks/data/alphapulse_market_simulator_7e29554d.py` | v1 simulator, verbatim | AlphaPulse (private, organisation-owned) `…/simulation/market_simulator.py` @ `7e29554d` | Publishing AlphaPulse code is the organisation's decision; no licence covers it. |
| `checks/data/alphapulse_results_20250906_133138.json` | v1 result file, verbatim | AlphaPulse @ `7e29554d` | same |
| `experiments/m1/reference/alphapulse_baselines_7e29554d.py` | v1 baseline strategies, verbatim | AlphaPulse `…/experiments/baselines.py` @ `7e29554d` | same |
| `experiments/m1/m1/simulator.py`, `experiments/m1/m1/baselines.py` (and `experiments/xl/` code that imports them) | JAX ports reproducing the AlphaPulse simulator and baselines | written here, derived from the AlphaPulse files | Derived works of AlphaPulse code: same decision applies. |
| `v1/` (33 files: `.tex`, `.bak*`, `paper.md`, 5 PDFs, `v1/tools/*.py`, `README.md` in Italian) | The v1 paper material and its conversion scripts | `research-papers` @ `6d70d33` (private) ← `AlphaPulse/docs/paper` (private) | Organisation's decision (AlphaPulse material). The SSRN PDF is already public on SSRN; whether SSRN's terms restrict re-posting is **unverified** (author copyright is usually retained on SSRN, not checked here). |
| `docs/review/2026-12-17-revision-plan-v2.md` | The adversarial review that drives v2 (Italian) | written by a person, per `docs/ai-use-statement-draft.md:52`; the author is not named | If the reviewer is not the author, publishing it needs the reviewer's consent. Owner to confirm. |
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
