# shellcheck shell=bash
# The operator's commands of the execution study, sourced in bash (docs/exec-study-runbook.md says when to use which):
#     cd <the study's clone>; source experiments/xl/tools/exec_ops.sh
# Nothing is remembered between commands but files: a job's reservation is the open one of the ledger, the current plan is
# the one that no later plan names as its previous, and $POD/exec-<job>.last names the directory of a job's last run.
REPO=$(git rev-parse --show-toplevel)
S=results/exec-study                       # in the repository
POD=${POD:-$HOME/runpod}                   # the launcher's directories: raw results live here, not in git
export JAX_PLATFORMS=cpu                   # on this host; a pod does not inherit it

_xl() ( cd "$REPO/experiments/xl" && uv run python "$@" )
_led() { _xl tools/hrl_ledger.py --ledger "$REPO/$S/ledger.jsonl" "$@"; }

# the checkout of origin/v2, clean; prints what is not clean and fails
sync_v2() ( set -e; cd "$REPO"; [ -z "$(git status --porcelain)" ] || { git status --short; echo "not clean: ship or remove this first"; exit 1; }
  git fetch -q origin; git switch -q --detach origin/v2; git log --oneline -1 )

# ship <branch> <title>: a pull request with what changed under results/exec-study/ (and the check's output), nothing else.
# A branch name that was used gets a number
ship() ( set -e; cd "$REPO"; b=$1; n=2
  while git rev-parse -q --verify "refs/heads/$b" > /dev/null || git rev-parse -q --verify "refs/remotes/origin/$b" > /dev/null; do b=$1-$n; n=$((n + 1)); done
  [ -n "$(git status --porcelain)" ] || { echo "nothing to ship"; exit 1; }
  git switch -q -c "$b"; git add "$S"; if [ -f checks/exec_results.out ]; then git add checks/exec_results.out; fi
  git commit -q -m "$2" -m "Part of #95, #1"; git push -q -u origin "$b"
  gh pr create --base v2 --title "$2" --body "Part of #95, #1"; echo "merge it, then: sync_v2" )

# current_plan: the file name of the last plan of the chain; empty before there is one
current_plan() { python3 - "$REPO/$S" <<'PY'
import json, pathlib, sys
plans = {p.name: json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1]).glob("plan*.json")}
old = {p["previous_sha256"] for p in plans.values()}
last = [n for n, p in plans.items() if p["sha256"] not in old]
if len(last) > 1:
    sys.exit(f"the plans are not one chain: {sorted(last)}")
print(*last)
PY
}

# reservation <job> <field>: a field of the job's one open reservation
reservation() { python3 - "$REPO/$S/ledger.jsonl" "$@" <<'PY'
import json, sys
rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
closed = {r.get("closes") for r in rows}
mine = [r for r in rows if r["status"] == "running" and r["run_id"] == f"exec-{sys.argv[2]}" and r["row_id"] not in closed]
if len(mine) != 1:
    sys.exit(f"{len(mine)} open reservations of {sys.argv[2]}, not one")
print(mine[0][sys.argv[3]])
PY
}

# budget <check>: the next plan, plan-<n>-<check>.json, from the ledger, E0's rates and the current plan. Exit status 2: C1
# and C2 cannot be paid
budget() ( set -e; cur=$(current_plan); n=$(find "$REPO/$S" -maxdepth 1 -name 'plan*.json' | wc -l); more=()
  [ "$1" = initial ] || more=(--rates "$REPO/$S/rates.json"); [ -z "$cur" ] || more+=(--previous "$REPO/$S/$cur")
  _xl tools/exec_budget.py plan --check "$1" "${more[@]}" --out "$REPO/$S/$(printf 'plan-%02d-%s.json' $((n + 1)) "$1")" )

# reserve <job>: from the current plan. Fails, and writes nothing, if the plan has cut the job or the cap refuses it
reserve() ( set -e; cur=$(current_plan); _xl tools/exec_budget.py reserve --plan "$REPO/$S/$cur" --job "$1" )

# launch <job>: the pod of the job's open reservation. Blocks until the pod is gone. The launcher's directory carries the
# reservation, so a second launch of the same one bills into the same file. A job with an earlier run goes on from its files
launch() ( set -e; cd "$REPO"; job=$1; R=$(reservation "$job" row_id); M=$(reservation "$job" max_minutes); G=$(reservation "$job" gpus)
  cur=$(current_plan); D=$S/runs/exec-$job; up=(); more=""
  _led launch-check --reservation "$R"
  case $job in E0) ;; E*) stage=tune ;; C*) stage=confirm ;; *) echo "no job $job"; exit 1 ;; esac
  if [ "$job" = E0 ]; then
    [ -z "$cur" ] || more="--plan ../../$S/$cur"
    cmd="cd experiments/xl && uv sync -q --extra cuda && uv run python tools/exec_e0.py --reservation $R --out ../../$D $more"
  else
    if [ -f "$POD/exec-$job.last" ]; then
      last=$(cat "$POD/exec-$job.last"); up=(--upload "$last:$D")
      more="--dead-launch $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["launch_id"])' "$last/raw/lease_shard0.json")"
    fi
    cmd="export LAUNCH_ID=$job-${R:0:8} && bash experiments/xl/tools/run_shards.sh $G $D run_exec.py --stage $stage --job $job --plan ../../$S/$cur --reservation $R $more"
  fi
  python3 tools/runpod_job.py --programme exec-study --name "exec-$job" --ref origin/v2 --bundle --reservation "$R" \
    --gpu-type "NVIDIA GeForce RTX 4090" --gpu-count "$G" --disk-gb 80 --max-minutes "$M" \
    --out "$POD/exec-$job-${R:0:8}" --fetch "$D" "${up[@]}" --cmd "$cmd" )

# close_job <job>: the billed cost of every pod and the fits done into the ledger, the small files into the repository.
# Refused if the command never started (the launcher has released its claim): the way on is `launch` again
close_job() ( set -e; job=$1; failed=(); R=$(reservation "$job" row_id); O=$POD/exec-$job-${R:0:8}; d=$O/exec-$job; keep=$REPO/$S/runs/exec-$job
  [ -f "$HOME/.local/state/hrl-search/claims/$R.json" ] || { echo "$job: no command has run under $R: launch it again"; exit 1; }
  out=$O/outcome.json; mkdir -p "$keep"
  if [ "$job" = E0 ]; then
    echo '{"job": "E0"}' > "$out"
    if ! grep -q '"ok": true' "$d/summary.json"; then failed=(--status failed); fi
  elif [ -f "$d/manifest.json" ]; then
    _xl run_exec.py --stage status --reservation "$R" --out "$d" > "$out"
  else
    echo "{\"job\": \"$job\", \"fits_done\": 0}" > "$out"
  fi
  cp "$O"/spend.jsonl "$keep/"; if [ -f "$O/job.log" ]; then cp "$O/job.log" "$keep/"; fi
  if [ "$job" = E0 ]; then
    for f in bench.json summary.json; do if [ -f "$d/$f" ]; then cp "$d/$f" "$keep/"; fi; done
    if [ -z "$(current_plan)" ]; then _xl tools/exec_budget.py --ledger "$O/none.jsonl" plan --check initial --out "$REPO/$S/plan-01-initial.json" > /dev/null; fi
    if [ ${#failed[@]} = 0 ] && [ -f "$d/rates.json" ]; then cp "$d/rates.json" "$REPO/$S/"; fi
  elif [ -f "$d/manifest.json" ]; then
    ( cd "$d" && find raw -name '*.pkl' -type f | sort | xargs -r sha256sum > raw-SHA256SUMS )
    rsync -a --exclude raw/ "$d/" "$keep/"; echo "$d" > "$POD/exec-$job.last"
  fi
  # last, so that a copy that failed can be done again
  cat "$out"; _led close --reservation "$R" --launcher-out "$O" --outcome "$out" "${failed[@]}"
  [ "$job" = E0 ] || _xl -c 'import sys; from xl import exec_ledger as E, ledger as L; print("fits left:", E.fits_left(L.budget_rows(E.programme().path), sys.argv[1]))' "$job" )

# choose <job>: Section 4.2's selection on a finished tuning job, and after E1a the futility check
choose() ( set -e; _xl run_exec.py --stage select --runs "$(cat "$POD/exec-$1.last")"
  python3 -c 'import json,sys; print("stop:", json.load(open(sys.argv[1]))["stop"])' "$REPO/$S/selection.json" )

# give_up <job>: after the opening, when `reserve` was refused by the cap
give_up() ( set -e; cur=$(current_plan); _xl run_exec.py --stage abandon --job "$1" --plan "$REPO/$S/$cur" )

# confirmation_runs: the last directory of every confirmation job that has one
confirmation_runs() { for j in C1 C2 C3 C4; do if [ -f "$POD/exec-$j.last" ]; then cat "$POD/exec-$j.last"; fi; done; }

# analyse: the analysis, the report, the independent recomputation
analyse() ( set -e; _xl -m xl.exec_analysis "$REPO/$S/per_seed.json" "$REPO/$S/freeze.json" "$REPO/$S"
  if ! grep -q '"kind": "merge_repair"' "$REPO/$S/ledger.jsonl"; then _xl ../../checks/exec_results.py; exit; fi
  # after a repair: per_seed.json names the freeze of the opening
  t=$(mktemp -d); cd "$REPO"; cp "$S"/{per_seed,analysis}.json "$S/ledger.jsonl" "$t/"
  c=$(python3 -c 'import json; print(next(r["commit"] for r in map(json.loads, open("results/exec-study/ledger.jsonl")) if r["kind"] == "confirmation_open"))')
  git show "$c:$S/freeze.json" > "$t/freeze.json"; _xl ../../checks/exec_results.py "$t" )
