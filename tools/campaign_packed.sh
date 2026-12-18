#!/usr/bin/env bash
# M1 campaign per docs/m1-sizing.md §4c, from tag m1-protocol-frozen, 20 seeds (protocol A5).
# usage: campaign.sh <cost-scale> <run-name>
set -euo pipefail
CS=$1; RUN=$2; N=20
cd /home/ubuntu/.claude/jobs/fa5ec34f/tmp/frozen
export PATH=$HOME/.local/bin:$PATH PAPER_REPO=$PWD
FROZEN=m1-protocol-frozen
OUT=results/m1/$RUN
W="cd experiments/m1 && uv sync -q --extra cuda && uv run python run_campaign.py --scale full --seeds $N --cost-scale $CS --out ../../$OUT"
L="python3 tools/runpod_run.py"

gather_a() {  # copy one phase-A shard dir into OUT
  local src=$1 seed=$2
  cp -r "$src/$RUN/." "$OUT/"; cp "$src/stdout.log" "$OUT/logs/stdout_a_shard$seed.log"
}

P=${P:-15}   # RunPod plan caps 16 concurrent GPUs
haveA() { for a in hrl2 hrl3 flat hrl2_no_eltra hrl2_no_skb; do [ -f "$OUT/raw/train_${a}_shard$1.pkl" ] || return 1; done; }
runA() {  # one pod for a group of seeds sharing the GPU (K per pod); rerun only seeds with no output (§12)
  local grp="$1" r s todo cmd
  for r in 1 2 3; do
    todo=""; for s in $grp; do haveA $s || todo="$todo $s"; done
    [ -z "$todo" ] && return 0
    local tag=$(echo $todo | tr ' ' '-')
    cmd="export XLA_PYTHON_CLIENT_PREALLOCATE=false; cd experiments/m1 && uv sync -q --extra cuda && mkdir -p ../../$OUT/pack && for s in $todo; do (uv run python run_campaign.py --scale full --seeds $N --cost-scale $CS --out ../../$OUT/pack/s\$s --phase a --shard-seeds \$s --shard-tag _shard\$s > ../../$OUT/pack/run_s\$s.log 2>&1) & done; wait; tail -3 ../../$OUT/pack/run_s*.log"
    $L --gpus 1 --ref $FROZEN --max-minutes 100 --fetch $OUT --out runs/$RUN-a-g$tag-r$r --cmd "$cmd" > runs/$RUN-a-g$tag-r$r.log 2>&1 || true
    for s in $todo; do
      d=runs/$RUN-a-g$tag-r$r/shard0/$RUN/pack
      if [ -f "$d/s$s/raw/train_hrl2_shard$s.pkl" ]; then cp -r "$d/s$s/." "$OUT/"; cp "$d/run_s$s.log" "$OUT/logs/stdout_a_shard$s.log"; fi
      echo "   seed $s phase A attempt $r (pod group $tag): $(haveA $s && echo ok || echo no-output)"
    done
  done
}
export -f haveA runA; export L FROZEN OUT RUN W N CS
mkdir -p "$OUT/logs"
todo=$(for i in $(seq 0 $((N-1))); do haveA $i || echo $i; done | tr '\n' ' ')
echo "== [$RUN] phase A, seeds to run: $todo (max $P pods)"
K=${K:-3}
echo $todo | tr ' ' '\n' | grep . | xargs -n $K | xargs -P $P -I{} bash -c 'runA "{}"'
n=$(ls $OUT/raw/train_hrl2_shard*.pkl | wc -l); echo "== [$RUN] phase A complete seeds: $n"; [ "$n" -eq $N ] || { echo "phase A incomplete, stopping before the test"; exit 2; }

echo "== [$RUN] selection on validation (local CPU)"
(cd experiments/m1 && uv run python run_campaign.py --scale full --seeds $N --cost-scale $CS --out ../../$OUT --phase select)

runB() {
  local s=$1 r
  for r in 1 2 3; do
    [ -f "$OUT/raw/test_shard$s.pkl" ] && return 0
    $L --gpus 1 --ref $FROZEN --max-minutes 30 --upload $OUT --fetch $OUT --out runs/$RUN-b-s$s-r$r --cmd "$W --phase b --shard-seeds $s --shard-tag _shard$s" > runs/$RUN-b-s$s-r$r.log 2>&1 || true
    if [ -f "runs/$RUN-b-s$s-r$r/shard0/$RUN/raw/test_shard$s.pkl" ]; then cp runs/$RUN-b-s$s-r$r/shard0/$RUN/raw/test_shard$s.pkl $OUT/raw/; cp runs/$RUN-b-s$s-r$r/shard0/$RUN/logs/campaign_shard$s.log $OUT/logs/ 2>/dev/null || true; cp runs/$RUN-b-s$s-r$r/shard0/stdout.log $OUT/logs/stdout_b_shard$s.log; fi
    echo "   seed $s phase B attempt $r: $([ -f $OUT/raw/test_shard$s.pkl ] && echo ok || echo no-output)"
  done
}
export -f runB
echo "== [$RUN] phase B (test, once) on up to $P pods"
seq 0 $((N-1)) | xargs -P $P -I{} bash -c 'runB {}'
n=$(ls $OUT/raw/test_shard*.pkl | wc -l); echo "== [$RUN] phase B complete seeds: $n"; [ "$n" -eq $N ] || { echo "phase B incomplete"; exit 3; }

echo "== [$RUN] merge on one GPU"
$L --gpus 1 --ref $FROZEN --max-minutes 30 --upload $OUT --fetch $OUT --out runs/$RUN-c --cmd "$W --phase merge"
cp runs/$RUN-c/shard0/$RUN/{config.json,per_seed.json,analysis.json,accounting.json,throughput.json,summary.md} $OUT/
cp runs/$RUN-c/shard0/$RUN/logs/campaign.log $OUT/logs/
echo "== [$RUN] DONE -> $OUT/summary.md"
