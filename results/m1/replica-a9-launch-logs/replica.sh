#!/usr/bin/env bash
# Replication of an M1 campaign under amendment A9 (docs/protocol-m1.md): --bars consistent,
# code at commit 49dc927, one RTX 4090 per job, phases run separately.
# usage: replica.sh <cost-scale> <run-name> <original-run-name>
set -euo pipefail
CS=$1; RUN=$2; ORIG=$3; N=20
T=<operator>
cd $T/replica
export PATH=$HOME/.local/bin:$PATH PAPER_REPO=$PWD
REF=49dc92734c7d67ced2e1498c95d931338bb277cd
OUT=results/m1/$RUN
GPUCHK="uv run python -c \"import jax; b = jax.default_backend(); print('backend', b); assert b == 'gpu', b\""
W="cd experiments/m1 && uv sync -q --extra cuda && $GPUCHK && uv run python run_campaign.py --scale full --seeds $N --cost-scale $CS --bars consistent --out ../../$OUT"
L="python3 $T/frozen/tools/runpod_run.py"
P=${P:-15}   # the RunPod plan caps 16 concurrent GPUs
ARMS="hrl2 hrl3 flat hrl2_no_eltra hrl2_no_skb"
setA() { local d=$1 s=$2 a; [ -f "$d/raw/eltra_shard$s.pkl" ] && [ -f "$d/raw/throughput_a_shard$s.json" ] || return 1; for a in $ARMS; do [ -f "$d/raw/train_${a}_shard$s.pkl" ] || return 1; done; }
runA() {  # A9 item 8: the first attempt with a complete retrieved set is final; anything else is set aside unread
  local s=$1 r d
  for r in 1 2 3 4 5; do
    setA $OUT $s && return 0
    d=runs/$RUN-a-s$s-r$r
    $L --gpus 1 --ref $REF --max-minutes 50 --fetch $OUT --out $d --cmd "$W --phase a --shard-seeds $s --shard-tag _shard$s" > $d.log 2>&1 || true
    if setA $d/shard0/$RUN $s; then cp -r "$d/shard0/$RUN/." "$OUT/"; cp "$d/shard0/stdout.log" "$OUT/logs/stdout_a_shard$s.log"; fi
    echo "   seed $s phase A attempt $r: $(setA $OUT $s && echo ok || echo no-result)"
  done
}
runB() {
  local s=$1 r d
  for r in 1 2 3 4 5; do
    [ -f "$OUT/raw/test_shard$s.pkl" ] && return 0
    d=runs/$RUN-b-s$s-r$r
    $L --gpus 1 --ref $REF --max-minutes 30 --upload $OUT --fetch $OUT --out $d --cmd "$W --phase b --shard-seeds $s --shard-tag _shard$s" > $d.log 2>&1 || true
    if [ -f "$d/shard0/$RUN/raw/test_shard$s.pkl" ]; then cp $d/shard0/$RUN/raw/test_shard$s.pkl $OUT/raw/; cp $d/shard0/$RUN/logs/campaign_shard$s.log $OUT/logs/ 2>/dev/null || true; cp $d/shard0/stdout.log $OUT/logs/stdout_b_shard$s.log; fi
    echo "   seed $s phase B attempt $r: $([ -f $OUT/raw/test_shard$s.pkl ] && echo ok || echo no-result)"
  done
}
export -f setA runA runB; export L REF OUT RUN W N CS ARMS
mkdir -p "$OUT/logs" runs
todo=$(for i in $(seq 0 $((N-1))); do setA $OUT $i || echo $i; done | tr '\n' ' ')
echo "== [$RUN] $(date -u +%FT%TZ) phase A, seeds to run: $todo (max $P pods)"
echo $todo | tr ' ' '\n' | grep . | xargs -P $P -I{} bash -c 'runA {}' || true
n=0; for i in $(seq 0 $((N-1))); do setA $OUT $i && n=$((n+1)); done
echo "== [$RUN] phase A complete seeds: $n"; [ "$n" -eq $N ] || { echo "phase A incomplete, stopping before the test"; exit 2; }

echo "== [$RUN] $(date -u +%FT%TZ) selection on validation (local CPU)"
(cd experiments/m1 && JAX_PLATFORMS=cpu uv run python run_campaign.py --scale full --seeds $N --cost-scale $CS --bars consistent --out ../../$OUT --phase select)

echo "== [$RUN] $(date -u +%FT%TZ) phase B (test) on up to $P pods"
seq 0 $((N-1)) | xargs -P $P -I{} bash -c 'runB {}' || true
n=$(ls $OUT/raw/test_shard*.pkl 2>/dev/null | wc -l); echo "== [$RUN] phase B complete seeds: $n"; [ "$n" -eq $N ] || { echo "phase B incomplete"; exit 3; }

echo "== [$RUN] $(date -u +%FT%TZ) A9 item 4: integrity check on the rules and cash only"
(cd experiments/m1 && JAX_PLATFORMS=cpu uv run python $T/a9_integrity.py $T/frozen/results/m1/$ORIG/raw ../../$OUT/raw) | tee $OUT/a9_integrity.txt
grep -q "^INTEGRITY OK" $OUT/a9_integrity.txt || { echo "integrity check failed: nothing is read, no merge"; exit 4; }

echo "== [$RUN] $(date -u +%FT%TZ) merge on one GPU"
for r in 1 2 3; do
  $L --gpus 1 --ref $REF --max-minutes 30 --upload $OUT --fetch $OUT --out runs/$RUN-c-r$r --cmd "$W --phase merge" > runs/$RUN-c-r$r.log 2>&1 || true
  [ -f runs/$RUN-c-r$r/shard0/$RUN/summary.md ] && break
done
cp runs/$RUN-c-r$r/shard0/$RUN/{config.json,per_seed.json,analysis.json,accounting.json,throughput.json,summary.md} $OUT/
cp runs/$RUN-c-r$r/shard0/$RUN/logs/campaign.log $OUT/logs/ 2>/dev/null || true
echo "== [$RUN] $(date -u +%FT%TZ) DONE -> $OUT/summary.md"
