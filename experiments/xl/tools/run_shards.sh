#!/usr/bin/env bash
# Run one campaign script as N shards on one machine with N GPUs: one process per GPU, one shared --out.
# usage (from the repository root): bash experiments/xl/tools/run_shards.sh N <out dir> <script> [script args...]
# e.g. bash experiments/xl/tools/run_shards.sh 5 results/xl/xl-<date> run_xl.py --experiment all --scale full \
#          --budget tools/xl_sizing_gpu_budget.json
# Each shard k runs `uv run python <script> <args> --out <out>` in experiments/xl with SHARD=k NSHARDS=N
# CUDA_VISIBLE_DEVICES=k, and writes <out>/shard<k>.out. If a shard exits with an error the others are
# stopped at once (they would otherwise wait at the next barrier), and the exit status is 1.
set -u
N=$1; OUT=$2; shift 2
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
case "$OUT" in /*) ;; *) OUT="$ROOT/$OUT";; esac
mkdir -p "$OUT"
[ -n "${SOURCE_COMMIT:-}" ] && echo "$SOURCE_COMMIT" > "$OUT/SOURCE_COMMIT"
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}
cd "$ROOT/experiments/xl" || exit 2
uv sync -q --extra cuda || { echo "uv sync failed"; exit 2; }
declare -a PID; declare -A DONE
for k in $(seq 0 $((N - 1))); do
  # setsid: each shard leads its own process group, so that the whole shard can be stopped
  CUDA_VISIBLE_DEVICES=$k SHARD=$k NSHARDS=$N setsid uv run python "$@" --out "$OUT" > "$OUT/shard$k.out" 2>&1 &
  PID[$k]=$!
done
echo "$(date -u +%FT%TZ) started $N shards: $*"
rc=0; n=0
while :; do
  alive=0
  for k in $(seq 0 $((N - 1))); do
    [ -n "${DONE[$k]:-}" ] && continue
    if kill -0 "${PID[$k]}" 2>/dev/null; then alive=$((alive + 1)); else
      wait "${PID[$k]}"; s=$?; DONE[$k]=1
      echo "$(date -u +%FT%TZ) shard $k exited with status $s"; [ $s -ne 0 ] && rc=1
    fi
  done
  if [ $rc -ne 0 ]; then
    echo "a shard failed: stopping the others"
    for k in $(seq 0 $((N - 1))); do kill -TERM -- "-${PID[$k]}" 2>/dev/null; done
    sleep 5
    for k in $(seq 0 $((N - 1))); do kill -KILL -- "-${PID[$k]}" 2>/dev/null; done
    break
  fi
  [ $alive -eq 0 ] && break
  n=$((n + 1))
  if [ $((n % 10)) -eq 0 ]; then
    for k in $(seq 0 $((N - 1))); do echo "$(date -u +%T) [$k] $(grep -v '^[WE][0-9]' "$OUT/shard$k.out" | tail -n 1 | cut -c1-170)"; done
  fi
  sleep 30
done
for k in $(seq 0 $((N - 1))); do echo "--- shard $k (last lines)"; tail -n 4 "$OUT/shard$k.out" | cut -c1-300; done
exit $rc
