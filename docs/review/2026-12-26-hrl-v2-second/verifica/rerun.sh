#!/usr/bin/env bash
set -eu
v=$(cd "$(dirname "$0")" && pwd)
raw=$1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export UV_PROJECT_ENVIRONMENT="$raw/venv"
run_python() { uv run -q --project experiments/m1 --frozen python "$@"; }
m="$raw/m1-campaign-2026-12-18-raw.tar.gz"
for name in serie regimi verifica_m1; do
  run_python "$v/$name.py" . > "$v/$name.txt" 2>&1
done
for name in diagnostica validazione; do
  run_python "$v/$name.py" "$m" . > "$v/$name.txt" 2>&1
done
run_python "$v/validazione.py" "$m" . --nuovo > "$v/nuovo.txt" 2>&1
