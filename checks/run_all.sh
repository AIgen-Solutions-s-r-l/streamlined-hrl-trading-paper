#!/usr/bin/env bash
# Re-runs every check that needs only committed files, in pinned environments, and fails if a
# script fails or if any committed output changes. Nothing is trained or backtested. About a minute.
# Needs: git, uv (it fetches Python and the packages), network for the packages on the first run.
# Not run here, because they need a download: checks/m1_results.py (GitHub release, 430 MB),
# checks/xl_results.py (GitHub release xl-2026-12-21, 347 MB; usage in its header) and
# checks/basis_audit.py (Binance archive). See README.md.
set -uo pipefail
cd "$(dirname "$0")/.."
git diff --quiet HEAD -- checks || { echo "checks/ has uncommitted changes"; exit 2; }
LOG=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=(uv run -q --no-project --python 3.13 --with numpy==2.5.5 --with scipy==1.18.1)
declare -A PID
job() { local name=$1; shift; "$@" >"$LOG/$name.log" 2>&1 & PID[$name]=$!; }
in_dir() { cd "$1" && shift && "$@"; }

for c in almgren_chriss e1_stats e4_stats execution_units m6_theory power_units regime_generator \
         var_cvar_example; do
    job "$c" "${PY[@]}" python "checks/$c.py"
done
job hrl_search_results "${PY[@]}" python checks/hrl_search_results.py
job economics "${PY[@]}" --with pyyaml==6.0.5 python checks/economics.py
# The only script that prints without writing its .out file.
to_file() { local out=$1; shift; "$@" >"$out"; }
job leakage_audit to_file checks/leakage_audit.out \
    "${PY[@]}" --with pandas==2.3.3 python checks/leakage_audit.py
job v1_regime_shares "${PY[@]}" --with pandas==2.3.3 python checks/v1_regime_shares.py
job complexity "${PY[@]}" --with torch==2.16.0 python checks/complexity.py
# These two use the locked environments of the experiments (uv.lock). carry_variants.py reads the
# output of e5_stats.py, so it runs after it in the same job.
job e5 in_dir experiments/data bash -c \
    'uv run -q --with scipy==1.18.1 python ../../checks/e5_prereg.py &&
     uv run -q --with scipy==1.18.1 python ../../checks/e5_stats.py &&
     uv run -q python ../../checks/carry_variants.py'
job m1_power in_dir experiments/m1 bash -c \
    'uv run -q python ../../checks/m1_power.py &&
     uv run -q python ../../checks/m1_power.py ../../results/m1/pilot-val-eoa-gru-2026-12-17 ../../checks/m1_power_eoa_gru.out'
job m1_bars in_dir experiments/m1 uv run -q python ../../checks/m1_bars.py

fail=0
for name in "${!PID[@]}"; do
    if wait "${PID[$name]}"; then echo "ok    $name"; else echo "FAIL  $name ($LOG/$name.log)"; fail=1; fi
done
if git diff --quiet HEAD -- checks; then echo "outputs identical to the committed ones"
else echo "DIFFERENT outputs:"; git diff --stat HEAD -- checks; fail=1; fi
exit $fail
