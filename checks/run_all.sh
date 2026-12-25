#!/usr/bin/env bash
# Re-runs every check that needs only committed files, in pinned environments, and fails if a
# script fails or if any committed output changes. Nothing is trained or backtested. About a minute.
# Outputs are compared by checks/compare_outputs.py: numbers within 1e-9 relative or 1e-12 absolute,
# everything else exactly. `checks/run_all.sh --strict` compares byte for byte.
# Needs: git, uv (it fetches Python and the packages), network for the packages on the first run.
# Not run here, because they need a download: checks/m1_results.py (GitHub release, 430 MB),
# checks/xl_results.py (GitHub release xl-2026-12-21, 347 MB; usage in its header) and
# checks/basis_audit.py (Binance archive), and checks/m1_eltra_by_scenario.py (GitHub release
# m1-campaign-2026-12-18, the primary archive only, 139 MB; usage in its header), and
# checks/m1_replica_a9_raw.py (GitHub releases m1-campaign-2026-12-18 and m1-replica-a9-2026-12-25,
# 430 MB each; usage in its header). See README.md.
set -uo pipefail
cd "$(dirname "$0")/.."
case "$*" in ""|--strict) ;; *) echo "usage: checks/run_all.sh [--strict]"; exit 2 ;; esac
[ -z "$(git status --porcelain -- checks)" ] || { echo "checks/ has uncommitted or untracked files"; exit 2; }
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
job edge_sharpe_sensitivity "${PY[@]}" python checks/edge_sharpe_sensitivity.py
job exec_paper "${PY[@]}" python checks/exec_paper.py
job exec_results "${PY[@]}" python checks/exec_results.py
job m1_exposure_modes "${PY[@]}" python checks/m1_exposure_modes.py
job m1_replica_a9 "${PY[@]}" python checks/m1_replica_a9.py
job m1_regimes "${PY[@]}" python checks/m1_regimes.py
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
job m1_systems in_dir experiments/m1 uv run -q python ../../checks/m1_systems.py
job compare_outputs "${PY[@]}" python checks/compare_outputs.py --self-test

fail=0
for name in "${!PID[@]}"; do
    if wait "${PID[$name]}"; then echo "ok    $name"; else echo "FAIL  $name ($LOG/$name.log)"; fail=1; fi
done
"${PY[@]}" python checks/compare_outputs.py "${1:---restore}" || fail=1
exit $fail
