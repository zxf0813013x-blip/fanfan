#!/usr/bin/env bash
# Portable GPUMD launcher for the 20 multi-temperature trajectories (5 PAM x 253/278/318/338 K).
# Each trajectory starts from the corresponding 298 K equilibrated box (restart_298K.xyz).
# Usage:
#   bash 05_scripts/run_multitemp.sh --check          # Verify inputs only
#   bash 05_scripts/run_multitemp.sh                  # Run all 20 trajectories
#   bash 05_scripts/run_multitemp.sh 3-P3.0_253K      # Run a single case
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
GPUMD_BIN="${GPUMD_BIN:-gpumd}"
POT="$REPO_ROOT/01_potential/nep.txt"
SYSTEMS=(1-P0 2-P1.5 3-P3.0 4-P4.5 5-P6.0)
TEMPS=(253K 278K 318K 338K)

ALL_CASES=()
for sys in "${SYSTEMS[@]}"; do
  for T in "${TEMPS[@]}"; do
    ALL_CASES+=("${sys}_${T}")
  done
done

CHECK_ONLY=0
TARGETS=()
for arg in "$@"; do
  if [[ "$arg" == "--check" ]]; then
    CHECK_ONLY=1
  else
    TARGETS+=("$arg")
  fi
done
if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=("${ALL_CASES[@]}")
fi

[[ -f "$POT" ]] || { echo "ERROR: Missing potential $POT" >&2; exit 1; }

for case_id in "${TARGETS[@]}"; do
  sys="${case_id%_*}"
  T="${case_id##*_}"
  model="$REPO_ROOT/03_md_inputs/298K_9systems/$sys/restart_298K.xyz"
  run_in="$REPO_ROOT/03_md_inputs/MultiTemp_253_338K/run_${T}.in"
  [[ -f "$model" ]] || { echo "ERROR: Missing 298 K restart structure $model" >&2; exit 1; }
  [[ -f "$run_in" ]] || { echo "ERROR: Missing temperature input $run_in" >&2; exit 1; }
done

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "OK: Verified potential, run_<T>.in, and 298 K restart structures for ${#TARGETS[@]} case(s)."
  exit 0
fi

command -v "$GPUMD_BIN" >/dev/null 2>&1 || {
  echo "ERROR: GPUMD executable '$GPUMD_BIN' not found. Set GPUMD_BIN=/path/to/gpumd." >&2
  exit 1
}

for case_id in "${TARGETS[@]}"; do
  sys="${case_id%_*}"
  T="${case_id##*_}"
  workdir="$REPO_ROOT/runs/MultiTemp/$case_id"
  mkdir -p "$workdir"
  cp "$POT" "$workdir/nep.txt"
  cp "$REPO_ROOT/03_md_inputs/MultiTemp_253_338K/run_${T}.in" "$workdir/run.in"
  cp "$REPO_ROOT/03_md_inputs/298K_9systems/$sys/restart_298K.xyz" "$workdir/model.xyz"
  echo "=== Running Multi-T formal MD: $case_id ==="
  (cd "$workdir" && "$GPUMD_BIN" > md.log 2>&1)
  echo "Completed: $case_id"
done
