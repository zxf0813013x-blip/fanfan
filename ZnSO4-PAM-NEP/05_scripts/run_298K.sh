#!/usr/bin/env bash
# Portable GPUMD launcher for the 9 formal 298 K electrolyte trajectories.
# Usage:
#   bash 05_scripts/run_298K.sh --check          # Verify inputs only
#   bash 05_scripts/run_298K.sh                  # Run all 9 systems
#   bash 05_scripts/run_298K.sh 3-P3.0           # Run a single system
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
GPUMD_BIN="${GPUMD_BIN:-gpumd}"
POT="$REPO_ROOT/01_potential/nep.txt"
RUN_IN="$REPO_ROOT/03_md_inputs/298K_9systems/run_298K.in"
ALL_SYSTEMS=(1-P0 2-P1.5 3-P3.0 4-P4.5 5-P6.0 6-Z0 7-Z1.5 8-Z4.5 9-Z6.0)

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
  TARGETS=("${ALL_SYSTEMS[@]}")
fi

[[ -f "$POT" ]] || { echo "ERROR: Missing potential $POT" >&2; exit 1; }
[[ -f "$RUN_IN" ]] || { echo "ERROR: Missing input $RUN_IN" >&2; exit 1; }

for sys in "${TARGETS[@]}"; do
  model="$REPO_ROOT/03_md_inputs/298K_9systems/$sys/model.xyz"
  [[ -f "$model" ]] || { echo "ERROR: Missing structure $model" >&2; exit 1; }
done

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "OK: Verified potential, run_298K.in, and initial model.xyz for ${#TARGETS[@]} system(s)."
  exit 0
fi

command -v "$GPUMD_BIN" >/dev/null 2>&1 || {
  echo "ERROR: GPUMD executable '$GPUMD_BIN' not found. Set GPUMD_BIN=/path/to/gpumd." >&2
  exit 1
}

for sys in "${TARGETS[@]}"; do
  workdir="$REPO_ROOT/runs/298K/$sys"
  mkdir -p "$workdir"
  cp "$POT" "$workdir/nep.txt"
  cp "$RUN_IN" "$workdir/run.in"
  cp "$REPO_ROOT/03_md_inputs/298K_9systems/$sys/model.xyz" "$workdir/model.xyz"
  echo "=== Running 298 K formal MD: $sys ==="
  (cd "$workdir" && "$GPUMD_BIN" > md.log 2>&1)
  echo "Completed: $sys"
done
