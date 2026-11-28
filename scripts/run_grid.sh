#!/usr/bin/env bash
# Run the full experiment grid, 4 jobs in parallel.
# Usage: scripts/run_grid.sh ppo 5000000 "base signal jumps adverse latency kappa_mis" 10
set -euo pipefail
ALGO=${1:-ppo}
STEPS=${2:-5000000}
PRESETS=${3:-"base signal jumps adverse latency kappa_mis"}
SEEDS=${4:-10}
JOBS=${JOBS:-4}
cd "$(dirname "$0")/.."
mkdir -p results/logs
for p in $PRESETS; do
  for s in $(seq 0 $((SEEDS-1))); do
    if [ ! -f "results/runs/${ALGO}_${p}_s${s}.json" ]; then
      echo "$p $s"
    fi
  done
done | xargs -P "$JOBS" -n 2 sh -c 'python3 scripts/train.py --algo '"$ALGO"' --preset "$0" --seed "$1" --steps '"$STEPS"' > results/logs/'"$ALGO"'_"$0"_s"$1".log 2>&1 && tail -1 results/logs/'"$ALGO"'_"$0"_s"$1".log'
