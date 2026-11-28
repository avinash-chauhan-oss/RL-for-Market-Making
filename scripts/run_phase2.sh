#!/usr/bin/env bash
# Phase 2: latency-aware and randomized PPO, strength sweeps, then SAC (5 seeds, 300k steps).
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f run_grid.sh >/dev/null; do sleep 10; done
JOBS=3 scripts/run_grid.sh ppo 5000000 "latency_obs randomized" 10
JOBS=3 SEEDS=3 scripts/run_sweep.sh
JOBS=3 scripts/run_grid.sh sac 300000 "base signal jumps adverse latency kappa_mis" 5
echo PHASE2_DONE
