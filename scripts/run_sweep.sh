#!/usr/bin/env bash
# Strength sweeps: vary the size of each misspecification (PPO, 3 seeds each).
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-4}
SEEDS=${SEEDS:-3}
{
  for v in 0.05 0.2 0.3; do echo "adverse adverse_impact $v"; done
  for v in 1 5 8; do echo "latency latency $v"; done
  for v in 5.0 20.0 40.0; do echo "signal signal_beta $v"; done
  for v in 0.75 1.25 2.0; do echo "kappa_mis kappa $v"; done
} | while read preset key val; do
  for s in $(seq 0 $((SEEDS-1))); do echo "$preset $key $val $s"; done
done | xargs -P "$JOBS" -n 4 sh -c '
  tag="_sw_$1$2"
  out="results/runs/ppo_$0_s$3$tag.json"
  [ -f "$out" ] && exit 0
  python3 scripts/train.py --algo ppo --preset "$0" --seed "$3" --steps 5000000 --tag "$tag" --set "$1=$2" \
    > "results/logs/ppo_$0_s$3$tag.log" 2>&1 && tail -1 "results/logs/ppo_$0_s$3$tag.log"'
