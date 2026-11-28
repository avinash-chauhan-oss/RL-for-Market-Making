#!/usr/bin/env bash
# Competing market makers: self-play (M=2,3; 5 seeds), then best responses.
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f run_phase2.sh >/dev/null; do sleep 20; done
run() { name=$1; shift; [ -f "results/multi/$name.json" ] || python3 scripts/train_multi.py "$@" > "results/logs/multi_$name.log" 2>&1; tail -1 "results/logs/multi_$name.log"; }
export -f run
{ for m in 2 3; do for s in 0 1 2 3 4; do echo "selfplay_m${m}_s$s --mode selfplay --makers $m --seed $s"; done; done; } | xargs -P 4 -L 1 bash -c 'run "$@"' _
{ for m in 2 3; do for s in 0 1 2 3 4; do echo "br_m${m}_vs_selfplay_m${m}_s${s}_s$s --mode br --makers $m --against results/multi/selfplay_m${m}_s$s.zip --seed $s"; done; done
  for s in 0 1 2; do echo "br_m2_vs_cj_s$s --mode br --makers 2 --against cj --seed $s"; done; } | xargs -P 4 -L 1 bash -c 'run "$@"' _
echo MULTI_DONE
