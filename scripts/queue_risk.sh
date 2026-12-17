#!/bin/bash
# PPO in the alpha-signal setting at higher inventory aversion (risk-averse comparison).
cd "$(dirname "$0")/.."
jobs=()
for phi in 2.0 10.0; do for s in 0 1 2 3 4; do
  name="ppo_signal_s${s}_phi${phi}"
  [ -f results/runs/${name}.json ] || jobs+=("python scripts/train.py --algo ppo --preset signal --seed $s --steps 5000000 --tag _phi${phi} --set phi=${phi} > results/logs/${name}.log 2>&1")
done; done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -I{} bash -c "{}"
