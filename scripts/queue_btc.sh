#!/bin/bash
# PPO on the BTC-calibrated simulator (presets btc_*), 5 seeds per setting, 256 environments, 2e7 steps.
cd "$(dirname "$0")/.."
mkdir -p results/logs
jobs=()
for s in 0 1 2 3 4; do for p in btc_base btc_signal btc_kappa_mis btc_adverse btc_latency; do
  name="ppo_${p}_s${s}_b256"
  [ -f results/runs/${name}.json ] || jobs+=("python scripts/train.py --algo ppo --preset $p --seed $s --steps 20000000 --n_envs 256 --tag _b256 > results/logs/${name}.log 2>&1")
done; done
printf '%s\n' "${jobs[@]}" | xargs -P ${PAR:-3} -I{} bash -c "{}"
