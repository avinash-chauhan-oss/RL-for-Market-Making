#!/usr/bin/env bash
# Hyperparameter selection for replay PPO on a validation split (train Mar 4-14, validate Mar 15-17).
# Two at a time: each process holds the mirrored training days in memory (~3 GB).
cd "$(dirname "$0")/.."
for rb in 1 0; do
  echo "$rb _hpA --log_std -1"
  echo "$rb _hpB --log_std -0.5"
  echo "$rb _hpC --log_std -1 --gae 0.8"
  echo "$rb _hpD --log_std -1 --n_envs 256"
done | xargs -P 2 -L 1 sh -c '[ -f "results/replay/ppo_through_rb$0_rich_s0$1_val.json" ] && exit 0; t=$1; shift; python3 scripts/train_replay.py --val --features rich --seed 0 --steps 15000000 --rebate_bp $0 --tag $t "$@" 2>&1 | tail -n1'
echo queue_replayhp_DONE
