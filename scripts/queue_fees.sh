#!/usr/bin/env bash
# Maker-fee scenarios (revision, Dec 2026): baselines and replay PPO at a 1 bp and 2 bp maker fee
# (negative rebate), trade-through fills, same configuration as scripts/queue_replay.sh.
cd "$(dirname "$0")/.."
python3 scripts/replay_baselines.py through -1 -2 > results/logs/replay_baselines_fees.log 2>&1 &
run() { # rebate seed
  out="results/replay/ppo_through_rb$1_rich_s$2.json"; [ -f "$out" ] && return
  python3 scripts/train_replay.py --fill_rule through --rebate_bp "$1" --seed "$2" --features rich --n_envs 256 --log_std -1 \
    --steps 15000000 > "results/logs/replay_ppo_through_rb$1_s$2.log" 2>&1 && tail -n1 "results/logs/replay_ppo_through_rb$1_s$2.log"
}
wait  # baselines first (memory)
for s in 0 1 2 3 4; do run -1 $s & run -2 $s; wait; done
wait
echo queue_fees_DONE
