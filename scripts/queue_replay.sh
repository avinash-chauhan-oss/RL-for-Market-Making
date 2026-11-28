#!/usr/bin/env bash
# Real-data queue: PPO trained on replay training days (Mar 4-17), tested on held-out days (Mar 18-30).
# Hyperparameters chosen on the validation split (scripts/queue_replayhp.sh): rich features, 256 envs.
# Runs one at a time (memory). Skips finished runs.
cd "$(dirname "$0")/.."
run() { # rule rebate seed
  out="results/replay/ppo_$1_rb$2_rich_s$3.json"; [ -f "$out" ] && return
  python3 scripts/train_replay.py --fill_rule "$1" --rebate_bp "$2" --seed "$3" --features rich --n_envs 256 --log_std -1 \
    --steps 15000000 > "results/logs/replay_ppo_$1_rb$2_s$3.log" 2>&1 && tail -n1 "results/logs/replay_ppo_$1_rb$2_s$3.log"
}
for s in 0 1 2 3 4; do for rb in 0 1 0.5; do run through $rb $s; done; done
for s in 0 1 2; do run at 0 $s; done
for s in 0 1 2 3 4; do
  [ -f "results/replay/sim2real_s$s.json" ] || python3 scripts/train_sim2real.py --seed $s > "results/logs/sim2real_s$s.log" 2>&1
done
echo queue_replay_DONE
