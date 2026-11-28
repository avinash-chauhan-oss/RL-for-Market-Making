#!/usr/bin/env bash
# Learning curves for the appendix (PPO 5M steps, SAC 1M steps; base and signal; 2 seeds).
cd "$(dirname "$0")/.."
for pr in base signal; do for s in 0 1; do
  echo "sac $pr $s 1000000 50000"; echo "ppo $pr $s 5000000 250000"
done; done | xargs -P 4 -L 1 sh -c 'f=results/curves/$0_$1_s$2.json; grep -q "\"done\"" $f 2>/dev/null && exit 0; python3 scripts/learning_curves.py --algo $0 --preset $1 --seed $2 --steps $3 --every $4 > results/logs/curve_$0_$1_s$2.log 2>&1; tail -n1 results/logs/curve_$0_$1_s$2.log'
echo queue_curves_DONE
