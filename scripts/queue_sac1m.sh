#!/usr/bin/env bash
# SAC with 1M steps on every setting of the main grid, 5 seeds (fresh runs, same settings as the 300k grid).
cd "$(dirname "$0")/.."
for p in base signal jumps adverse latency kappa_mis; do for s in 0 1 2 3 4; do echo "$p $s"; done; done |
  xargs -P 4 -L 1 sh -c 'f=results/runs/sac_$0_s$1_1m.json; [ -f $f ] && exit 0; python3 scripts/train.py --algo sac --preset $0 --seed $1 --steps 1000000 --tag _1m > results/logs/sac_$0_s$1_1m.log 2>&1; tail -n1 results/logs/sac_$0_s$1_1m.log'
echo queue_sac1m_DONE
