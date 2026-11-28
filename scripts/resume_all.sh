#!/usr/bin/env bash
# Restart any unfinished background work (every queue skips finished runs), then refresh the backup.
cd "$(dirname "$0")/.."
mkdir -p results/logs
started=""
start() { # name, pattern, command
  if ! pgrep -f "$2" >/dev/null; then nohup bash -c "$3" >> "results/logs/$1.out" 2>&1 & started="$started $1"; fi
}
[ "$(ls data/bars_100ms 2>/dev/null | wc -l)" -lt 27 ] && start data100 "data_pipeline.py" "BAR_MS=100 python3 scripts/data_pipeline.py 2024-03-04 2024-03-31"
grep -q PHASE2_DONE results/logs/phase2.out 2>/dev/null || start phase2 "run_phase2.sh" "scripts/run_phase2.sh"
grep -q MULTI_DONE results/logs/multi.out 2>/dev/null || start multi "run_multi.sh" "scripts/run_multi.sh"
for q in scripts/queue_*.sh; do  # later work queues; each writes <NAME>_DONE when finished
  [ -f "$q" ] || continue; n=$(basename "$q" .sh)
  grep -q "${n}_DONE" "results/logs/$n.out" 2>/dev/null || start "$n" "$q" "$q"
done
echo "restarted:${started:- none}"
