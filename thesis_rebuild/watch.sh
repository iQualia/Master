#!/bin/bash
# Exits (and reports) when: all seeds passed the target stage, a seed is stuck >LIMIT episodes in one stage, or a run died.
cd "$(dirname "$0")"; TARGET=${1:-2}; LIMIT=${2:-900}
while true; do
  for s in 1 2 3; do
    f=runs/seed$s/episodes.csv
    stage=$(tail -1 $f | cut -d, -f2); total=$(($(wc -l < $f)-1))
    last=$(tail -n +2 runs/seed$s/stage_transitions.csv | tail -1 | cut -d, -f1); in_stage=$((total-${last:-0}))
    eval "st$s=$stage"
    if [ "$stage" -lt 5 ] && [ "$in_stage" -gt "$LIMIT" ]; then echo "STUCK seed$s: stage $stage for $in_stage episodes"; exit 0; fi
  done
  [ "$(pgrep -fc 'train.py --seed')" -lt 3 ] && { echo "A RUN STOPPED"; tail -3 logs/seed*.log; exit 0; }
  if [ "$st1" -ge "$TARGET" ] && [ "$st2" -ge "$TARGET" ] && [ "$st3" -ge "$TARGET" ]; then echo "ALL SEEDS REACHED STAGE $TARGET"; cat runs/seed*/stage_transitions.csv; exit 0; fi
  sleep 60
done
