#!/bin/bash
# Train configurations A-D at the same time, then evaluate them, then write the summary.
# Usage:  bash run_baseline_configs.sh [SEED]      (default seed 1)
# Logs:   logs/baseline_cfg{X}_seed{N}_train.log and _eval.log
set -u
cd "$(dirname "$0")"
SEED=${1:-1}
PY=../.venv/bin/python
mkdir -p logs
for C in A B C D; do
  $PY baseline_configs.py train --config $C --seed $SEED > logs/baseline_cfg${C}_seed${SEED}_train.log 2>&1 &
done
wait
for C in A B C D; do
  $PY baseline_configs.py eval --config $C --seed $SEED > logs/baseline_cfg${C}_seed${SEED}_eval.log 2>&1 &
done
wait
$PY baseline_configs.py summary | tee logs/baseline_configs_summary_seed${SEED}.txt
echo "ALL DONE"
