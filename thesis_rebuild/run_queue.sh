#!/bin/bash
# run_queue.sh JOBFILE PARALLEL : runs evaluate.py once per line of JOBFILE
cd "$(dirname "$0")"
xargs -a "$1" -P "$2" -L 1 sh -c 'n=$(echo "$@" | awk "{print \$2}"); ../.venv/bin/python evaluate.py "$@" > logs/eval_$n.log 2>&1' _
echo QUEUE DONE
