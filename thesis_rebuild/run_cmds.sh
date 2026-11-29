#!/bin/bash
# run_cmds.sh FILE PARALLEL : runs each line of FILE as a command; log name is the first word after --name
cd "$(dirname "$0")"
xargs -a "$1" -P "$2" -d '\n' -I{} sh -c 'n=$(echo "{}" | sed "s/.*--name \([^ ]*\).*/\1/"); s=$(echo "{}" | cut -d" " -f1 | sed "s/.py//"); ../.venv/bin/python {} > logs/${s}_$n.log 2>&1'
echo QUEUE DONE
