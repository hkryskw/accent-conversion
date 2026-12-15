#!/bin/bash
# Idempotent launcher: only one orchestrator instance, started detached.
S=/mnt/d/自研模型/accent-conversion/scripts/overnight.sh
LOG=/mnt/d/自研模型/accent-conversion/dataset/overnight.log
if pgrep -f 'scripts/overnight[.]sh$' >/dev/null 2>&1; then
  echo "already running:"
  pgrep -af 'scripts/overnight[.]sh$'
  exit 0
fi
setsid nohup bash "$S" >>"$LOG" 2>&1 < /dev/null &
sleep 2
echo "started:"
pgrep -af 'scripts/overnight[.]sh$'
echo "--- log tail ---"
tail -3 "$LOG"
