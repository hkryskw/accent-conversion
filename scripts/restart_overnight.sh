#!/bin/bash
# Restart the orchestrator cleanly (kill by PID, no pattern matching games).
old=$(pgrep -f 'scripts/overnight[.]sh$' | head -1)
if [ -n "$old" ]; then
  echo "killing old orchestrator $old"
  kill "$old"
  sleep 2
fi
bash /mnt/d/自研模型/accent-conversion/scripts/start_overnight.sh
