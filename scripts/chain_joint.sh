#!/bin/bash
# Wait for the joint training, then run the acceptance test automatically.
set -u
AC=/mnt/d/自研模型/accent-conversion
PY=/root/ac-env/bin/python
LOG=$AC/dataset/chain_joint.log
exec >> "$LOG" 2>&1
echo "=== chain started $(date -Is)"
while pgrep -f 'train_fs2_joint[.]py' >/dev/null 2>&1; do sleep 60; done
echo "$(date -Is) training finished"
[ -f "$AC/checkpoints/fs2_joint.pt" ] || { echo "no checkpoint"; exit 0; }
timeout 3600 "$PY" "$AC/scripts/acceptance_v2.py"
echo "$(date -Is) acceptance exit=$?"
