#!/bin/bash
# Wait for the 20 ms CTC training to finish, then run P2 automatically.
set -u
AC=/mnt/d/自研模型/accent-conversion
PY=/root/ac-env/bin/python
LOG=$AC/dataset/ctc/p2_auto.log

echo "=== waiting for train_ctc (d2) ===" | tee "$LOG"
while pgrep -f "train_ctc.py.*ctc_model_d2" >/dev/null 2>&1; do
  sleep 20
done
echo "training finished at $(date -Is)" | tee -a "$LOG"

if [ ! -f "$AC/dataset/ctc/ctc_model_d2.pt" ]; then
  echo "NO CHECKPOINT, aborting" | tee -a "$LOG"
  exit 2
fi

echo "=== P2: performance skeleton ===" | tee -a "$LOG"
$PY "$AC/scripts/p2_skeleton.py" --ckpt "$AC/dataset/ctc/ctc_model_d2.pt" 2>&1 | tee -a "$LOG"
echo "=== P2 DONE $(date -Is) ===" | tee -a "$LOG"
