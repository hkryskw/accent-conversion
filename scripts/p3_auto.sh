#!/bin/bash
# Chain: wait for the 10 ms CTC run and the 22 kHz mel cache, then train FastSpeech2.
set -u
AC=/mnt/d/自研模型/accent-conversion
PY=/root/ac-env/bin/python
LOG=$AC/dataset/ctc/p3_auto.log
MELDIR=$AC/dataset/mel22
TOTAL=12347

echo "=== waiting for ctc_model_d1 ===" | tee "$LOG"
while pgrep -f "train_ctc.py.*ctc_model_d1" >/dev/null 2>&1; do sleep 30; done
echo "ctc finished $(date -Is)" | tee -a "$LOG"

echo "=== waiting for mel22 cache ===" | tee -a "$LOG"
for i in $(seq 1 240); do
  n=$(ls "$MELDIR" 2>/dev/null | wc -l)
  [ "$n" -ge "$TOTAL" ] && break
  sleep 30
done
n=$(ls "$MELDIR" 2>/dev/null | wc -l)
echo "mel22 files=$n" | tee -a "$LOG"

echo "=== training FastSpeech2 ===" | tee -a "$LOG"
$PY "$AC/scripts/train_fs2.py" --epochs 40 --batch 16 2>&1 | tee -a "$LOG"
echo "=== FS2 DONE $(date -Is) ===" | tee -a "$LOG"
