#!/bin/bash
# Wait for the FastSpeech2V2 run, then adapt + synthesise + check intelligibility.
set -u
AC=/mnt/d/自研模型/accent-conversion
PY=/root/ac-env/bin/python
LOG=$AC/dataset/chainv2.log
exec >> "$LOG" 2>&1

echo "=== chain started $(date -Is)"
while pgrep -f 'train_fs2_v2[.]py' >/dev/null 2>&1; do sleep 60; done
echo "$(date -Is) training finished"

[ -f "$AC/checkpoints/fs2v2_jvs.pt" ] || { echo "no checkpoint"; exit 0; }

timeout 3600 "$PY" "$AC/scripts/p4_adapt_v2.py"
echo "$(date -Is) p4v2 exit=$?"

/root/mlenv/bin/python "$AC/scripts/ac_asr.py" /tmp/p4v2_asr.json \
  "$AC"/baseline_outputs/p4v2_synth/s01_bypass.wav \
  "$AC"/baseline_outputs/p4v2_synth/s10_bypass.wav 2>&1 | sed 's/^/[asr] /'

echo "=== chain done $(date -Is)"
