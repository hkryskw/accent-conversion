#!/bin/bash
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
O=$AC/test_inbox/out
for f in 20 26; do
  $PY "$AC/scripts/reverb_check.py" \
    --raw "$O/massugu-test_raw.wav" --keep "$O/massugu-test_keep.wav" \
    --gate-out "$O/massugu_gate$f.wav" --floor-db "-$f" 2>&1 | grep -E '=>|dynamic'
  echo "--- floor -$f done"
done
ls -la "$O"/massugu_gate*.wav
