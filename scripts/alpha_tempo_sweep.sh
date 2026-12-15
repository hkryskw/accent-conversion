#!/bin/bash
# Alpha sweep on the repaired massugu take: how close to native tempo do you want?
set -u
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
OUT=$AC/test_inbox/out
NATIVE=2.96
SRC=$OUT/massugu-test_repair.wav

for a in 0.3 0.5 0.7; do
  tag=${a/./}
  $PY "$AC/scripts/tempo_alpha.py" --wav "$SRC" --native-sec $NATIVE --alpha "$a" \
      --out "$OUT/massugu_repair_a$tag.wav" 2>&1
  echo "---"
done
for f in "$OUT"/massugu_repair_a*.wav; do
  printf '%-40s %s s\n' "$(basename "$f")" "$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")"
done
