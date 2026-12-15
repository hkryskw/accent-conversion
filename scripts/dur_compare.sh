#!/bin/bash
OUT=/mnt/d/自研模型/accent-conversion/test_inbox/out
W=$OUT/_work
for f in "$OUT"/massugu-test_raw.wav "$W"/massugu-test_tts.wav "$W"/massugu-test_fit.wav \
         "$OUT"/massugu-test_keep.wav "$OUT"/massugu-test_fit.wav "$OUT"/massugu-test_tts.wav; do
  [ -f "$f" ] || { echo "missing $f"; continue; }
  d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")
  printf '%-46s %s s\n' "$(basename "$f")" "$d"
done
