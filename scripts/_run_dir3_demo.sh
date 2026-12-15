#!/bin/bash
set -u
AC=/mnt/d/自研模型/accent-conversion
OUT=$AC/samples/rec16/dir3
PY=/root/ac-env/bin/python
ML=/root/mlenv/bin/python

echo "=== 1. ASR of TTS (native pronunciation check) ==="
$ML $AC/scripts/ac_asr.py /tmp/tts14_asr.json "$OUT/tts.wav" 2>&1 | grep '\[asr\]'

echo
echo "=== 2. Seed-VC -> learner timbre ==="
mkdir -p "$OUT/sv"
cd /mnt/d/自研模型/seed-vc
$PY inference.py --source "$OUT/tts.wav" --target "$AC/samples/rec16/rec16.wav" \
  --output "$OUT/sv" --diffusion-steps 30 --fp16 True 2>&1 | tail -8

echo
echo "=== files ==="
ls -la "$OUT/sv"

echo
echo "=== 3. ASR of converted output ==="
for f in "$OUT"/sv/*.wav; do
  [ -f "$f" ] || continue
  $ML $AC/scripts/ac_asr.py /tmp/sv14_asr.json "$f" 2>&1 | grep '\[asr\]'
done
