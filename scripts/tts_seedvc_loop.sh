#!/bin/bash
# TTS -> Seed-VC(learner timbre) closed loop for the mitte example.
set -u
AC=/mnt/d/自研模型/accent-conversion
OUT=$AC/baseline_outputs/tts_mid
REF=$AC/my_shadowing_16k/s10.wav
PY=/root/ac-env/bin/python
ML=/root/mlenv/bin/python

echo "=== 1. ASR of the TTS output ==="
$ML $AC/scripts/ac_asr.py /tmp/tts_asr.json "$OUT/mitte_correct.wav" "$OUT/s10_correct.wav" 2>&1 | grep '\[asr\]'

echo
echo "=== 2. Seed-VC: convert TTS to the learner's timbre ==="
mkdir -p "$OUT/sv"
cd /mnt/d/自研模型/seed-vc
$PY inference.py --source "$OUT/mitte_correct.wav" --target "$REF" \
  --output "$OUT/sv" --diffusion-steps 30 --fp16 True 2>&1 | tail -3

ls -la "$OUT/sv" 2>/dev/null

echo
echo "=== 3. ASR of the converted output ==="
for f in "$OUT"/sv/*.wav; do
  [ -f "$f" ] || continue
  $ML $AC/scripts/ac_asr.py /tmp/sv_asr.json "$f" 2>&1 | grep '\[asr\]'
done
