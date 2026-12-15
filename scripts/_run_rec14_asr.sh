#!/bin/bash
set -e
cd /mnt/d/自研模型/accent-conversion
mkdir -p samples/rec14
# decode stereo 48k -> mono 48k (keep the original sample rate for repair)
ffmpeg -y -v error -i "/mnt/c/Users/yasuk/Documents/录音/录音 (14).wav" \
  -ac 1 -ar 48000 samples/rec14/rec14.wav
cp "/mnt/c/Users/yasuk/Documents/录音/录音 (14).wav" samples/rec14/rec14_orig.wav 2>/dev/null || true
ls -la samples/rec14/
# ASR
/root/mlenv/bin/python /mnt/d/自研模型/accent-conversion/scripts/ac_asr.py \
  samples/rec14/rec14_asr.json samples/rec14/rec14.wav 2>&1 | tail -5
cat samples/rec14/rec14_asr.json
