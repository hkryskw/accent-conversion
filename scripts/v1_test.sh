#!/bin/bash
set -u
cd /mnt/d/自研模型/seed-vc
PY=/root/ac-env/bin/python
AC=/mnt/d/自研模型/accent-conversion
RAW=$AC/test_inbox/out/massugu-test_raw.wav
OUT=$AC/test_inbox/out/_work/v1_out
mkdir -p "$OUT"
echo "=== V1 zero-shot (self reference) ==="
$PY inference.py --source "$RAW" --target "$RAW" --output "$OUT" \
  --diffusion-steps 30 --fp16 True --auto-f0-adjust False 2>&1 | tail -5
ls -la "$OUT"
