#!/bin/bash
set -u
cd /mnt/d/自研模型/seed-vc
PY=/root/ac-env/bin/python
OUT=/mnt/d/自研模型/accent-conversion/baseline_outputs/smoke
mkdir -p "$OUT"
SRC=/mnt/d/自研模型/test-audio-mono/nigate.wav
REF=/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs031/parallel100/wav24kHz16bit/VOICEACTRESS100_001.wav

echo "=== V2 ZERO-SHOT SMOKE $(date -Is) ==="
echo "src=$SRC"
echo "ref=$REF"
/usr/bin/time -v $PY inference_v2.py \
  --source "$SRC" \
  --target "$REF" \
  --output "$OUT" \
  --convert-style true \
  --diffusion-steps 25 \
  --similarity-cfg-rate 0.7 \
  --intelligibility-cfg-rate 0.7 2>&1 | tail -40

echo "=== outputs ==="
ls -la "$OUT"
echo "=== nvidia-smi ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
echo "=== END $(date -Is) ==="
