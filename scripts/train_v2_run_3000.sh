#!/bin/bash
# Phase 4b: 3000-step V2 CFM fine-tune (fresh run, same corpus/config as ja_accent_v1).
set -u
cd /mnt/d/自研模型/seed-vc
PY=/root/ac-env/bin/python
LOG=/mnt/d/自研模型/accent-conversion/checkpoints/train_ja_accent_v2_3000.log

mkdir -p checkpoints
if [ ! -e checkpoints/hf_cache ]; then
  ln -s /root/.cache/huggingface/hub checkpoints/hf_cache
fi

echo "=== GPU before ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

echo "=== TRAIN3000 START $(date -Is) ===" | tee "$LOG"
$PY -u train_v2.py \
  --config configs/v2/vc_wrapper.yaml \
  --dataset-dir /mnt/d/自研模型/accent-conversion/paired_train \
  --run-name ja_accent_v2_3000 \
  --batch-size 2 \
  --max-steps 3000 \
  --max-epochs 1000 \
  --save-every 500 \
  --num-workers 0 \
  --train-cfm 2>&1 | tee -a "$LOG" | grep -E 'Iteration|Saving|Saved|Epoch [0-9]+ completed|max steps|Error|Traceback'

echo "=== TRAIN3000 END $(date -Is) ===" | tee -a "$LOG"
ls -la runs/ja_accent_v2_3000 2>/dev/null
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
