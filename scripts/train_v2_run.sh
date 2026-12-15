#!/bin/bash
# Phase 4: Seed-VC V2 CFM fine-tuning on native JVS speaker jvs031.
set -u
cd /mnt/d/自研模型/seed-vc
PY=/root/ac-env/bin/python
LOG=/mnt/d/自研模型/accent-conversion/checkpoints/train_ja_accent_v1.log
mkdir -p /mnt/d/自研模型/accent-conversion/checkpoints

# train_v2.py forces HF_HUB_CACHE=./checkpoints/hf_cache; point it at the warm
# ext4 cache so the frozen whisper/hubert/bigvgan backbones are not re-downloaded
# over the slow /mnt/d 9p mount on every start.
mkdir -p checkpoints
if [ ! -e checkpoints/hf_cache ]; then
  ln -s /root/.cache/huggingface checkpoints/hf_cache
fi
echo "hf_cache -> $(readlink -f checkpoints/hf_cache)"

echo "=== GPU before ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

echo "=== TRAIN START $(date -Is) ===" | tee "$LOG"
$PY -u train_v2.py \
  --config configs/v2/vc_wrapper.yaml \
  --dataset-dir /mnt/d/自研模型/accent-conversion/paired_train \
  --run-name ja_accent_v1 \
  --batch-size 2 \
  --max-steps 1000 \
  --max-epochs 1000 \
  --save-every 250 \
  --num-workers 0 \
  --train-cfm 2>&1 | tee -a "$LOG"

echo "=== TRAIN END $(date -Is) ===" | tee -a "$LOG"
echo "=== runs ==="
ls -la runs/ja_accent_v1 2>/dev/null
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
