#!/bin/bash
set -u
pkill -f train_v2.py 2>/dev/null && echo "killed train_v2" || echo "no train_v2 process"
sleep 2
cd /mnt/d/自研模型/seed-vc
rm -f checkpoints/hf_cache
ln -s /root/.cache/huggingface/hub checkpoints/hf_cache
echo "symlink -> $(readlink -f checkpoints/hf_cache)"
echo "--- hub contents ---"
ls checkpoints/hf_cache | head
echo "--- remove duplicated root-level caches (reclaim) ---"
rm -rf /root/.cache/huggingface/models--facebook--hubert-large-ll60k \
       /root/.cache/huggingface/models--openai--whisper-small
du -sh /root/.cache/huggingface
echo "--- gpu idle? ---"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
