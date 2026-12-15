#!/bin/bash
set -u
pkill -f 'parallel_wavegan[.]bin[.]train' && echo killed || echo "nothing to kill"
sleep 2
EXP=/mnt/d/自研模型/accent-conversion/checkpoints/pwg_jvs
mkdir -p "$EXP"
rm -rf "$EXP/checkpoint" "$EXP/validator" 2>/dev/null
cd /mnt/d/自研模型/accent-conversion
setsid nohup /root/espnet-env/bin/python -m parallel_wavegan.bin.train \
  --config "$EXP/config.yaml" --train-dumpdir /root/pwg_male --dev-dumpdir /root/pwg_male \
  --outdir "$EXP" > /root/pwg_train.log 2>&1 < /dev/null &
sleep 75
tail -c 500 /root/pwg_train.log
echo
echo "--- gpu ---"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
