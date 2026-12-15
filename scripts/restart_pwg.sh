#!/bin/bash
# Restart vocoder training with a shorter window so it fits in ~20 h.
set -u
pkill -f 'parallel_wavegan[.]bin[.]train' && echo killed || echo "nothing to kill"
sleep 2
EXP=/mnt/d/自研模型/accent-conversion/checkpoints/pwg_jvs
sed -i 's/^batch_max_steps: .*/batch_max_steps: 12000/' "$EXP/config.yaml"
sed -i 's/^train_max_steps: .*/train_max_steps: 120000/' "$EXP/config.yaml"
sed -i 's/^discriminator_train_start_steps: .*/discriminator_train_start_steps: 30000/' "$EXP/config.yaml"
grep -E 'batch_max_steps|train_max_steps|discriminator_train_start' "$EXP/config.yaml"
cd /mnt/d/自研模型/accent-conversion
setsid nohup /root/espnet-env/bin/python -m parallel_wavegan.bin.train \
  --config "$EXP/config.yaml" --train-dumpdir /root/pwg_data --dev-dumpdir /root/pwg_data \
  --outdir "$EXP" > /root/pwg_train.log 2>&1 < /dev/null &
sleep 60
tail -c 400 /root/pwg_train.log
