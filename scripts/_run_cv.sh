#!/bin/bash
cd /mnt/d/自研模型/accent-conversion || exit 1
mkdir -p logs/cv
for fold in 0 1 2 3 4; do
  for seed in 0 1 2; do
    echo "$fold $seed"
  done
done | xargs -P 3 -n 2 bash -c '/root/ac-env/bin/python -u scripts/probe_cv.py --fold $0 --seed $1 > logs/cv/fold$0_seed$1.log 2>&1'
echo ALL_DONE
