#!/bin/bash
cd /mnt/d/自研模型/accent-conversion || exit 1
for fold in 1 2 3 4; do
  /root/ac-env/bin/python -u scripts/probe_cv.py --fold "$fold" --seed 0 > "logs/cv/fold${fold}_seed0.log" 2>&1
done
echo CV_FOLDS_DONE
