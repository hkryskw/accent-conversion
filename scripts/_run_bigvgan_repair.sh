#!/bin/bash
set -e
cd /mnt/d/自研模型/accent-conversion
/root/ac-env/bin/python -m py_compile scripts/sentence_repair.py \
  scripts/repair_paragraph.py scripts/repair_with_style.py
echo COMPILE_OK
/root/ac-env/bin/python -u scripts/repair_paragraph.py \
  --wav samples/long1/long13.wav \
  --text-file samples/long1/ref.txt \
  --out samples/long1/long13_bigvgan.wav \
  --engine bigvgan 2>&1 \
  | grep -v -e pkg_resources -e UserWarning -e 'WARNING: JPCommon' -e FutureWarning \
            -e WeightNorm -e 'Loading weights' -e 'Removing weight norm' -e 'warnings.warn'
