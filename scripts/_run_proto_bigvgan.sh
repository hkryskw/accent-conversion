#!/bin/bash
set -e
cd /mnt/d/自研模型/accent-conversion
/root/ac-env/bin/python -u scripts/_proto_bigvgan.py 2>&1 \
  | grep -v -e pkg_resources -e UserWarning -e 'WARNING: JPCommon' -e FutureWarning \
            -e WeightNorm -e 'Loading weights' -e 'Removing weight norm'
