#!/bin/bash
set -e
cd /mnt/d/自研模型/accent-conversion/release
/root/ac-env/bin/python -u accent_api.py repair \
  --wav ../samples/rec17/rec17.wav --text "心からの自信が満ちた" \
  --out /tmp/release_test.wav --json /tmp/release_test.json 2>&1 \
  | grep -v -e pkg_resources -e UserWarning -e 'WARNING: JPCommon' -e 'warnings.warn'
echo
/root/ac-env/bin/python -u accent_api.py analyze \
  --wav ../samples/rec17/rec17.wav --text "心からの自信が満ちた" 2>&1 \
  | grep -v -e pkg_resources -e UserWarning -e 'WARNING: JPCommon' -e 'warnings.warn' \
  | head -30
