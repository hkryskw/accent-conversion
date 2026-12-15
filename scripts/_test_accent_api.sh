#!/bin/bash
set -e
cd /mnt/d/自研模型/accent-conversion
/root/ac-env/bin/python -m py_compile accent_api.py
echo COMPILE_OK
/root/ac-env/bin/python -u accent_api.py repair \
  --wav samples/rec17/rec17.wav --text "心からの自信が満ちた" \
  --out samples/rec17/rec17_api_test.wav --json /tmp/api_test.json 2>&1 \
  | grep -v -e pkg_resources -e UserWarning -e 'WARNING: JPCommon' -e 'warnings.warn'
