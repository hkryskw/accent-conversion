#!/usr/bin/env bash
# Confirm the in-pipeline r_after now matches the honest scaled-boundary measurement.
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
/root/ac-env/bin/python -m py_compile scripts/sentence_repair.py && echo COMPILE_OK

echo "=== 003_take1（会变速，scale≠1）==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/VOICEACTRESS100_003_standard_take1.wav --utt VOICEACTRESS100_003 \
    --engine world --tempo-native --out samples/_verify_003.wav 2>&1 \
  | grep -E 'r_before|r_after|r_after_method'

echo
echo "=== take2（不变速）==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/colleague2/take2.wav --text 'インターネット' --engine world \
    --out samples/_verify_take2.wav 2>&1 \
  | grep -E 'r_before|r_after|r_after_method'

echo
echo "=== take1（不变速）==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/colleague/test-test.wav --text 'すみません こんにちは' --engine world \
    --out samples/_verify_take1.wav 2>&1 \
  | grep -E 'r_before|r_after|r_after_method'
