#!/usr/bin/env bash
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC" || exit 1

echo "############ take2 判定 ############"
/root/ac-env/bin/python scripts/sentence_standard.py check \
    --utt VOICEACTRESS100_003 \
    --wav samples/VOICEACTRESS100_003_standard_take2.wav 2>&1 \
  | grep -v -e pkg_resources -e UserWarning -e "warnings.warn"

echo
echo "############ take1 vs take2 vs 模板 ############"
/root/ac-env/bin/python scripts/compare_takes.py VOICEACTRESS100_003 \
    samples/VOICEACTRESS100_003_standard_take1.wav \
    samples/VOICEACTRESS100_003_standard_take2.wav 2>&1 \
  | grep -v -e pkg_resources -e UserWarning -e "warnings.warn"
