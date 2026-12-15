#!/usr/bin/env bash
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC" || exit 1

echo "######## 1. correct pairing (take is 006, judged as 006) ########"
/root/ac-env/bin/python scripts/sentence_standard.py check \
    --utt VOICEACTRESS100_006 --wav samples/VOICEACTRESS100_003_standard.wav 2>&1 \
  | grep -v -e pkg_resources -e UserWarning -e "warnings.warn"
echo "  [exit=$?]"

echo
echo "######## 2. WRONG pairing (take is 006, judged as 003) -> must refuse ########"
/root/ac-env/bin/python scripts/sentence_standard.py check \
    --utt VOICEACTRESS100_003 --wav samples/VOICEACTRESS100_003_standard.wav 2>&1 \
  | grep -v -e pkg_resources -e UserWarning -e "warnings.warn"
echo "  [exit=$?]"
