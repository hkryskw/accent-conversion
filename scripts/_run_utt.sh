#!/usr/bin/env bash
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC" || exit 1
UTT="VOICEACTRESS100_006"
for tag in standard flat; do
  echo
  echo "############ $UTT  /  $tag ############"
  /root/ac-env/bin/python scripts/sentence_standard.py check \
      --utt "$UTT" \
      --wav "samples/VOICEACTRESS100_003_${tag}.wav" 2>&1 \
    | grep -v -e pkg_resources -e UserWarning -e "warnings.warn"
  echo "  [exit=$?]"
done
