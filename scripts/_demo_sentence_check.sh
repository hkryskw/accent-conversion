#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
for s in jvs098 jvs100; do
  echo "===== $s ====="
  /root/ac-env/bin/python scripts/sentence_standard.py check \
      --utt VOICEACTRESS100_001 --jvs-spk "$s" 2>&1 \
    | grep -v -e Warning -e pkg_resources
done
