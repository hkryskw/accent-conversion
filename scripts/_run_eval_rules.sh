#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
/root/ac-env/bin/python -u scripts/evaluate_sentence_rules.py 2>&1 \
  | grep -v -e Warning -e pkg_resources
echo "### exit=$?"
