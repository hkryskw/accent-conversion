#!/usr/bin/env bash
set -u
cd "/mnt/d/自研模型/accent-conversion/test_inbox/out" || exit 1
for f in "箸_report.txt" "橋_report.txt" "massugu-test_report.txt" "imouto_correct_report.txt"; do
  echo "===== $f ====="
  cat "$f"
  echo
done
