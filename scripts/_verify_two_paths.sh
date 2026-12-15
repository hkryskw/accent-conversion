#!/usr/bin/env bash
# Verify: (a) missing .txt -> explicit "unjudgeable", (b) present .txt -> accent section.
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC" || exit 1
for pat in "箸" "前に進んでください"; do
  echo "########## --only $pat ##########"
  /root/ac-env/bin/python -u scripts/process_inbox.py --only "$pat" 2>&1 \
    | grep -v -e "FutureWarning" -e "warnings.warn" -e "it/s" -e "Loading weights" \
              -e "WeightNorm" -e "pkg_resources" -e "torch.jit"
  echo
done
echo "########## reports ##########"
for f in "箸_report.txt" "前に進んでください_report.txt"; do
  echo "===== $f ====="
  cat "test_inbox/out/$f"
  echo
done
