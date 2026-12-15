#!/usr/bin/env bash
# Batch run over EVERY file in test_inbox (no --only filter).
set -u
AC="/mnt/d/自研模型/accent-conversion"
LOG="$AC/test_inbox/out/_work/run_batch_all.log"
mkdir -p "$(dirname "$LOG")"
cd "$AC" || exit 1

echo "### started $(date -Is)" | tee "$LOG"
/root/ac-env/bin/python -u scripts/process_inbox.py 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "### exit=$rc  finished $(date -Is)" | tee -a "$LOG"
exit "$rc"
