#!/usr/bin/env bash
# Full end-to-end process_inbox run on a single staged file.
set -u
AC="/mnt/d/自研模型/accent-conversion"
LOG="$AC/test_inbox/out/_work/run_process_inbox.log"
mkdir -p "$(dirname "$LOG")"
cd "$AC" || exit 1

echo "### started $(date -Is)" | tee "$LOG"
/root/ac-env/bin/python -u scripts/process_inbox.py --only "前に進んでください" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "### exit=$rc  finished $(date -Is)" | tee -a "$LOG"
exit "$rc"
