#!/bin/bash
# Wait for the FastSpeech2 run, then power the machine off -- but only if it genuinely
# finished in the small hours. Guards:
#   * exited before 04:00  -> almost certainly a crash, do NOT shut down
#   * finished after 07:30 -> the learner is about to wake, leave the machine on
#   * still running at 07:45 -> stop watching, do nothing
LOG=/mnt/d/自研模型/accent-conversion/dataset/shutdown_watch.log
CK=/mnt/d/自研模型/accent-conversion/checkpoints/fs2_jvs.pt
exec >> "$LOG" 2>&1

echo "=== shutdown watchdog started $(date -Is)"

while pgrep -f 'train_fs2[.]py' >/dev/null 2>&1; do
  now=$(date +%s)
  if [ "$now" -gt "$(date -d '07:45' +%s)" ]; then
    echo "$(date -Is) still training at 07:45 -> stop watching, keep machine on"
    exit 0
  fi
  sleep 60
done

fin=$(date +%s)
echo "$(date -Is) training process gone"

if [ ! -f "$CK" ]; then
  echo "no checkpoint at $CK -> abort (nothing to show)"
  exit 0
fi
echo "checkpoint mtime: $(date -Is -r "$CK")  size: $(stat -c %s "$CK")"

if [ "$fin" -lt "$(date -d '04:00' +%s)" ]; then
  echo "exited before 04:00 -> treat as failure, keep machine on"
  exit 0
fi
if [ "$fin" -gt "$(date -d '07:30' +%s)" ]; then
  echo "finished after 07:30 -> learner is waking, keep machine on"
  exit 0
fi

echo "$(date -Is) SUCCESS -> shutting down in 60 s"
/mnt/c/Windows/System32/shutdown.exe /s /t 60 /c "accent pipeline finished - automatic shutdown" || \
  echo "shutdown.exe failed"
