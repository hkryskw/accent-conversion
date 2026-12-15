#!/bin/bash
# Overnight orchestrator.
#   1. wait for the FastSpeech2 run
#   2. run P4 (speaker adaptation + synthesis so there are samples to listen to)
#   3. power off -- only if the whole thing finished in the small hours
LOG=/mnt/d/自研模型/accent-conversion/dataset/overnight.log
AC=/mnt/d/自研模型/accent-conversion
PY=/root/ac-env/bin/python
exec >> "$LOG" 2>&1

echo "=== overnight started $(date -Is)"
start=$(date +%s)

while pgrep -f 'train_fs2[.]py' >/dev/null 2>&1; do
  now=$(date +%s)
  if [ "$now" -gt "$(date -d '07:00' +%s)" ]; then
    echo "$(date -Is) still training at 07:00 -> give up, keep machine on"
    exit 0
  fi
  sleep 60
done

fin=$(date +%s)
elapsed=$(( fin - start ))
echo "$(date -Is) FastSpeech2 process gone after ${elapsed}s"

if [ ! -f "$AC/checkpoints/fs2_jvs.pt" ]; then
  echo "no checkpoint -> abort"
  exit 0
fi

# a crash would show up as an early exit; a real run takes at least ~40 minutes
if [ "$elapsed" -lt 2400 ]; then
  echo "exited after only ${elapsed}s -> treat as failure, keep machine on"
  exit 0
fi

echo "$(date -Is) running P4 adaptation + synthesis"
timeout 2700 "$PY" "$AC/scripts/p4_adapt.py"
rc=$?
echo "$(date -Is) P4 exit=$rc"

# intelligibility check: if the synthesised audio is gibberish, the mel path is broken
echo "$(date -Is) running ASR on the synthesised samples"
/root/mlenv/bin/python "$AC/scripts/ac_asr.py" /tmp/p4_asr_final.json \
  "$AC"/baseline_outputs/p4_synth/s01_bypass.wav \
  "$AC"/baseline_outputs/p4_synth/s10_bypass.wav \
  "$AC"/baseline_outputs/p4_synth/jvs000_pred.wav 2>&1 | sed 's/^/[asr] /'

echo "$(date -Is) done with P4"

now=$(date +%s)
if [ "$now" -gt "$(date -d '07:30' +%s)" ]; then
  echo "$(date -Is) too close to wake-up -> keep machine on"
  exit 0
fi

echo "$(date -Is) ALL DONE -> shutting down in 60 s"
/mnt/c/Windows/System32/shutdown.exe /s /t 60 /c "accent pipeline finished - automatic shutdown" || \
  echo "shutdown.exe failed"
