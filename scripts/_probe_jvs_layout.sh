#!/usr/bin/env bash
set -u
J="/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001"
echo "=== parallel100 ==="
ls "$J/parallel100" | head -6
echo "--- count ---"
ls "$J/parallel100" | wc -l
echo "=== transcripts ==="
for f in transcripts_utf8.txt transcripts.txt; do
  if [ -f "$J/parallel100/$f" ]; then
    echo "--- $f ---"
    head -3 "$J/parallel100/$f"
  fi
done
echo "=== nonpara30 ==="
ls "$J/nonpara30" | head -4
echo "=== a wav ==="
ls "$J/parallel100/wav24kHz16bit" 2>/dev/null | head -3
echo "=== a lab ==="
ls "$J/parallel100/lab" 2>/dev/null | head -3
echo "=== root README (head) ==="
head -12 "/mnt/d/自研模型/jvs_ver1/jvs_ver1/README.txt"
