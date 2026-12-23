#!/bin/bash
cd /mnt/d/自研模型 || exit 1
for d in downloads test-audio test-audio-mono hermes-voice; do
  echo "== $d =="
  ls "$d" 2>/dev/null | head -8
done
du -sh downloads jvs_ver1 2>/dev/null
