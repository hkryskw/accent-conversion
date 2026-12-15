#!/usr/bin/env bash
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC/samples" || exit 1
for tag in standard flat; do
  old="VOICEACTRESS100_003_${tag}.wav"
  new="VOICEACTRESS100_003_${tag}_take1.wav"
  if [ -f "$old" ]; then
    mv -n "$old" "$new" && echo "frozen: $old -> $new"
  fi
done
echo
ls -1
