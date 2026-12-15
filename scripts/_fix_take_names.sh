#!/usr/bin/env bash
set -u
AC="/mnt/d/自研模型/accent-conversion"
cd "$AC/samples" || exit 1

# The two existing takes are actually VOICEACTRESS100_006, despite the 003 filenames.
for tag in standard flat; do
  old="VOICEACTRESS100_003_${tag}.wav"
  new="VOICEACTRESS100_006_${tag}_take1.wav"
  if [ -f "$old" ]; then
    mv -n "$old" "$new" && echo "renamed $old -> $new"
  fi
done

echo
echo "=== samples now ==="
ls -la
