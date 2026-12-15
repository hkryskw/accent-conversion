#!/bin/bash
IN=/mnt/d/自研模型/accent-conversion/test_inbox
echo "=== files ==="
ls -la "$IN"
echo "=== probe ==="
for f in "$IN"/massugu*; do
  [ -f "$f" ] || continue
  echo "--- $f"
  ffprobe -v error -show_entries stream=sample_rate,channels -show_entries format=duration \
    -of default=noprint_wrappers=1 "$f"
done
