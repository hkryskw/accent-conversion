#!/bin/bash
D=/mnt/d/自研模型/accent-conversion/my_shadowing
echo "=== files ==="
ls -la "$D"
echo "=== ffprobe ==="
for f in "$D"/*.wav; do
  echo "--- $(basename "$f")"
  ffprobe -v error -show_entries stream=index,codec_name,sample_rate,channels,channel_layout,bits_per_sample -show_entries format=duration,size -of default=noprint_wrappers=1 "$f"
done
