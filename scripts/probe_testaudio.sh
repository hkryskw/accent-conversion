#!/bin/bash
D=/mnt/d/自研模型/test-audio
echo "=== files ==="
ls -la "$D"
echo
echo "=== probe ==="
for f in "$D"/*; do
  [ -f "$f" ] || continue
  case "$f" in *.wav|*.mp3|*.m4a|*.flac|*.ogg|*.aac|*.WAV|*.MP3) ;; *) continue ;; esac
  dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")
  info=$(ffprobe -v error -show_entries stream=sample_rate,channels,codec_name -of csv=p=0 "$f" | head -1)
  printf '%-52s %8s s  %s\n' "$(basename "$f")" "$dur" "$info"
done
