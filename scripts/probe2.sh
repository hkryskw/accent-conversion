#!/bin/bash
P=/mnt/d/自研模型/jvs_ver1/jvs_ver1
echo "=== torch versions on cu126 (tail) ==="
timeout 60 curl -s https://download.pytorch.org/whl/cu126/torch/ | grep -o 'torch-[0-9]\+\.[0-9]\+\.[0-9]\+' | sort -u -V | tail -12
echo "=== torchaudio versions on cu126 (tail) ==="
timeout 60 curl -s https://download.pytorch.org/whl/cu126/torchaudio/ | grep -o 'torchaudio-[0-9]\+\.[0-9]\+\.[0-9]\+' | sort -u -V | tail -8
echo "=== cuda126 dir listing ==="
timeout 30 curl -sI https://download.pytorch.org/whl/cu126/torchvision/ | head -1
echo "=== JVS integrity: speakers with !=100 parallel wavs ==="
for d in "$P"/jvs*; do
  n=$(ls "$d/parallel100/wav24kHz16bit" 2>/dev/null | wc -l)
  m=$(ls "$d/nonpara30/wav24kHz16bit" 2>/dev/null | wc -l)
  if [ "$n" != "100" ] || [ "$m" != "30" ]; then echo "BAD $(basename $d) parallel=$n nonpara=$m"; fi
done
echo "=== JVS integrity done ==="
echo "=== a wav probe ==="
ls "$P/jvs001/parallel100/wav24kHz16bit" | head -3
echo "=== test-audio-mono ffprobe ==="
for f in /mnt/d/自研模型/test-audio-mono/*.wav; do
  timeout 20 ffprobe -v error -show_entries stream=sample_rate,channels -show_entries format=duration -of csv=p=0 "$f" 2>/dev/null | tr '\n' ' '
  echo " <- $(basename "$f")"
done
echo "=== ffmpeg present ==="
which ffmpeg ffprobe
