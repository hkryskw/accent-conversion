#!/bin/bash
set -e
cd /mnt/d/自研模型/accent-conversion
mkdir -p samples/rec15
ffmpeg -y -v error -i "/mnt/c/Users/yasuk/Documents/录音/录音 (15).wav" \
  -ac 1 -ar 48000 samples/rec15/rec15.wav
cp "/mnt/c/Users/yasuk/Documents/录音/录音 (15).wav" samples/rec15/rec15_orig.wav 2>/dev/null || true
/root/ac-env/bin/python - <<'PY'
import soundfile as sf, numpy as np
p='/mnt/d/自研模型/accent-conversion/samples/rec15/rec15.wav'
info=sf.info(p); y,sr=sf.read(p,dtype='float64')
if y.ndim>1: y=y.mean(axis=1)
print(info.samplerate, info.channels, f'{len(y)/sr:.3f}s', 'peak %.4f'%np.abs(y).max())
PY
/root/mlenv/bin/python /mnt/d/自研模型/accent-conversion/scripts/ac_asr.py \
  samples/rec15/rec15_asr.json samples/rec15/rec15.wav 2>&1 | tail -3
cat samples/rec15/rec15_asr.json
