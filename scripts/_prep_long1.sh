#!/usr/bin/env bash
# Inspect the 26 s recording: level, pauses, and a segmented transcript.
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
mkdir -p samples/long1

SRC="/mnt/c/Users/yasuk/Documents/录音/录音 (13).wav"
WAV="samples/long1/long13.wav"
ffmpeg -y -v error -i "$SRC" -ac 1 -ar 48000 "$WAV" && echo "解码 -> $WAV"

echo
echo "=== 电平 ==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import numpy as np, soundfile as sf
y, sr = sf.read("samples/long1/long13.wav", dtype="float64")
if y.ndim > 1: y = y.mean(axis=1)
pk = float(np.abs(y).max())
print(f"  {len(y)/sr:.2f}s  peak {pk:.4f} ({20*np.log10(pk+1e-12):+.1f} dBFS)  "
      f"RMS {20*np.log10(float(np.sqrt((y**2).mean()))+1e-12):+.1f} dBFS")
print(f"  削波样本 {int(np.sum(np.abs(y) > 0.999))}")
hop = int(sr*0.01); n = len(y)//hop
db = 20*np.log10(np.sqrt((y[:n*hop].reshape(n, hop)**2).mean(axis=1))+1e-12)
print(f"  帧电平 p5 {np.percentile(db,5):.1f}  中位 {np.median(db):.1f}  p95 {np.percentile(db,95):.1f} dBFS")
print(f"  低于 -40 dBFS 的时间占比: {np.mean(db < -40)*100:.1f}%")
PY

echo
echo "=== ASR 分段（large-v3, cpu）==="
/root/mlenv/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning -e 'HF_TOKEN'
from faster_whisper import WhisperModel
m = WhisperModel("large-v3", device="cpu", compute_type="int8")
segs, info = m.transcribe("samples/long1/long13.wav", language="ja", beam_size=5,
                          vad_filter=True, word_timestamps=False)
n = 0
for s in segs:
    n += 1
    print(f"  [{s.start:5.2f}-{s.end:5.2f}] {s.text}")
print(f"  -> {n} segments")
PY
