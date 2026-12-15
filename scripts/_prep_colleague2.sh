#!/usr/bin/env bash
# Second colleague take: decode, measure, transcribe.
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
mkdir -p samples/colleague2

SRC="/mnt/c/Users/yasuk/Downloads/聚诚创业园 2.m4a"
WAV="samples/colleague2/take2.wav"

echo "=== 源文件 ==="
ffprobe -v error -show_entries format=duration,bit_rate \
        -show_entries stream=codec_name,sample_rate,channels \
        -of default=noprint_wrappers=1 "$SRC" 2>&1
ls -la "$SRC" 2>&1

echo
echo "=== 解码 ==="
ffmpeg -y -v error -i "$SRC" -ac 1 -ar 48000 "$WAV" && echo "  -> $WAV"

echo
echo "=== 电平 / 噪声 ==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import sys
sys.path.insert(0, "scripts")
import numpy as np, soundfile as sf
import jvs_prosody as jp

p = "samples/colleague2/take2.wav"
y, sr = sf.read(p, dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
pk = float(np.abs(y).max())
print(f"  时长 {len(y)/sr:.3f}s  peak {pk:.4f} ({20*np.log10(pk+1e-12):+.1f} dBFS)")
print(f"  RMS {20*np.log10(float(np.sqrt((y**2).mean()))+1e-12):+.1f} dBFS")
print(f"  削波样本 (|x|>0.999): {int(np.sum(np.abs(y) > 0.999))}")
hop = int(sr*0.01); n = len(y)//hop
db = 20*np.log10(np.sqrt((y[:n*hop].reshape(n, hop)**2).mean(axis=1))+1e-12)
print(f"  帧电平 p5 {np.percentile(db,5):.1f}  中位 {np.median(db):.1f}  p95 {np.percentile(db,95):.1f} dBFS")
try:
    print(f"  低频能量比 {jp.lowfreq_ratio(p):.3f}（正常约 0.24）")
except Exception as e:
    print(f"  低频能量比失败 {type(e).__name__}")
PY

echo
echo "=== 转写 ==="
/root/mlenv/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning -e 'HF_TOKEN'
from faster_whisper import WhisperModel
m = WhisperModel("large-v3", device="cpu", compute_type="int8")
segs, info = m.transcribe("samples/colleague2/take2.wav", language="ja", beam_size=5)
for s in segs:
    print(f"  [{s.start:5.2f}-{s.end:5.2f}] {s.text}")
PY
