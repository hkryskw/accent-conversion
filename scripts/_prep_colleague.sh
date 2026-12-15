#!/usr/bin/env bash
# Decode the colleague's take, measure it, and transcribe so a reference text exists.
# The project's rule is that repair needs the text; using ASR text is acceptable only if it
# is declared, because an ASR error would silently become part of the correction target.
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
mkdir -p samples/colleague

SRC="/mnt/c/Users/yasuk/Downloads/test-test.m4a"
WAV="samples/colleague/test-test.wav"

echo "=== 解码 ==="
ffmpeg -y -v error -i "$SRC" -ac 1 -ar 48000 "$WAV" && echo "  -> $WAV"
ls -la "$WAV"

echo
echo "=== 电平与噪声 ==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import sys
sys.path.insert(0, "scripts")
import numpy as np, soundfile as sf
import jvs_prosody as jp

p = "samples/colleague/test-test.wav"
y, sr = sf.read(p, dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
pk = float(np.abs(y).max())
print(f"  时长 {len(y)/sr:.3f}s  sr={sr}  peak {pk:.4f} ({20*np.log10(pk+1e-12):+.1f} dBFS)")
print(f"  RMS {20*np.log10(float(np.sqrt((y**2).mean()))+1e-12):+.1f} dBFS")
print(f"  削波样本数 (|x|>0.999): {int(np.sum(np.abs(y) > 0.999))}")
hop = int(sr*0.01); n = len(y)//hop
db = 20*np.log10(np.sqrt((y[:n*hop].reshape(n, hop)**2).mean(axis=1))+1e-12)
print(f"  帧电平 p5 {np.percentile(db,5):.1f} dBFS  中位 {np.median(db):.1f}  p95 {np.percentile(db,95):.1f}")
try:
    print(f"  低频能量比 {jp.lowfreq_ratio(p):.3f}（正常约 0.24，<0.12 提示开了降噪/高通）")
except Exception as e:
    print(f"  低频能量比 失败 {type(e).__name__}")
PY

echo
echo "=== 转写（faster-whisper large-v3）==="
/root/mlenv/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
from faster_whisper import WhisperModel
import re
m = WhisperModel("large-v3", device="cuda", compute_type="float16")
segs, info = m.transcribe("/mnt/d/自研模型/accent-conversion/samples/colleague/test-test.wav",
                          language="ja", beam_size=5)
text = "".join(s.text for s in segs).strip()
print(f"  ASR: {text}")
kana = re.sub(r"[^\u3040-\u30ff\u30fc\u4e00-\u9fff]", "", text)
print(f"  去标点: {kana}")
PY
