#!/usr/bin/env bash
# Regenerate both colleague takes with the partial-resynthesis pipeline, loudness-matched.
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
mkdir -p samples/colleague_final

echo "=== take1: すみません こんにちは ==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/colleague/test-test.wav --text 'すみません こんにちは' \
    --engine world --out samples/colleague_final/take1_fixed.wav 2>&1 \
  | grep -E 'r_before|r_after|音高基准'

echo
echo "=== take2: インターネット ==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/colleague2/take2.wav --text 'インターネット' \
    --engine world --out samples/colleague_final/take2_fixed.wav 2>&1 \
  | grep -E 'r_before|r_after|音高基准'

echo
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import numpy as np, soundfile as sf
TARGET = 10 ** (-1.0 / 20)
pairs = (("take1_before", "samples/colleague/test-test.wav"),
         ("take1_after", "samples/colleague_final/take1_fixed.wav"),
         ("take2_before", "samples/colleague2/take2.wav"),
         ("take2_after", "samples/colleague_final/take2_fixed.wav"))
for tag, src in pairs:
    y, sr = sf.read(src, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    pk = float(np.abs(y).max())
    dst = f"samples/colleague_final/{tag}.wav"
    sf.write(dst, (y * (TARGET / pk)).astype("float32"), sr)
    print(f"  {tag:14} {len(y)/sr:5.2f}s  gain {20*np.log10(TARGET/pk):+5.1f} dB")
PY
ls -la samples/colleague_final/
