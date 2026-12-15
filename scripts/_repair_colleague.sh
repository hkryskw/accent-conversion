#!/usr/bin/env bash
# Repair the colleague's take. Text is ASR-derived (すみません こんにちは) and therefore
# provisional -- if the words are wrong, the alignment AND the target contour are wrong too,
# which is why the transcript is printed for confirmation.
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
mkdir -p samples/colleague

WAV="samples/colleague/test-test.wav"
TEXT="すみません こんにちは"

echo "=== 偏离（矫正模式，无判定）==="
/root/ac-env/bin/python -u scripts/sentence_standard.py check \
    --text "$TEXT" --wav "$WAV" 2>&1 \
  | grep -v -e pkg_resources -e UserWarning -e 'warnings.warn'

echo
echo "=== 矫正 ==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav "$WAV" --text "$TEXT" --engine world --tempo-native \
    --out "samples/colleague/test-test_fixed.wav" 2>&1 \
  | grep -v -e pkg_resources -e UserWarning -e 'warnings.warn'

echo
echo "=== 等响度 A/B（峰值统一到 -1 dBFS）==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import numpy as np, soundfile as sf
TARGET = 10 ** (-1.0 / 20)
for tag, src, dst in (("before", "samples/colleague/test-test.wav",
                       "samples/colleague/1_before.wav"),
                      ("after", "samples/colleague/test-test_fixed.wav",
                       "samples/colleague/2_after.wav")):
    y, sr = sf.read(src, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    pk = float(np.abs(y).max())
    sf.write(dst, (y * (TARGET / pk)).astype("float32"), sr)
    print(f"  {tag:7} {len(y)/sr:5.2f}s  增益 {20*np.log10(TARGET/pk):+.1f} dB  -> {dst}")
PY
