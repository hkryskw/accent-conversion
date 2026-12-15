#!/usr/bin/env bash
# After letting uncorrected frames keep their ORIGINAL pitch, re-measure everything with the
# honest scaled-boundary metric. This is the check that decides whether the change helped.
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1
/root/ac-env/bin/python -m py_compile scripts/sentence_repair.py && echo COMPILE_OK

echo "=== 003_take1 ==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/VOICEACTRESS100_003_standard_take1.wav --utt VOICEACTRESS100_003 \
    --engine world --tempo-native --out samples/_v2_003.wav 2>&1 \
  | grep -E 'r_before|r_after|r_after_method'

echo "=== take2 ==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/colleague2/take2.wav --text 'インターネット' --engine world \
    --out samples/_v2_take2.wav 2>&1 \
  | grep -E 'r_before|r_after|r_after_method'

echo "=== take1 ==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav samples/colleague/test-test.wav --text 'すみません こんにちは' --engine world \
    --out samples/_v2_take1.wav 2>&1 \
  | grep -E 'r_before|r_after|r_after_method'

echo
echo "=== 噪声质感（等响度）==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning
import numpy as np, soundfile as sf, librosa
TARGET = 10 ** (-1.0 / 20)
rows = (("take1 before", "samples/colleague/test-test.wav"),
        ("take1 v1", "samples/colleague_final/take1_fixed.wav"),
        ("take1 v2", "samples/_v2_take1.wav"),
        ("take2 before", "samples/colleague2/take2.wav"),
        ("take2 v1", "samples/colleague_final/take2_fixed.wav"),
        ("take2 v2", "samples/_v2_take2.wav"))
print(f"  {'case':14} {'p5 floor':>10} {'flatness':>10}")
for tag, p in rows:
    y, sr = sf.read(p, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y * (TARGET / np.abs(y).max())
    hop = int(sr * 0.01); n = len(y) // hop
    db = 20 * np.log10(np.sqrt((y[:n*hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-12)
    S = np.abs(librosa.stft(y.astype("float32"), n_fft=2048, hop_length=512))
    flat = float(np.mean(librosa.feature.spectral_flatness(S=S)))
    print(f"  {tag:14} {np.percentile(db,5):9.1f}dB {flat:10.5f}")
PY
