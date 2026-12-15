#!/usr/bin/env bash
set -u
cd /mnt/d/自研模型/accent-conversion || exit 1

WAV="samples/colleague2/take2.wav"
TEXT="インターネット"

echo "=== 偏离（矫正模式）==="
/root/ac-env/bin/python -u scripts/sentence_standard.py check \
    --text "$TEXT" --wav "$WAV" 2>&1 \
  | grep -v -e pkg_resources -e UserWarning -e 'warnings.warn'

echo
echo "=== 矫正 ==="
/root/ac-env/bin/python -u scripts/sentence_repair.py \
    --wav "$WAV" --text "$TEXT" --engine world --tempo-native \
    --out "samples/colleague2/take2_fixed.wav" 2>&1 \
  | grep -E 'r_before|r_after|base_hz|target_median|applied|after_s|native_s|轮廓相关|音高基准'

echo
echo "=== 逐拍对比 + A/B ==="
/root/ac-env/bin/python - <<'PY' 2>&1 | grep -v -e pkg_resources -e UserWarning -e 'warnings.warn'
import sys
sys.path.insert(0, "scripts")
import numpy as np, soundfile as sf
import jvs_prosody as jp
import sentence_repair as SR
from seq_contour_predictor import predict_sentence_contour

TEXT = "インターネット"
BEFORE = "samples/colleague2/take2.wav"
AFTER = "samples/colleague2/take2_fixed.wav"
pred = predict_sentence_contour(TEXT)

def contour(path):
    prep = jp.prepare_learner_audio(path)
    spans, sc = SR.align(prep, TEXT, SR.CKPT)
    groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                             if s["start"] is not None])
    return jp.mora_f0_st(prep, groups), len(groups), sc

b, nb, sc1 = contour(BEFORE)
a, na, sc2 = contour(AFTER)
print(f"  拍数 before {nb} / after {na}   预测 {len(pred)}")
print("  mora   before    after     pred")
for i in range(max(len(b), len(a), len(pred))):
    bv = f"{b[i]:+7.2f}" if i < len(b) and np.isfinite(b[i]) else "    nan"
    av = f"{a[i]:+7.2f}" if i < len(a) and np.isfinite(a[i]) else "    nan"
    pv = f"{pred[i]:+7.2f}" if i < len(pred) else "    -  "
    print(f"  {i+1:4d} {bv} {av} {pv}")

def r_of(v):
    n = min(len(v), len(pred)); ok = np.isfinite(v[:n])
    if ok.sum() < 3: return float("nan")
    x = np.asarray(v[:n])[ok]; y = pred[:n][ok]
    return float(np.corrcoef(x-x.mean(), y-y.mean())[0,1])
print(f"\n  r(before,pred) = {r_of(b):+.3f}   r(after,pred) = {r_of(a):+.3f}")

TARGET = 10 ** (-1.0/20)
for tag, src, dst in (("1_before", BEFORE, "samples/colleague2/1_before.wav"),
                      ("2_after", AFTER, "samples/colleague2/2_after.wav")):
    y, sr = sf.read(src, dtype="float64")
    if y.ndim > 1: y = y.mean(axis=1)
    pk = float(np.abs(y).max())
    sf.write(dst, (y*(TARGET/pk)).astype("float32"), sr)
    print(f"  {tag}: {len(y)/sr:.2f}s gain {20*np.log10(TARGET/pk):+.1f} dB")
PY
