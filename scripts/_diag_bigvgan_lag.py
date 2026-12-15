#!/usr/bin/env python3
"""Is the BigVGAN output time-shifted relative to the original? And does it keep target F0?"""
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import correlate

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

parts = [ln.strip() for ln in open(os.path.join(AC, "samples/long1/ref.txt"),
                                   encoding="utf-8") if ln.strip()]
full = "".join(parts)
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/long1/long13.wav"))
spans, _ = SR.align(prep, full, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
tgt = np.concatenate([predict_sentence_contour(t) for t in parts])
tgt = tgt - np.nanmedian(tgt)


def load(rel):
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


ref, sr = load("samples/long1/long13_v6.wav")
big, _ = load("samples/long1/long13_bigvgan.wav")
print("lengths", len(ref), len(big), sr)

# cross-correlate a speech chunk to find the constant lag
a, b = int(2.0 * sr), int(8.0 * sr)
x = ref[a:b] - ref[a:b].mean()
y = big[a:b] - big[a:b].mean()
corr = correlate(y, x, mode="full")
lag = int(np.argmax(corr) - (len(x) - 1))
print("est lag of bigvgan vs world:", lag, "samples =", lag / sr * 1000, "ms")

# r at several lags
for off_ms in (0, 5, 10, 15, 20, 23, 25, 30):
    off = int(sr * off_ms / 1000)
    if off < 0:
        continue
    # shift the analysis by `off` samples using a temp file
    tmp = "/tmp/big_shift.wav"
    sf.write(tmp, big[off:].astype("float32"), sr)
    p = jp.prepare_learner_audio(tmp)
    v = jp.mora_f0_st(p, groups)
    m = np.isfinite(v)
    r = float(np.corrcoef(v[m], tgt[:m.sum()])[0, 1]) if m.sum() > 5 else float("nan")
    print(f"  shift {off_ms:2d} ms -> r {r:+.3f}")

p = jp.prepare_learner_audio(os.path.join(AC, "samples/long1/long13_v6.wav"))
v = jp.mora_f0_st(p, groups)
m = np.isfinite(v)
print("  v6 (world) r", round(float(np.corrcoef(v[m], tgt[:m.sum()])[0, 1]), 3))
