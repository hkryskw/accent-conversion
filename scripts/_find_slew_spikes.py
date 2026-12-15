#!/usr/bin/env python3
"""Slew-based spike detection: |y[n]-y[n-1]| / local RMS, for original/WORLD/BigVGAN."""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

parts = [ln.strip() for ln in open(os.path.join(AC, "samples/long1/ref.txt"),
                                   encoding="utf-8") if ln.strip()]
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/long1/long13.wav"))
spans, _ = SR.align(prep, "".join(parts), SR.CKPT)
y0, sr = sf.read(os.path.join(AC, "samples/long1/long13.wav"), dtype="float64")
if y0.ndim > 1:
    y0 = y0.mean(axis=1)
may = SR._span_mask(spans, len(y0), sr, y=y0)

win = int(sr * 0.02)
k = np.ones(win) / win
out = {}
for tag, rel in (("original", "samples/long1/long13.wav"),
                 ("world", "samples/long1/long13_v6.wav"),
                 ("bigvgan", "samples/long1/long13_bigvgan.wav")):
    y, _ = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y[:len(y0)]
    d = np.abs(np.diff(y, prepend=y[0]))
    rms = np.sqrt(np.convolve(y ** 2, k, mode="same") + 1e-20)
    slew = d / rms
    out[tag] = (y, slew)

for tag in ("original", "world", "bigvgan"):
    slew = out[tag][1]
    idx = np.argsort(slew)[-6:][::-1]
    print(f"\n{tag}: top slew events")
    for i in idx:
        print(f"   {i/sr:7.3f}s  slew {slew[i]:6.1f}  |y| {abs(out[tag][0][i]):.4f}  "
              f"mask {bool(may[min(i, len(may)-1)])}")

print("\ncount slew>25:", {tag: int((out[tag][1] > 25).sum()) for tag in out})
