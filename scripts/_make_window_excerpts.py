#!/usr/bin/env python3
"""Cut the 3.65-3.85 s window from before/v3/v5 for direct comparison, and make the
loudness-matched full pair for v5."""
import os

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
T0, T1 = 3.65, 3.85
OUT = os.path.join(AC, "samples/long1/excerpt")
os.makedirs(OUT, exist_ok=True)

for tag, p in (("before", "samples/long1/long13.wav"),
               ("v3", "samples/long1/long13_v3.wav"),
               ("v5", "samples/long1/long13_v5.wav")):
    y, sr = sf.read(os.path.join(AC, p), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    seg = y[int(T0 * sr):int(T1 * sr)]
    sf.write(os.path.join(OUT, f"window_365_{tag}.wav"),
             (seg / max(np.abs(seg).max(), 1e-9) * 0.9).astype("float32"), sr)

TARGET = 10 ** (-1.0 / 20)
for tag, p in (("v5_before", "samples/long1/long13.wav"),
               ("v5_after", "samples/long1/long13_v5.wav")):
    y, sr = sf.read(os.path.join(AC, p), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    sf.write(os.path.join(AC, "samples/long1", f"{tag}_lm.wav"),
             (y * (TARGET / np.abs(y).max())).astype("float32"), sr)
print("ok")
