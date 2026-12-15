#!/usr/bin/env python3
"""Is the 11.895 s dip a cancellation at the linear crossfade?

Back-solve the BigVGAN component from the final mix, then search a small lag that would
align it with the original and see whether the dip disappears.
"""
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
w = SR._smooth_weight(may, sr, 12.0)
yf, _ = sf.read(os.path.join(AC, "samples/long1/long13_bigvgan.wav"), dtype="float64")
if yf.ndim > 1:
    yf = yf.mean(axis=1)

# implied BigVGAN component where w is meaningful
raw = np.zeros_like(yf)
m = w > 0.05
raw[m] = (yf[m] - (1 - w[m]) * y0[m]) / w[m]

a, b = int(11.85 * sr), int(11.93 * sr)
ref = y0[a:b]
best = (-1, 0)
for lag in range(-sr // 100, sr // 100 + 1):     # +-10 ms
    x = raw[a + lag:b + lag]
    if len(x) != len(ref):
        continue
    c = float(np.dot(x, ref) / (np.linalg.norm(x) * np.linalg.norm(ref) + 1e-12))
    if c > best[0]:
        best = (c, lag)
print(f"  corr(raw, original) at lag 0: "
      f"{np.dot(raw[a:b], ref)/(np.linalg.norm(raw[a:b])*np.linalg.norm(ref)+1e-12):+.3f}")
print(f"  best lag: {best[1]} samples ({best[1]/sr*1000:.2f} ms), corr {best[0]:+.3f}")

# reuse the stored weights: applies to raw & orig; at lag shifts only the raw
for tag, shift in (("no shift", 0), ("aligned", best[1])):
    idx = np.arange(a, b) + shift
    y2s = np.zeros(b - a)
    ok = (idx >= 0) & (idx < len(raw))
    y2s[ok] = raw[idx[ok]]
    mix = w[a:b] * y2s + (1 - w[a:b]) * y0[a:b]
    k = int(11.895 * sr) - a
    rms_mix = 20 * np.log10(np.sqrt((mix[k:k + 240] ** 2).mean()) + 1e-12)
    print(f"  {tag:9}: mix RMS at 11.895 = {rms_mix:.1f} dBFS "
          f"(original {20*np.log10(np.sqrt((y0[int(11.895*sr):int(11.895*sr)+240]**2).mean())+1e-12):.1f})")
