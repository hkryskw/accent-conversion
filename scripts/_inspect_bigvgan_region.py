#!/usr/bin/env python3
"""What is at 11.5-12.1 s, and why does BigVGAN produce 0.06 peaks where the source has 0.002?"""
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
y, _ = sf.read(os.path.join(AC, "samples/long1/long13_bigvgan.wav"), dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
w, _ = sf.read(os.path.join(AC, "samples/long1/long13_v6.wav"), dtype="float64")
if w.ndim > 1:
    w = w.mean(axis=1)

print("phones 11.0-12.4 s:")
for s in spans:
    if s.get("start") is None:
        continue
    if s["end"] >= 11.0 and s["start"] <= 12.4:
        print(f"  {s['phone']:5} {s['start']:.3f}-{s['end']:.3f}")

hop = int(sr * 0.02)
n = len(y) // hop
e0 = np.sqrt((y0[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
e1 = np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
print(f"\n20 ms RMS around 11.2-12.2 s (orig / bigvgan / ratio):")
for i in range(int(11.2 / 0.02), int(12.2 / 0.02)):
    print(f"  {i*0.02:5.2f}  {e0[i]:.5f}  {e1[i]:.5f}  {e1[i]/(e0[i]+1e-9):6.1f}x")

# autocorrelation / periodicity of the original in the quiet stretch
for (a, b) in ((11.80, 11.90), (11.95, 12.05)):
    seg = y0[int(a * sr):int(b * sr)]
    if len(seg) > 100:
        ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
        ac /= ac[0] + 1e-12
        lag = int(sr / 150)
        print(f"\n  original {a}-{b}s: peak autocorr {ac[lag:len(seg)//2].max():.2f} "
              f"rms {np.sqrt((seg**2).mean()):.5f}")
    seg2 = y[int(a * sr):int(b * sr)]
    ac2 = np.correlate(seg2, seg2, mode="full")[len(seg2) - 1:]
    ac2 /= ac2[0] + 1e-12
    print(f"  bigvgan {a}-{b}s: peak autocorr {ac2[lag:len(seg2)//2].max():.2f} "
          f"rms {np.sqrt((seg2**2).mean()):.5f}")
