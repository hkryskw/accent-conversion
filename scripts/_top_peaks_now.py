#!/usr/bin/env python3
"""List the largest peaks in the BigVGAN output and compare with the original there.

Praat waveform shows amplitude envelopes; a 'spike' there is usually a high-crest segment
(a plosive burst or vocoder transient), not a one-sample click. Find the top peaks and
check whether the original has the same burst.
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

y, _ = sf.read(os.path.join(AC, "samples/long1/long13_bigvgan.wav"), dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
w, _ = sf.read(os.path.join(AC, "samples/long1/long13_v6.wav"), dtype="float64")
if w.ndim > 1:
    w = w.mean(axis=1)

# top 15 peaks separated by at least 50 ms
order = np.argsort(np.abs(y))[::-1]
picked = []
for i in order:
    if all(abs(i - j) > sr // 20 for j in picked):
        picked.append(int(i))
    if len(picked) >= 15:
        break
picked.sort()
print(f"  {'time':>7} {'bigvgan':>9} {'orig':>9} {'world':>9} {'mask':>6}  "
      f"{'ratio_to_local':>14}")
win = int(sr * 0.05)
for i in picked:
    a, b = max(0, i - win), min(len(y), i + win)
    lr = float(np.sqrt((y[a:b] ** 2).mean()) + 1e-12)
    print(f"  {i/sr:7.3f} {abs(y[i]):9.4f} {abs(y0[i]) if i < len(y0) else 0:9.4f} "
          f"{abs(w[i]) if i < len(w) else 0:9.4f} {str(bool(may[i])):>6}  "
          f"{abs(y[i])/lr:14.2f}")

# envelope of the whole file: where are the "tall" segments?
hop = int(sr * 0.01)
n = len(y) // hop
env = np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
med = np.median(env)
print(f"\n10ms 帧 RMS 中位 {med:.4f}; 最高 10 帧:")
for i in np.argsort(env)[-10:][::-1]:
    print(f"   {i*0.01:6.2f}s  rms {env[i]:.4f}  ({env[i]/med:.1f}x median)")
