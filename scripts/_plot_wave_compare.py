#!/usr/bin/env python3
"""Plot the worst WORLD waveform discontinuity and compare with BigVGAN."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
FILES = [("original", "samples/long1/long13.wav"),
         ("WORLD", "samples/long1/long13_v6.wav"),
         ("BigVGAN", "samples/long1/long13_bigvgan.wav")]

seg = []
sr = None
for tag, rel in FILES:
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    seg.append((tag, y))
print("peaks:", {t: round(float(np.abs(y).max()), 4) for t, y in seg})

# find the largest sample-to-sample jump in the WORLD output within voiced audio
w = seg[1][1]
jumps = np.abs(np.diff(w))
idx = np.argsort(jumps)[-1]
# restrict to region with energy (avoid edge artifacts)
hop = int(sr * 0.01)
n = len(w) // hop
e = np.sqrt((w[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
loud_frames = np.where(e > 0.01)[0]
center = int(idx)
# pick a discontinuity within the first 10 s that is in a loud region
cands = [int(j) for j in np.where(jumps > np.percentile(jumps, 99.9))[0]
         if int(j / sr) < 10]
best = None
for c in cands:
    fr = c // hop
    if fr < len(e) and e[fr] > 0.02:
        best = c
        break
print("chosen sample", center, "alt", best)
for c in ([best] if best else [center]):
    a = max(0, c - int(sr * 0.03))
    b = min(len(w), c + int(sr * 0.03))
    fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
    tt = np.arange(a, b) / sr
    for ax, (tag, y) in zip(axes, seg):
        ax.plot(tt, y[a:b], lw=0.6)
        ax.set_ylabel(tag)
        ax.grid(alpha=0.3)
    axes[0].set_title(f"waveform around {c/sr:.3f}s (sample {c})")
    plt.tight_layout()
    dst = os.path.join(AC, "samples/long1", f"bigvgan_vs_world_{c/sr:.2f}s.png")
    plt.savefig(dst, dpi=110)
    plt.close()
    print("wrote", dst)
