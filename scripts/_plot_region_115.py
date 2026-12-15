#!/usr/bin/env python3
"""Zoom on 11.45-12.2 s: original vs WORLD vs BigVGAN."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
A, B = 11.45, 12.20
fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharex=True)
for ax, (tag, rel) in zip(axes, (("original", "samples/long1/long13.wav"),
                                 ("WORLD", "samples/long1/long13_v6.wav"),
                                 ("BigVGAN", "samples/long1/long13_bigvgan.wav"))):
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    ax.plot(np.arange(int(A * sr), int(B * sr)) / sr, y[int(A * sr):int(B * sr)], lw=0.6)
    ax.set_ylabel(tag)
    ax.set_ylim(-0.075, 0.075)
    ax.grid(alpha=0.3)
axes[0].set_title("11.45-12.20 s (the region with the tall peaks)")
plt.tight_layout()
dst = os.path.join(AC, "samples/long1", "zoom_11.45-12.20.png")
plt.savefig(dst, dpi=110)
plt.close()
print("wrote", dst)

# also 200 ms close-up at 11.80-12.00
fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharex=True)
for ax, (tag, rel) in zip(axes, (("original", "samples/long1/long13.wav"),
                                 ("WORLD", "samples/long1/long13_v6.wav"),
                                 ("BigVGAN", "samples/long1/long13_bigvgan.wav"))):
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    a, b = int(11.80 * sr), int(12.00 * sr)
    ax.plot(np.arange(a, b) / sr, y[a:b], lw=0.8)
    ax.set_ylabel(tag)
    ax.grid(alpha=0.3)
axes[0].set_title("11.80-12.00 s close-up")
plt.tight_layout()
dst2 = os.path.join(AC, "samples/long1", "zoom_11.80-12.00.png")
plt.savefig(dst2, dpi=110)
plt.close()
print("wrote", dst2)
