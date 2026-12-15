#!/usr/bin/env python3
"""Inspect the spike at 11.897 s in the BigVGAN output."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
files = [("original", "samples/long1/long13.wav"),
         ("WORLD", "samples/long1/long13_v6.wav"),
         ("BigVGAN", "samples/long1/long13_bigvgan.wav")]
data = {}
sr = None
for tag, rel in files:
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    data[tag] = y
    big = np.abs(y) > 0.1
    print(f"  {tag:8} samples |y|>0.1: {int(big.sum())}"
          + (f"  at {np.where(big)[0][:8]/sr}" if big.any() else ""))

c = int(11.897 * sr)
a, b = c - int(sr * 0.02), c + int(sr * 0.04)
fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
tt = np.arange(a, b) / sr
for ax, (tag, _) in zip(axes, files):
    ax.plot(tt, data[tag][a:b], lw=0.8)
    ax.set_ylabel(tag)
    ax.grid(alpha=0.3)
    ax.axvline(11.897, color="r", lw=0.5)
axes[0].set_title("11.897s (mask boundary) — spike in BigVGAN")
plt.tight_layout()
dst = os.path.join(AC, "samples/long1", "bigvgan_spike_11.90s.png")
plt.savefig(dst, dpi=110)
plt.close()
print("wrote", dst)
