#!/usr/bin/env python3
"""Zoom 11.84-11.93 s after the phase-align fix."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
fig, axes = plt.subplots(3, 1, figsize=(13, 6.5), sharex=True)
for ax, (tag, rel) in zip(axes, (("original", "samples/long1/long13.wav"),
                                 ("WORLD", "samples/long1/long13_v6.wav"),
                                 ("BigVGAN + phase align", "samples/long1/long13_bigvgan.wav"))):
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    a, b = int(11.84 * sr), int(11.93 * sr)
    ax.plot(np.arange(a, b) / sr, y[a:b], lw=0.8)
    ax.set_ylabel(tag)
    ax.grid(alpha=0.3)
    ax.axvline(11.896, color="r", lw=0.4)
axes[0].set_title("11.84-11.93 s (red line = mask end); fade cancellation fixed")
plt.tight_layout()
dst = os.path.join(AC, "samples/long1", "zoom_11.84-11.93_after_fix.png")
plt.savefig(dst, dpi=110)
plt.close()
print("wrote", dst)
