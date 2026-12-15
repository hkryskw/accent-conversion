#!/usr/bin/env python3
"""Whole-file waveform of the BigVGAN output, to compare with the Praat screenshot."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
y, sr = sf.read(os.path.join(AC, "samples/long1/long13_bigvgan_after_lm.wav"),
                dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
t = np.arange(len(y)) / sr
fig, ax = plt.subplots(figsize=(16, 2.6))
ax.plot(t, y, lw=0.25, color="black")
ax.set_xlim(0, t[-1])
ax.set_ylim(-1, 1)
ax.set_xlabel("s")
ax.set_title("BigVGAN after_lm whole-file waveform (peak-normalised)")
plt.tight_layout()
dst = os.path.join(AC, "samples/long1", "whole_waveform_bigvgan.png")
plt.savefig(dst, dpi=100)
plt.close()
print("wrote", dst)
