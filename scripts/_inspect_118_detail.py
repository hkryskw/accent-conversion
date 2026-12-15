#!/usr/bin/env python3
"""5 ms envelope, F0, and a close-up plot around the 'stutter' at 11.80-11.92 s."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
files = [("original", "samples/long1/long13.wav"),
         ("world", "samples/long1/long13_v6.wav"),
         ("bigvgan", "samples/long1/long13_bigvgan.wav")]
data = {}
sr = None
for tag, rel in files:
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    data[tag] = y

hop = int(sr * 0.005)
a, b = int(11.78 * sr), int(11.94 * sr)
print("  5 ms RMS (dBFS):")
print(f"  {'t':>7} {'orig':>8} {'world':>8} {'bigvgan':>8}")
n = (b - a) // hop
for k in range(n):
    s = a + k * hop
    vals = []
    for tag, _ in files:
        seg = data[tag][s:s + hop]
        vals.append(20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-12))
    print(f"  {s/sr:7.3f} {vals[0]:8.1f} {vals[1]:8.1f} {vals[2]:8.1f}")

print("\n  F0 (harvest) 11.75-12.0:")
for tag, _ in files:
    f0, t = pw.harvest(data[tag].astype("float64"), sr, f0_floor=65, f0_ceil=500,
                       frame_period=5.0)
    m = (t >= 11.75) & (t <= 12.0) & (f0 > 0)
    print(f"    {tag:8} voiced {int(m.sum())}/{int(((t>=11.75)&(t<=12.0)).sum())}  "
          f"F0 {np.round(f0[m][:12], 1)}")

fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharex=True)
for ax, (tag, _) in zip(axes, files):
    ax.plot(np.arange(a, b) / sr, data[tag][a:b], lw=0.8)
    ax.set_ylabel(tag)
    ax.grid(alpha=0.3)
axes[0].set_title("11.78-11.94 s close-up (mask ends at 11.896)")
plt.tight_layout()
dst = os.path.join(AC, "samples/long1", "zoom_11.78-11.94.png")
plt.savefig(dst, dpi=110)
plt.close()
print("wrote", dst)
