#!/usr/bin/env python3
"""Why is the low-frequency ratio 4.594 on take 2?

Normal speech measures about 0.24. Nineteen times that means something dominates below
~150 Hz: DC offset, room rumble, mains hum, or handling noise. Pitch tracking and any
contour comparison are meaningless until this is understood, so measure it before touching
the audio.
"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

P = os.path.join(AC, "samples", "colleague2", "take2.wav")
y, sr = sf.read(P, dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)

print(f"file {len(y)/sr:.1f}s  sr={sr}")
print(f"  DC offset (mean) = {y.mean():+.6f}")
print(f"  peak {np.abs(y).max():.4f}  RMS {np.sqrt((y**2).mean()):.5f}")

Y = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
f = np.fft.rfftfreq(len(y), 1 / sr)
tot = Y.sum() + 1e-30
print("\n  各频段能量占比:")
for lo, hi in ((0, 20), (20, 50), (50, 80), (80, 150), (150, 300),
               (300, 1000), (1000, 4000), (4000, 16000)):
    m = (f >= lo) & (f < hi)
    print(f"    {lo:5d}-{hi:5d} Hz : {Y[m].sum()/tot*100:6.2f}%")

# strongest discrete peaks below 300 Hz -> hum?
low = (f > 20) & (f < 300)
idx = np.argsort(Y[low])[::-1][:8]
print("\n  低频最强离散峰:")
for i in idx:
    freq = f[low][i]
    print(f"    {freq:7.1f} Hz   {10*np.log10(Y[low][i]/tot + 1e-30):+7.1f} dB(rel)")

print(f"\n  jp.lowfreq_ratio = {jp.lowfreq_ratio(P):.3f}")

# how much does a 80 Hz high-pass change things?
import subprocess
for hz in (60, 80, 120):
    out = os.path.join(AC, "samples", "colleague2", f"_hp{hz}.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", P, "-filter:a",
                    f"highpass=f={hz}:poles=2", out], check=True)
    y2, _ = sf.read(out, dtype="float64")
    if y2.ndim > 1:
        y2 = y2.mean(axis=1)
    print(f"  highpass {hz:3d} Hz -> lowfreq_ratio {jp.lowfreq_ratio(out):.3f}  "
          f"RMS {20*np.log10(np.sqrt((y2**2).mean())+1e-12):+.1f} dBFS  "
          f"peak {np.abs(y2).max():.4f}")
