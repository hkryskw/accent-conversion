#!/usr/bin/env python3
"""Is PSOLA broken, or is the test material unsuitable? Use a controlled synthetic signal.

A sum of harmonics with a known constant F0 is exactly what TD-PSOLA is designed to
reconstruct. Identity (same target F0) should return it almost perfectly. If this passes,
the implementation is sound and the earlier failure is about the real recording (unvoiced
noise, F0 tracking jitter); if it fails, the algorithm has a bug.
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from psola import f0_per_sample, pitch_marks, psola  # noqa: E402

SR = 48000
DUR = 1.0
F0 = 150.0


def harmonic_tone(f0=F0, sr=SR, dur=DUR, nh=12):
    t = np.arange(int(sr * dur)) / sr
    y = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, nh + 1))
    return 0.3 * y / np.abs(y).max()


y = harmonic_tone()
n = len(y)
# constant F0, no unvoiced frames
f0_frames = np.full(int(DUR / 0.005) + 1, F0)
f0_sp = f0_per_sample(f0_frames, 0.005, n, SR)
marks, voiced = pitch_marks(f0_sp, SR)
print(f"synthetic: {DUR}s @ {SR} Hz, F0={F0} Hz")
print(f"  pitch marks: {len(marks)}  (expected ~{F0*DUR:.0f})")
if len(marks) > 3:
    d = np.diff(marks)
    print(f"  mark spacing: mean {d.mean():.2f}  min {d.min()}  max {d.max()} "
          f"(period = {SR/F0:.2f} samples)")
print(f"  voiced fraction: {voiced.mean()*100:.1f}%")

y2 = psola(y, SR, f0_sp, f0_sp)
n2 = min(len(y), len(y2))
c = float(np.corrcoef(y[:n2], y2[:n2])[0, 1])
ref = float(np.sqrt((y[:n2] ** 2).mean()))
err = float(np.sqrt(((y[:n2] - y2[:n2]) ** 2).mean()))
print(f"\nidentity PSOLA on synthetic: corr {c:.5f}  SNR {20*np.log10(ref/(err+1e-12)):.1f} dB")

# also try a pure sine (simplest possible case)
t = np.arange(n) / SR
s = 0.3 * np.sin(2 * np.pi * F0 * t)
s2 = psola(s, SR, f0_sp, f0_sp)
c2 = float(np.corrcoef(s, s2[:len(s)])[0, 1])
print(f"identity PSOLA on pure sine: corr {c2:.5f}")

# and a real pitch shift on the synthetic tone (verify F0 actually moves)
target = f0_sp * (2 ** (-3 / 12))
s3 = psola(s, SR, f0_sp, target)
zc = np.sum(np.abs(np.diff(np.sign(s3))) > 0) / (2 * DUR)
print(f"sine shifted -3 st: zero-crossing estimate {zc:.1f} Hz "
      f"(expected {F0 * 2**(-3/12):.1f})")
