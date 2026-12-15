#!/usr/bin/env python3
"""s09: does the imposed contour decline far more than the speaker's own?
Print F0 and RMS in 0.5 s windows for learner / v3 / v10 / native."""
import os

import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion/baseline_outputs"
D16 = "/mnt/d/自研模型/accent-conversion/my_shadowing_16k"
NATIVE = "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit"
UTT = "s09.wav"
WIN = 0.5

CASES = [
    ("learner", os.path.join(D16, UTT)),
    ("native", os.path.join(NATIVE, "VOICEACTRESS100_009.wav")),
    ("v3", os.path.join(AC, "bridge_v3", f"conv_{UTT}")),
    ("v10", os.path.join(AC, "bridge_v10_phonealign", f"conv_{UTT}")),
]


def profile(path):
    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=400, frame_period=5.0)
    n = int(len(y) / sr / WIN)
    f0s, rmss = [], []
    for w in range(n):
        lo, hi = int(w * WIN * sr), int((w + 1) * WIN * sr)
        seg_y = y[lo:hi]
        lo_f, hi_f = int(w * WIN / 0.005), int((w + 1) * WIN / 0.005)
        seg_f = f0[lo_f:hi_f]
        v = seg_f[seg_f > 0]
        f0s.append(float(np.median(v)) if v.size else 0.0)
        rmss.append(float(np.sqrt(np.mean(seg_y ** 2))))
    return f0s, rmss


profiles = {}
for label, p in CASES:
    if os.path.exists(p):
        profiles[label] = profile(p)

n = max(len(v[0]) for v in profiles.values())
print(f"{'win(s)':8}" + "".join(f"{k:>10}" for k in profiles))
for w in range(n):
    row = f"{w*WIN:>6.1f}  "
    for label in profiles:
        f0s = profiles[label][0]
        row += f"{(f'{f0s[w]:.0f}' if w < len(f0s) and f0s[w] else '-'):>10}"
    print(row)

print()
for label, (f0s, rmss) in profiles.items():
    v = [x for x in f0s if x]
    print(f"{label:10} medianF0={np.median(v):6.1f}  首窗={f0s[0]:5.0f}  末窗={f0s[-1]:5.0f}  "
          f"末/首={f0s[-1]/max(f0s[0],1e-6):.2f}  RMS末/首={rmss[-1]/max(rmss[0],1e-9):.2f}")
