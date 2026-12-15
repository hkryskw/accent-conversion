#!/usr/bin/env python3
"""Is the deep pitch dip in s09 inherited from Seed-VC rather than our F0 layer?
Compare low-percentile pitch (relative to each file's own median) across all takes."""
import os

import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion/baseline_outputs"
D16 = "/mnt/d/自研模型/accent-conversion/my_shadowing_16k"


def low_pct(path):
    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    f0, _ = pw.harvest(y, sr, f0_floor=60, f0_ceil=400, frame_period=5.0)
    v = f0 > 0
    st = 12 * np.log2(f0[v] / np.median(f0[v]))
    return float(np.percentile(st, 3)), float(np.percentile(st, 97))


print(f"{'file':10}{'learner p03':>12}{'v3 p03':>9}{'v10 p03':>9}{'v12 p03':>9}{'  |  '}"
      f"{'learner p97':>13}{'v3 p97':>9}{'v10 p97':>9}{'v12 p97':>9}")
print("-" * 92)
acc = {"l": [], "v3": [], "v10": [], "v12": []}
for i in range(1, 11):
    n = f"s{i:02d}.wav"
    paths = [os.path.join(D16, n), os.path.join(AC, "bridge_v3", f"conv_{n}"),
             os.path.join(AC, "bridge_v10_phonealign", f"conv_{n}"),
             os.path.join(AC, "bridge_v12_expand", f"conv_{n}")]
    if not all(os.path.exists(p) for p in paths):
        continue
    lo = [low_pct(p) for p in paths]
    for key, idx in (("l", 0), ("v3", 1), ("v10", 2), ("v12", 3)):
        acc[key].append(lo[idx][0])
    print(f"{n:10}{lo[0][0]:>12.2f}{lo[1][0]:>9.2f}{lo[2][0]:>9.2f}{lo[3][0]:>9.2f}   |  "
          f"{lo[0][1]:>13.2f}{lo[1][1]:>9.2f}{lo[2][1]:>9.2f}{lo[3][1]:>9.2f}")

print("-" * 92)
for k, label in (("l", "learner"), ("v3", "v3 (VC only)"), ("v10", "v10"),
                 ("v12", "v12 (expanded)")):
    print(f"mean {label:18} p03 = {np.mean(acc[k]):+.2f} st")
