#!/usr/bin/env python3
"""Quality scan of the style library: finiteness, duplicates, and robust outliers."""
import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
d = np.load(AC + "/dataset/jvs100_style_vectors.npz", allow_pickle=True)
ids = list(d["speaker_ids"])
F = d["prosody_features"]
X = d["prosody_vectors"]
names = [str(x) for x in d["feature_names"]]
print("speakers:", len(ids), " dropped:", list(d["dropped_speakers"]))
print("finite features:", bool(np.all(np.isfinite(F))),
      " finite vectors:", bool(np.all(np.isfinite(X))))
norms = np.linalg.norm(X, axis=1)
print("L2 norms min/max:", norms.min(), norms.max())

# robust outliers (MAD) per feature
print("\nrobust outlier scan (|x - median| > 5 MAD):")
total = 0
for j, nm in enumerate(names):
    v = F[:, j]
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    if mad <= 1e-12:
        continue
    out = [(ids[i], round(float(v[i]), 3)) for i in range(len(v))
           if abs(v[i] - med) > 5 * mad]
    if out:
        total += len(out)
        print(f"  {nm}: {out}")
print("  total outlier entries:", total)

# duplicate vectors?
from itertools import combinations
dup = 0
for i, j in combinations(range(len(X)), 2):
    if float(X[i] @ X[j]) > 0.9999:
        dup += 1
print("near-duplicate pairs (cos > 0.9999):", dup)

# f0 coverage (male/female)
f0 = d["timbre_f0_med_hz"]
print("\nf0 med distribution: min %.0f  p25 %.0f  median %.0f  p75 %.0f  max %.0f Hz"
      % (f0.min(), np.percentile(f0, 25), np.median(f0), np.percentile(f0, 75), f0.max()))
print("male-like (<165 Hz):", int((f0 < 165).sum()), " female-like (>=165):", int((f0 >= 165).sum()))
