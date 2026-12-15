#!/usr/bin/env python3
"""Validate dataset/jvs100_style_vectors.npz: shapes, finiteness, normalisation."""
import numpy as np

p = "/mnt/d/自研模型/accent-conversion/dataset/jvs100_style_vectors.npz"
d = np.load(p, allow_pickle=True)
print("keys:", sorted(d.files))
X = d["prosody_vectors"]
F = d["prosody_features"]
print("speaker_ids:", len(d["speaker_ids"]), d["speaker_ids"][:5], "...", d["speaker_ids"][-3:])
print("prosody_features:", F.shape, "finite:", bool(np.all(np.isfinite(F))))
print("prosody_vectors :", X.shape, "finite:", bool(np.all(np.isfinite(X))))
norms = np.linalg.norm(X, axis=1)
print("L2 norms:", norms.min(), norms.max())
print("scaler_mean:", np.round(d["scaler_mean"], 4))
print("scaler_std :", np.round(d["scaler_std"], 4))
print("\ntimbre keys present:", [k for k in d.files if k.startswith("timbre_")])
for k in ("timbre_f0_med_hz", "timbre_hnr_db", "timbre_noise_floor_rms"):
    v = d[k]
    print(f"  {k}: min {v.min():.2f} med {np.median(v):.2f} max {v.max():.2f}")
print("\nfeature ranges:")
for i, name in enumerate(d["feature_names"]):
    print(f"  {name:34} min {F[:, i].min():9.3f} max {F[:, i].max():9.3f}")
