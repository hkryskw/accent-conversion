#!/usr/bin/env python3
"""Inspect the two channels of each shadowing recording: identical? level? correlation?"""
import glob
import os

import numpy as np
import soundfile as sf

D = "/mnt/d/自研模型/accent-conversion/my_shadowing"
files = sorted(glob.glob(os.path.join(D, "*.wav")))
print(f"{'file':22}{'dur':>6}{'L_rms':>9}{'R_rms':>9}{'L-R_corr':>10}{'identical':>11}{'max_diff':>10}")
for f in files:
    y, sr = sf.read(f, dtype="float64")
    if y.ndim == 1:
        print(f"{os.path.basename(f):22} mono")
        continue
    L, R = y[:, 0], y[:, 1]
    rl = float(np.sqrt(np.mean(L ** 2)))
    rr = float(np.sqrt(np.mean(R ** 2)))
    corr = float(np.corrcoef(L, R)[0, 1]) if L.std() > 1e-9 and R.std() > 1e-9 else float("nan")
    diff = float(np.max(np.abs(L - R)))
    ident = "YES" if diff < 1e-6 else "no"
    print(f"{os.path.basename(f):22}{len(y)/sr:>6.2f}{rl:>9.4f}{rr:>9.4f}{corr:>10.4f}{ident:>11}{diff:>10.6f}")
