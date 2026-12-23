import os
import sys

import numpy as np
import soundfile as sf

base = "/mnt/d/自研模型/accent-conversion"
orig = sf.read(os.path.join(base, "my_shadowing_16k/s01.wav"), dtype="float64")
y0, sr0 = orig
if y0.ndim > 1:
    y0 = y0.mean(axis=1)
for name in ("psola_self", "world_self", "psola_current", "world_current"):
    p = os.path.join(base, "samples/s01_variants", name + ".wav")
    y, sr = sf.read(p, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    n = min(len(y), len(y0))
    print(name,
          "sr", sr, "len", len(y),
          "maxdiff %.3g" % np.abs(y[:n] - y0[:n]).max(),
          "rmsdiff %.3g" % np.sqrt(np.mean((y[:n] - y0[:n]) ** 2)),
          "identical_pct %.3f" % (100 * np.mean(np.abs(y[:n] - y0[:n]) < 1e-9)),
          "corr %.6f" % np.corrcoef(y[:n], y0[:n])[0, 1],
          "newer", os.path.getmtime(p) > os.path.getmtime(
              os.path.join(base, "my_shadowing_16k/s01.wav")))
