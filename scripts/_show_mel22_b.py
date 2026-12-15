#!/usr/bin/env python3
"""Get the mel frontend constants and inspect a cached mel file."""
import re

import numpy as np

p = "/mnt/d/自研模型/accent-conversion/scripts/train_fs2_joint.py"
src = open(p, encoding="utf-8").read()
for name in ("SR", "N_FFT", "WIN", "HOP", "N_MEL", "FRAME_MS", "MEL22"):
    m = re.search(rf"^{name}\s*=\s*(.+)$", src, re.M)
    print(f"  {name} = {m.group(1) if m else '(not found)'}")

m = np.load("/mnt/d/自研模型/accent-conversion/dataset/mel22/"
            "jvs001_nonpara30_BASIC5000_0025.npy")
print("mel22 shape:", m.shape, m.dtype)
print("range:", float(m.min()), float(m.max()))
