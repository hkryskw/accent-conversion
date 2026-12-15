#!/usr/bin/env python3
"""Inspect the new recording before repairing."""
import os
import subprocess

import soundfile as sf

src = "/mnt/c/Users/yasuk/Documents/录音/录音 (14).wav"
print("exists:", os.path.exists(src))
if os.path.exists(src):
    info = sf.info(src)
    print(info)
    y, sr = sf.read(src, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    import numpy as np
    print(f"duration {len(y)/sr:.3f}s  peak {np.abs(y).max():.4f}  "
          f"rms {20*np.log10(np.sqrt((y**2).mean())+1e-12):.1f} dBFS")
