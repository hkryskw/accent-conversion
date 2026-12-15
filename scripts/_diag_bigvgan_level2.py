#!/usr/bin/env python3
"""What is the raw BigVGAN output level vs its input (is the 0.25 gain clip binding)?"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import sentence_repair as SR  # noqa: E402

# use the previous WORLD repair as the "synthetic input" (same RMS -25 dBFS path as in repair)
y, sr = sf.read(os.path.join(AC, "samples/long1/long13_v6.wav"), dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
y = y[:sr * 6]      # 6 s is enough for the level check
b = SR._bigvgan_resynth(y, sr)
n = min(len(y), len(b))
rms_in = np.sqrt((y[:n] ** 2).mean())
rms_out = np.sqrt((b[:n] ** 2).mean())
print(f"  input  RMS {rms_in:.5f}  peak {np.abs(y[:n]).max():.3f}")
print(f"  output RMS {rms_out:.5f}  peak {np.abs(b[:n]).max():.3f}")
print(f"  RMS ratio out/in = {rms_out/rms_in:.2f}  -> required gain {rms_in/rms_out:.3f}"
      f"  {'CLIPPED at 0.25' if rms_in/rms_out < 0.25 else 'within [0.25,4]'}")
