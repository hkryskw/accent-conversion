#!/usr/bin/env python3
"""Loudness-matched A/B for the colleague take."""
import numpy as np
import soundfile as sf

TARGET = 10 ** (-1.0 / 20)
PAIRS = (("1_before", "samples/colleague/test-test.wav",
          "samples/colleague/1_before.wav"),
         ("2_after", "samples/colleague/test-test_fixed.wav",
          "samples/colleague/2_after.wav"))

for tag, src, dst in PAIRS:
    y, sr = sf.read(src, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    pk = float(np.abs(y).max())
    gain_db = 20 * np.log10(TARGET / pk)
    sf.write(dst, (y * (TARGET / pk)).astype("float32"), sr)
    print(f"  {tag}: {len(y)/sr:.2f}s  peak {20*np.log10(pk):+.1f} dBFS  "
          f"gain {gain_db:+.1f} dB -> {dst}")
