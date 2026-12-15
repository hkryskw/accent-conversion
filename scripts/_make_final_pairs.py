#!/usr/bin/env python3
"""Loudness-matched final comparison files for the two colleague takes."""
import os

import numpy as np
import soundfile as sf

TARGET = 10 ** (-1.0 / 20)
OUT = "samples/final"
os.makedirs(OUT, exist_ok=True)

PAIRS = (
    ("take1_before", "samples/colleague/test-test.wav"),
    ("take1_after", "samples/_v2_take1.wav"),
    ("take2_before", "samples/colleague2/take2.wav"),
    ("take2_after", "samples/_v2_take2.wav"),
)
for tag, src in PAIRS:
    y, sr = sf.read(src, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    sf.write(os.path.join(OUT, f"{tag}.wav"),
             (y * (TARGET / np.abs(y).max())).astype("float32"), sr)
    print(f"  {tag}: {len(y)/sr:.2f}s")
