#!/usr/bin/env python3
"""Crest factor in 11.5-12.0 s: is BigVGAN introducing spikes or keeping the source's own?"""
import os

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
for tag, rel in (("original", "samples/long1/long13.wav"),
                 ("world", "samples/long1/long13_v6.wav"),
                 ("bigvgan", "samples/long1/long13_bigvgan.wav")):
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    a, b = int(11.45 * sr), int(12.20 * sr)
    seg = y[a:b]
    hop = int(sr * 0.01)
    n = len(seg) // hop
    frames = seg[:n * hop].reshape(n, hop)
    peak = np.abs(frames).max(axis=1)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    crest = peak / (rms + 1e-12)
    loud = rms > np.median(rms)
    print(f"  {tag:9} peak {np.abs(seg).max():.4f}  "
          f"median crest (loud frames) {np.median(crest[loud]):.2f}  "
          f"p95 crest {np.percentile(crest[loud], 95):.2f}  "
          f"max crest {crest[loud].max():.2f}")
