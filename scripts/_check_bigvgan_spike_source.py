#!/usr/bin/env python3
"""Is the 11.897 s spike in the raw BigVGAN synthesis, or created by blending?"""
import os

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
for tag, rel in (("bigvgan-from-v6", "samples/long1/long13_v6_bigvgan.wav"),
                 ("bigvgan-output", "samples/long1/long13_bigvgan.wav"),
                 ("world-v6", "samples/long1/long13_v6.wav")):
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    big = np.where(np.abs(y) > 0.1)[0]
    print(f"  {tag:16} |y|>0.1 count {len(big)}"
          + (f" first at {big[:5]/sr}" if len(big) else ""))
    # spike times clustered
    if len(big):
        groups = []
        s = big[0]
        p = big[0]
        for k in big[1:]:
            if k - p > sr // 100:
                groups.append((s, p))
                s = k
            p = k
        groups.append((s, p))
        print("     clusters:", [(round(a / sr, 3), round(b / sr, 3)) for a, b in groups[:10]])
