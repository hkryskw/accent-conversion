#!/usr/bin/env python3
"""Check the raw stereo file: if the two channels are out of phase, the mono downmix
cancels much of the signal and the phone model hears vowels and sibilants wrongly."""
import sys

import numpy as np
import soundfile as sf

for p in sys.argv[1:]:
    y, sr = sf.read(p, dtype="float32", always_2d=True)
    print(f"\n{p}")
    print(f"  sr={sr} shape={y.shape}")
    if y.shape[1] >= 2:
        a, b = y[:, 0], y[:, 1]
        c = float(np.corrcoef(a, b)[0, 1])
        print(f"  channel correlation = {c:+.4f}")
        print(f"  rms L={np.sqrt((a**2).mean()):.4f} R={np.sqrt((b**2).mean()):.4f}")
        mono = 0.5 * (a + b)
        diff = 0.5 * (a - b)
        print(f"  rms sum={np.sqrt((mono**2).mean()):.4f} "
              f"diff={np.sqrt((diff**2).mean()):.4f}  "
              f"ratio={np.sqrt((mono**2).mean())/max(1e-9, np.sqrt((diff**2).mean())):.2f}")
        if c < -0.3:
            print("  !! channels appear OUT OF PHASE - the downmix is cancelling energy")
