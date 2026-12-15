#!/usr/bin/env python3
"""Verify the LF warning fires on LF-damaged input and stays quiet on clean input."""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

ROB = os.path.join(AC, "dataset", "robustness")
print(f"{'file':22} {'LF ratio':>9}  warning?")
for fn in ("clean.wav", "aac32.wav", "snr20.wav", "hp180.wav", "bandlimit.wav",
           "reverb.wav", "snr5.wav"):
    p = os.path.join(ROB, fn)
    if not os.path.exists(p):
        continue
    v = jp.lowfreq_ratio(jp.prepare_learner_audio(p))
    warn = "YES ⚠" if (np.isfinite(v) and v < 0.30) else "no"
    print(f"{fn:22} {v:9.3f}  {warn}")
