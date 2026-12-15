#!/usr/bin/env python3
"""Force-version per-mora change + loudness-matched file."""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

text = open(os.path.join(AC, "samples/rec16/rec16.txt"), encoding="utf-8").read().strip()
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/rec16/rec16.wav"))
spans, _ = SR.align(prep, text, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
a = jp.mora_f0_st(prep, groups)
b = jp.mora_f0_st(jp.prepare_learner_audio(
    os.path.join(AC, "samples/rec16/rec16_fixed_force.wav")), groups)
m = np.isfinite(a) & np.isfinite(b)
d = b[m] - a[m]
print(f"  force (1.0/8.0): mean|Δ| {np.mean(np.abs(d)):.2f} st  min {d.min():+.2f}  "
      f"max {d.max():+.2f}  |Δ|>2 st: {int((np.abs(d)>2).sum())}/{len(d)}")
y, sr = sf.read(os.path.join(AC, "samples/rec16/rec16_fixed_force.wav"), dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
T = 10 ** (-1 / 20)
out = os.path.join(AC, "samples/rec16/rec16_force_after_lm.wav")
sf.write(out, (y * (T / np.abs(y).max())).astype("float32"), sr)
print("  wrote", out)
