#!/usr/bin/env python3
"""Compare normal vs strong rec16: per-mora pitch change and span."""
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
for tag, rel in (("normal (0.6/2.5)", "samples/rec16/rec16_fixed.wav"),
                 ("strong (1.0/5.0)", "samples/rec16/rec16_fixed_strong.wav")):
    b = jp.mora_f0_st(jp.prepare_learner_audio(os.path.join(AC, rel)), groups)
    m = np.isfinite(a) & np.isfinite(b)
    d = b[m] - a[m]
    print(f"  {tag:16} mean|Δ| {np.mean(np.abs(d)):.2f} st  min {d.min():+.2f}  "
          f"max {d.max():+.2f}  |Δ|>2 st: {int((np.abs(d)>2).sum())}/{len(d)}")
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    T = 10 ** (-1 / 20)
    out = os.path.join(AC, "samples/rec16", "rec16_strong_after_lm.wav"
                       if "strong" in rel else "rec16_normal_after_lm.wav")
    sf.write(out, (y * (T / np.abs(y).max())).astype("float32"), sr)
    print("   wrote", out)
