#!/usr/bin/env python3
"""rec17: per-mora pitch change for low (0.6/2.5) vs force (1.0/8.0)."""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

TEXT = "心からの自信が満ちた"
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/rec17/rec17.wav"))
spans, _ = SR.align(prep, TEXT, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
a = jp.mora_f0_st(prep, groups)
print("morae:", len(groups))
for tag, rel in (("low 0.6/2.5", "samples/rec17/rec17_fixed_low.wav"),
                 ("force 1.0/8.0", "samples/rec17/rec17_fixed.wav")):
    b = jp.mora_f0_st(jp.prepare_learner_audio(os.path.join(AC, rel)), groups)
    m = np.isfinite(a) & np.isfinite(b)
    d = b[m] - a[m]
    print(f"\n{tag}: mean|Δ| {np.mean(np.abs(d)):.2f} st  min {d.min():+.2f}  "
          f"max {d.max():+.2f}")
    for i in range(len(a)):
        if np.isfinite(a[i]) and np.isfinite(b[i]):
            print(f"  {i:2d}  {a[i]:+6.2f} -> {b[i]:+6.2f}  ({b[i]-a[i]:+5.2f})")
