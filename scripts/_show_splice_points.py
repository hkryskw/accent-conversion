#!/usr/bin/env python3
"""Where did the splice points land after the 100 ms buffer + unvoiced/pause preference?"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

parts = [ln.strip() for ln in open(os.path.join(AC, "samples/long1/ref.txt"),
                                   encoding="utf-8") if ln.strip()]
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/long1/long13.wav"))
spans, _ = SR.align(prep, "".join(parts), SR.CKPT)
import soundfile as sf
y, sr = sf.read(os.path.join(AC, "samples/long1/long13.wav"), dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
may = SR._span_mask(spans, len(y), sr, y=y)

regions = []
for (a, b) in SR._mask_runs(may):
    la = SR._preferred_splice(spans, a / sr, -1)
    rb = SR._preferred_splice(spans, b / sr, +1)
    regions.append((a / sr - SR._BUFFER_S if la is None else la,
                    b / sr + SR._BUFFER_S if rb is None else rb))
regions.sort()
merged = []
for (a, b) in regions:
    if merged and a <= merged[-1][1] + 1e-6:
        merged[-1] = (merged[-1][0], max(merged[-1][1], b))
    else:
        merged.append((a, b))


def phone_at(t):
    for s in spans:
        if s.get("start") is not None and s["start"] <= t <= s["end"]:
            return s["phone"]
    return "?"


print("may islands:", len(SR._mask_runs(may)), " merged splice regions:", len(merged))
for (a, b) in merged:
    print(f"  {a:6.2f}-{b:6.2f}s  len {b-a:5.2f}s  "
          f"left@{phone_at(a)}  right@{phone_at(b)}")
