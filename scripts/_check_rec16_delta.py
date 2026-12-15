#!/usr/bin/env python3
"""How much did rec16's pitch actually change, mora by mora?"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

text = open(os.path.join(AC, "samples/rec16/rec16.txt"), encoding="utf-8").read().strip()
parts = [text]
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/rec16/rec16.wav"))
spans, _ = SR.align(prep, "".join(parts), SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
a = jp.mora_f0_st(jp.prepare_learner_audio(os.path.join(AC, "samples/rec16/rec16.wav")),
                  groups)
b = jp.mora_f0_st(jp.prepare_learner_audio(os.path.join(AC, "samples/rec16/rec16_fixed.wav")),
                  groups)
m = np.isfinite(a) & np.isfinite(b)
d = b[m] - a[m]
print(f"morae {len(a)}  voiced-both {m.sum()}")
print(f"  |Δ| mean {np.mean(np.abs(d)):.2f} st  median {np.median(d):+.2f}  "
      f"min {d.min():+.2f}  max {d.max():+.2f}")
print(f"  |Δ|>0.5 st: {int((np.abs(d)>0.5).sum())}/{len(d)}   "
      f"|Δ|>1.0: {int((np.abs(d)>1.0).sum())}   |Δ|>1.4: {int((np.abs(d)>1.4).sum())}")

# target (style-scaled) and learner contour, to show how far apart they were
import json
j = json.load(open(os.path.join(AC, "samples/rec16/rec16_fixed_style.json"),
                   encoding="utf-8"))
scale = j["scale"]
tmpl = np.concatenate([predict_sentence_contour(t) for t in parts])
tmpl = tmpl - np.nanmedian(tmpl)
tgt = tmpl * scale
print(f"\n  style scale x{scale:.2f}; target p90-p10 "
      f"{np.percentile(tgt,90)-np.percentile(tgt,10):.2f} st; "
      f"learner p90-p10 {np.nanpercentile(a,90)-np.nanpercentile(a,10):.2f} st")
print("  per-mora learner -> fixed (st re 100 Hz):")
for i in range(len(a)):
    if np.isfinite(a[i]) and np.isfinite(b[i]):
        print(f"    {i:2d}  {a[i]:+6.2f} -> {b[i]:+6.2f}  ({b[i]-a[i]:+5.2f})  "
              f"target {tgt[i]:+6.2f}")
