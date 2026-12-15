#!/usr/bin/env python3
"""Loudness-matched pair for the style-matched repair, plus a short match summary."""
import json
import os

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
TARGET = 10 ** (-1.0 / 20)
PAIR = (("before", "samples/long1/long13.wav"),
        ("after", "samples/long1/long13_style_matched.wav"))
for tag, rel in PAIR:
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    dst = os.path.join(AC, "samples/long1", f"style_{tag}_lm.wav")
    sf.write(dst, (y * (TARGET / np.abs(y).max())).astype("float32"), sr)
    print(f"  {tag}: {len(y)/sr:.2f}s -> {dst}")

j = json.load(open(os.path.join(AC, "samples/long1/long13_style_matched_style.json"),
                   encoding="utf-8"))
print("\n  matched:", j["match"]["matched"], "cos", j["match"]["top5"][0]["cosine"])
print("  matched span:", j["match"]["matched_span_st"], "target span:", j["target_span_st"],
      "scale:", j["scale"])
print("  repair:", {k: j["repair"][k] for k in ("r_before", "r_after", "final_dur_s")})
print("  out pitch span:", j["out_pitch_span"])
