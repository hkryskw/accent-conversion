#!/usr/bin/env python3
"""One-pass repair of the 26 s recording: no splitting, no splicing.

Checks that matter:
  * mora count from the full-transcript alignment equals the concatenated predicted contour
  * output duration equals input duration (frame-exact): no timing drift, no reordering
  * r measured with scaled boundaries (== original boundaries here, since scale must be 1.0)
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

SRC = os.path.join(AC, "samples", "long1", "long13.wav")
OUT = os.path.join(AC, "samples", "long1", "long13_onepass.wav")
PARTS = [
    "既に精神を提出していて、今日は追加書類をお持ちの方は、番号蓋を取り直さずに、"
    "左側の追加書類受付へお進みください。",
    "前回の受付票と追加の書類を係員へお渡しください。",
]

full = "".join(PARTS)
preds = [predict_sentence_contour(t) for t in PARTS]
total = sum(len(p) for p in preds)
print(f"predicted contours: {[len(p) for p in preds]} -> {total} morae")

prep = jp.prepare_learner_audio(SRC)
spans, score = SR.align(prep, full, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
print(f"alignment of full transcript: {len(groups)} morae, score {score:.2f}")
print(f"match: {'YES' if len(groups) == total else 'NO'}")

info = SR.repair(SRC, None, OUT, engine="world", mode="offset", max_st=6.0,
                 text_parts=PARTS)
print("\nresult:")
for k in ("r_before", "r_after", "r_after_method", "base_hz_before",
          "target_median_hz", "final_dur_s"):
    print(f"  {k}: {info.get(k)}")

d_in = sf.info(SRC).duration
d_out = sf.info(OUT).duration
print(f"\n  duration in {d_in:.3f}s  out {d_out:.3f}s  diff {d_out-d_in:+.3f}s "
      f"({'IDENTICAL' if abs(d_out-d_in) < 1e-3 else 'CHANGED'})")

# loudness-matched pair
TARGET = 10 ** (-1.0 / 20)
for tag, src in (("onepass_before", SRC), ("onepass_after", OUT)):
    y, sr = sf.read(src, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    pk = float(np.abs(y).max())
    dst = os.path.join(AC, "samples", "long1", f"{tag}.wav")
    sf.write(dst, (y * (TARGET / pk)).astype("float32"), sr)
    print(f"  {tag}: {len(y)/sr:.2f}s  gain {20*np.log10(TARGET/pk):+.1f} dB")
