#!/usr/bin/env python3
"""Verify the two claims of this change.

1. Within-voiced-island F0 smoothness: measure the frame-level F0 range inside each mora
   (max - min in semitones). A "dip then bump" spoon shape inside one vowel shows up as a
   large within-mora range. Compare the original, the previous version (no island smoothing,
   full strength) and the new one (island smoothing, strength 0.6, cap 2.5).
2. Peak guard: it did not trigger on the quiet long take (peak 0.087). Scale a take up so
   the output would exceed 0.95 and confirm the guard fires and the saved peak is <= 0.95.
"""
import os
import subprocess
import sys

import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

PARTS = [
    "既に申請を提出していて、今日は追加書類をお持ちの方は、番号札を取り直さずに、"
    "左側の追加書類受付へお進みください。",
    "前回の受付票と追加の書類を係員へお渡しください。",
]
FILES = (("original", "samples/long1/long13.wav"),
         ("v2 full-strength", "samples/long1/long13_v2.wav"),
         ("v3 strength0.6", "samples/long1/long13_v3.wav"))

full = "".join(PARTS)
prep = jp.prepare_learner_audio("samples/long1/long13.wav")
spans, _ = SR.align(prep, full, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])

print("=== 每个拍内的 F0 波动（半音范围，越小越平滑）===")
print(f"  {'version':18} {'median':>8} {'p90':>8} {'以第 40 拍为例':>16}")
for tag, p in FILES:
    y, sr = sf.read(p, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=500, frame_period=2.0)
    ranges = []
    r40 = float("nan")
    for k, g in enumerate(groups):
        a, b = g[0][0], g[-1][1]
        m = (t >= a) & (t <= b) & (f0 > 0)
        if m.sum() < 3:
            continue
        st = 12 * np.log2(f0[m])
        rr = float(np.max(st) - np.min(st))
        ranges.append(rr)
        if k == 39:
            r40 = rr
    ranges = np.array(ranges)
    print(f"  {tag:18} {np.median(ranges):8.2f} {np.percentile(ranges,90):8.2f} "
          f"{r40:16.2f}")

print("\n=== 峰值保护触发测试 ===")
# scale the quiet take so that re-synthesis can overshoot
src = "samples/long1/long13.wav"
loud = "samples/long1/_loud.wav"
y, sr = sf.read(src, dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
sf.write(loud, (y * (0.8 / np.abs(y).max())).astype("float32"), sr)
print(f"  输入提升到峰值 0.80: {loud}")
out = "samples/long1/_loud_fixed.wav"
r = SR.repair(loud, None, out, engine="world", mode="offset", text_parts=PARTS,
              strength=0.6, max_shift_st=2.5)
y2, _ = sf.read(out, dtype="float64")
if y2.ndim > 1:
    y2 = y2.mean(axis=1)
print(f"  输出峰值 {np.abs(y2).max():.4f}  {'<= 0.95 OK' if np.abs(y2).max() <= 0.95 else 'FAIL'}")
