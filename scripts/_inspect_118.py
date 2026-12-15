#!/usr/bin/env python3
"""What does the repair do in 11.75-12.00 s (the がわ vowel)?"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

PARTS = [ln.strip() for ln in open(os.path.join(AC, "samples/long1/ref.txt"),
                                   encoding="utf-8") if ln.strip()]
dump = os.path.join(AC, "samples/long1/_dump_118")
os.makedirs(dump, exist_ok=True)
info = SR.repair(os.path.join(AC, "samples/long1/long13.wav"), None,
                 os.path.join(AC, "samples/long1/_tmp_118.wav"),
                 engine="world", mode="offset", text_parts=PARTS,
                 strength=0.6, max_shift_st=2.5, dump_dir=dump)
d = np.load(os.path.join(dump, "03_f0_analysis.npz"))
f0, t, voiced = d["f0_hz"], d["t_sec"], d["voiced"]
applied = d["offset_field_st"]
raw = d["field_raw_st"]
target = d["target_hz"]

print(f"\n  {'t':>7} {'f0':>8} {'voiced':>6} {'raw':>7} {'applied':>7} {'target':>8}")
for i in np.where((t >= 11.75) & (t <= 12.00))[0]:
    print(f"  {t[i]:7.3f} {f0[i]:8.1f} {int(voiced[i]):6d} {raw[i]:+7.2f} "
          f"{applied[i]:+7.2f} {target[i]:8.1f}")

prep = jp.prepare_learner_audio(os.path.join(AC, "samples/long1/long13.wav"))
spans, _ = SR.align(prep, "".join(PARTS), SR.CKPT)
y0, sr = sf.read(os.path.join(AC, "samples/long1/long13.wav"), dtype="float64")
if y0.ndim > 1:
    y0 = y0.mean(axis=1)
may = SR._span_mask(spans, len(y0), sr, y=y0)
a, b = int(11.78 * sr), int(11.92 * sr)
print("\n  may mask in 11.78-11.92:", may[a:b].mean())
runs = []
i = a
while i < b:
    if not may[i]:
        i += 1
        continue
    j = i
    while j < b and may[j]:
        j += 1
    runs.append((i / sr, j / sr))
    i = j
print("  mask runs:", [(round(x, 3), round(y, 3)) for x, y in runs])
