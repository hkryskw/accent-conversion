#!/usr/bin/env python3
"""Why did the per-island level match not change 3.65-3.85 s?"""
import os
import sys

import numpy as np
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
y, sr = sf.read(os.path.join(AC, "samples/long1/long13.wav"), dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/long1/long13.wav"))
spans, _ = SR.align(prep, "".join(PARTS), SR.CKPT)
may = SR._span_mask(spans, len(y), sr)

T0, T1 = 3.65, 3.85
a, b = int(T0 * sr), int(T1 * sr)
print(f"may mask in window: {may[a:b].mean()*100:.1f}%")

# runs of may inside the window (with their durations)
i = a
while i < b:
    if not may[i]:
        i += 1
        continue
    j = i
    while j < b and may[j]:
        j += 1
    print(f"  run {i/sr:.3f}-{j/sr:.3f}  {(j-i)/sr*1000:.0f} ms")
    i = j

# spans covering the window
print("\nspans covering the window:")
for s in spans:
    if s["end"] is None:
        continue
    if s["end"] >= T0 and s["start"] <= T1:
        print(f"  {s['phone']:5} {s['start']:.3f}-{s['end']:.3f}  "
              f"in PITCH_PHONES={s['phone'] in SR.PITCH_PHONES}")

# what does _match_levels see?
wav_after = os.path.join(AC, "samples/long1/long13_v3.wav")
y2, _ = sf.read(wav_after, dtype="float64")
if y2.ndim > 1:
    y2 = y2.mean(axis=1)
print(f"\n  RMS original window {20*np.log10(np.sqrt((y[a:b]**2).mean())+1e-12):.1f}")
print(f"  RMS v3 window       {20*np.log10(np.sqrt((y2[a:b]**2).mean())+1e-12):.1f}")
