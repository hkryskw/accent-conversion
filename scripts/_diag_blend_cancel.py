#!/usr/bin/env python3
"""Is the level dip / extra noise caused by blending two out-of-phase signals?

Where the repair mixes the WORLD output back with the original at partial weight (the
12 ms fades, and any place the mask coverage is partial), the two signals have different
phase, so 0.5/0.5 mixing can cancel. Check whether the frames that lost the most level are
exactly the ones with weight near 0.5.
"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

T0, T1 = 3.65, 3.85
PARTS = [
    "既に申請を提出していて、今日は追加書類をお持ちの方は、番号札を取り直さずに、"
    "左側の追加書類受付へお進みください。",
    "前回の受付票と追加の書類を係員へお渡しください。",
]
y, sr = sf.read(os.path.join(AC, "samples/long1/long13.wav"), dtype="float64")
if y.ndim > 1:
    y = y.mean(axis=1)
y2, _ = sf.read(os.path.join(AC, "samples/long1/long13_v3.wav"), dtype="float64")
if y2.ndim > 1:
    y2 = y2.mean(axis=1)

prep = jp.prepare_learner_audio(os.path.join(AC, "samples/long1/long13.wav"))
spans, _ = SR.align(prep, "".join(PARTS), SR.CKPT)
may = SR._span_mask(spans, len(y), sr)
w = SR._smooth_weight(may, sr, 12.0)

hop = int(sr * 0.005)
a, b = int(T0 * sr), int(T1 * sr)
rows = []
for s in range(a, b, hop * 4):
    e1 = np.sqrt((y[s:s + hop * 4] ** 2).mean()) + 1e-12
    e2 = np.sqrt((y2[s:s + hop * 4] ** 2).mean()) + 1e-12
    ww = float(w[s:s + hop * 4].mean())
    rows.append((s / sr, 20 * np.log10(e2 / e1), ww))

print(f"  {'t':>7} {'gain(dB)':>9} {'blend_w':>8}")
for t, g, ww in rows:
    flag = ""
    if 0.15 < ww < 0.85 and g < -3:
        flag = "  <- 混合区且电平下降"
    print(f"  {t:7.3f} {g:+9.2f} {ww:8.2f}{flag}")

gs = np.array([g for _, g, _ in rows])
ws = np.array([ww for _, _, ww in rows])
mix = (ws > 0.15) & (ws < 0.85)
print(f"\n  混合区帧数 {mix.sum()} / {len(ws)}   "
      f"混合区平均电平变化 {gs[mix].mean():+.2f} dB   "
      f"纯区 {gs[~mix].mean():+.2f} dB")
if mix.sum() > 2 and (~mix).any():
    print(f"  相关系数 corr(|w-0.5|, gain) = "
          f"{np.corrcoef(np.abs(ws-0.5), gs)[0,1]:+.3f}")
