#!/usr/bin/env python3
"""Cross-check take3's odd morae with harvest.

take3 shows isolated spikes (mora 24 = +3.19 where target is -3.68; mora 32 = -4.44 where
target is -0.75). Before reporting those as the learner's errors, confirm with a second
pitch estimator. Same policy as before: don't blame the speaker for a tracking artifact.
"""
import os
import sys

import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from align_phones import align  # noqa: E402

UTT = "VOICEACTRESS100_003"
TEXT = jp.transcripts()[UTT]
CKPT = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
WAV = os.path.join(AC, "samples", "VOICEACTRESS100_003_standard_take3.wav")
tmpl = np.load(os.path.join(AC, "dataset", "jvs_sentence_std.npz"),
               allow_pickle=True)[UTT]


def harvest_mora(p, groups, sr=16000, floor=60.0, ceil=400.0):
    y, _ = sf.read(p, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    f0, t = pw.harvest(y, sr, f0_floor=floor, f0_ceil=ceil, frame_period=5.0)
    out = []
    for g in groups:
        a, b = g[0][0], g[-1][1]
        m = (t >= a) & (t < b) & (f0 > 0)
        v = f0[m]
        out.append(12 * np.log2(float(np.median(v)) / 100.0) if v.size >= 2 else np.nan)
    return np.array(out)


p = jp.prepare_learner_audio(WAV)
spans, score = align(p, TEXT, CKPT)
g = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                    if s["start"] is not None])
praat = jp.mora_f0_st(p, g)
harv = harvest_mora(p, g)

for name, v in (("praat", praat), ("harvest", harv)):
    a = v - np.nanmean(v)
    ok = np.isfinite(a) & np.isfinite(tmpl)
    r = float(np.corrcoef(a[ok], tmpl[ok])[0, 1])
    d = np.diff(a)
    fin = np.where(np.isfinite(d))[0]
    print(f"{name:8} r={r:+.3f} falls={[int(i)+1 for i in fin if d[i] <= -4.0]}")

both = np.isfinite(praat) & np.isfinite(harv)
print(f"praat vs harvest agreement: r={np.corrcoef(praat[both], harv[both])[0,1]:+.3f}\n")

print(f"{'#':>3} {'target':>7} {'praat':>7} {'harvest':>8} {'Δ':>7}")
for i in range(min(len(tmpl), len(harv))):
    d = harv[i] - praat[i] if np.isfinite(harv[i]) and np.isfinite(praat[i]) else np.nan
    flag = "  <-- 分歧" if np.isfinite(d) and abs(d) > 3 else ""
    sus = "  *" if i + 1 in (24, 32) else ""
    print(f"{i+1:3d} {tmpl[i]:+7.2f} {praat[i]:+7.2f} {harv[i]:+8.2f} {d:+7.2f}{flag}{sus}")
