#!/usr/bin/env python3
"""Is the mora 5-6 dip in the 003 standard take real, or is the pitch tracker failing?

A human reading コンピュータ doesn't drop 6 semitones on タ/ゲ and climb back for ー. Either
the reader did something odd, or F0 is being mistracked there. Decide from the raw track:
per-mora voiced fraction, within-mora F0 spread, and a coarse F0 trajectory.
"""
import os
import sys

import numpy as np
import parselmouth
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from align_phones import align  # noqa: E402

UTT = "VOICEACTRESS100_003"
TEXT = jp.transcripts()[UTT]
CKPT = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
D = os.path.join(AC, "samples")

db = np.load(os.path.join(AC, "dataset", "jvs_sentence_std.npz"), allow_pickle=True)
tmpl = db[UTT]

src = os.path.join(D, "VOICEACTRESS100_003_standard.wav")
p = jp.prepare_learner_audio(src)
y, sr = sf.read(p, dtype="float32")
if y.ndim > 1:
    y = y.mean(axis=1)

spans, score = align(p, TEXT, CKPT)
g = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans if s["start"] is not None])

pit = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
    pitch_floor=60, pitch_ceiling=600, time_step=0.005)
xs = pit.xs()
f0 = pit.selected_array["frequency"]
strength = pit.selected_array["strength"]

print(f"{UTT}  40 morae  score={score:.1f}  dur={len(y)/sr:.2f}s\n")
print(f"{'#':>3} {'tmpl':>7} {'med':>7} {'p10':>7} {'p90':>7} {'spread':>7} "
      f"{'voiced%':>8} {'str':>5}")
for i, gg in enumerate(g):
    a, b = gg[0][0], gg[-1][1]
    m = (xs >= a) & (xs < b)
    v = f0[m]
    st = strength[m]
    voiced = v > 0
    frac = float(voiced.mean()) if len(v) else 0.0
    if voiced.sum() >= 2:
        vals = 12 * np.log2(v[voiced] / 100.0)
        med = float(np.median(vals))
        p10, p90 = float(np.percentile(vals, 10)), float(np.percentile(vals, 90))
        spread = p90 - p10
        s = float(np.median(st[voiced]))
    else:
        med = p10 = p90 = spread = float("nan")
        s = float("nan")
    mark = ""
    if i in (4, 5):
        mark = "   <-- 可疑"
    print(f"{i+1:3d} {tmpl[i]:+7.2f} {med:+7.2f} {p10:+7.2f} {p90:+7.2f} "
          f"{spread:7.2f} {frac*100:7.0f}% {s:5.2f}{mark}")

# coarse trajectory
print("\n--- F0 trajectory (50 ms frames, Hz; '.'=unvoiced) ---")
win = int(0.05 * sr)
row = []
for k in range(0, len(y) - win, win):
    seg = y[k:k + win]
    mm = (xs >= k / sr) & (xs < (k + win) / sr)
    v = f0[mm]
    v = v[v > 0]
    row.append(f"{np.median(v):.0f}" if len(v) >= 2 else ".")
print(" ".join(row))
