#!/usr/bin/env python3
"""Can the 橋 / 箸 pitch-accent pair be separated from F0 alone?

Standard Tokyo accent: 橋 = LH (low-high), 箸 = HL (high-low).
We measure the median F0 of each mora and look at the direction.
"""
import os
import sys

import numpy as np
import parselmouth
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import align  # noqa: E402

CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
CASES = [("橋.wav", "はし"), ("箸.wav", "はし")]


def f0_track(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=70, pitch_ceiling=350, time_step=0.005)
    return p.xs(), p.selected_array["frequency"], sr


print(f"{'file':10} {'mora1 F0':>9} {'mora2 F0':>9} {'diff (st)':>10} {'shape':>8}")
rows = []
for name, text in CASES:
    p = os.path.join(AC, "test_inbox", name)
    if not os.path.exists(p):
        print(f"{name}: missing")
        continue
    spans, _ = align(p, text, CTC)
    xs, f0, sr = f0_track(p)
    morae = []
    for s in spans:
        if s["start"] is None or s["phone"] in ("sil", "pau"):
            continue
        m = (xs >= s["start"]) & (xs < s["end"]) & (f0 > 0)
        morae.append((s["phone"], s["start"], s["end"],
                      float(np.median(f0[m])) if m.sum() >= 2 else np.nan))
    # group phones into morae: consonant+vowel pairs
    groups, cur = [], []
    for ph, a, b, hz in morae:
        cur.append((ph, a, b, hz))
        if ph in ("a", "i", "u", "e", "o", "N", "cl"):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    if len(groups) < 2:
        print(f"{name}: only {len(groups)} mora found")
        continue
    h1 = float(np.nanmedian([g[3] for g in groups[0]]))
    h2 = float(np.nanmedian([g[3] for g in groups[1]]))
    st = 12 * np.log2(h2 / h1)
    shape = "LH (橋)" if st > 0 else "HL (箸)"
    rows.append((name, h1, h2, st))
    print(f"{name:10} {h1:9.1f} {h2:9.1f} {st:+10.2f} {shape:>8}")

if len(rows) == 2:
    sep = abs(rows[0][3] - rows[1][3])
    print(f"\nseparation between the two readings: {sep:.2f} semitones")
    print("verdict:", "SEPARABLE" if sep > 1.5 else "TOO CLOSE")
