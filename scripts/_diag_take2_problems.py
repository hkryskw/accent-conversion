#!/usr/bin/env python3
"""Diagnose the two complaints on take2: lost sokuon (促音 ッ) and a louder noise floor.

Both are consistent with one cause -- pitch being imposed where the source is silent:
the geminate closure (cl) gets a tone, so ッ disappears, and WORLD renders noisy/unvoiced
stretches as audible noise that the final level boost then amplifies.

Measure rather than assume:
  * where the cl mora is, and the F0 before/after inside its span
  * the noise floor (5th-percentile frame level) before/after, loudness-matched
  * how many samples of the output are "voiced" inside spans the alignment says are unvoiced
"""
import os
import sys

import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

TEXT = "インターネット"
BEFORE = os.path.join(AC, "samples", "colleague2", "take2.wav")
AFTER = os.path.join(AC, "samples", "colleague2", "take2_fixed.wav")

prep = jp.prepare_learner_audio(BEFORE)
spans, score = SR.align(prep, TEXT, SR.CKPT)
print(f"alignment score {score:.2f}, {len(spans)} phone spans")
print("\n  phone spans (unvoiced set marked):")
UNVOICED = {"k", "t", "p", "s", "sh", "ch", "ts", "h", "f", "cl", "ky", "ty", "py",
            "hy", "b", "d", "g", "z", "v", "j"}
for s in spans:
    ph = s["phone"]
    mark = "SIL" if ph in ("sil", "pau", "sp") else ("unv" if ph in UNVOICED else "   ")
    print(f"    {s['phone']:5} {s['start']:.3f}-{s['end']:.3f}  {mark}")


def f0_track(path, floor=70, ceil=600):
    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    f0, t = pw.harvest(y, sr, f0_floor=floor, f0_ceil=ceil, frame_period=5.0)
    return f0, t, y, sr


cl_spans = [(s["start"], s["end"]) for s in spans if s["phone"] == "cl"]
print(f"\n  cl (促音闭塞) spans: {cl_spans}")
for tag, path in (("before", BEFORE), ("after", AFTER)):
    f0, t, y, sr = f0_track(path)
    for (a, b) in cl_spans:
        m = (t >= a) & (t <= b)
        if m.any():
            seg = f0[m]
            voiced = seg[seg > 0]
            print(f"  {tag:7} cl {a:.3f}-{b:.3f}: frames {m.sum()}, "
                  f"voiced {len(voiced)}, "
                  f"F0 {np.median(voiced):.0f} Hz" if len(voiced) else
                  f"  {tag:7} cl {a:.3f}-{b:.3f}: no voiced frames")

print("\n  noise floor (loudness-matched to -1 dBFS peak):")
TARGET = 10 ** (-1.0 / 20)
for tag, path in (("before", BEFORE), ("after", AFTER)):
    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y * (TARGET / np.abs(y).max())
    hop = int(sr * 0.01)
    n = len(y) // hop
    db = 20 * np.log10(np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-12)
    print(f"    {tag:7} p5 {np.percentile(db,5):7.1f}  median {np.median(db):7.1f}  "
          f"p95 {np.percentile(db,95):7.1f} dBFS")
