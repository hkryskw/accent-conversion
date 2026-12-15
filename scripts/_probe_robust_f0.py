#!/usr/bin/env python3
"""Robust per-mora F0: reject octave/harmonic outliers before taking the median.

Diagnosis that forced this: in the 003 standard take, parselmouth reported frames at 528 Hz
and 490 Hz for a speaker whose true range is ~86-163 Hz. Morae 5-6 showed a 6.5-7.2 st
within-mora spread, i.e. the tracker was hopping octaves, and the median got dragged around.
That produced a fake 6 st dip on タ/ゲ and a meaningless r.

Fix: per mora, take the frame semitone values, iterate "drop values >tol from the running
median, recompute". Octave errors are large and sparse, so this removes them while leaving
a genuine fall (which is a shift of ALL frames in a mora, not a scatter within it).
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


def robust(wav, groups, floor=60.0, ceiling=350.0, tol=5.0, iters=3):
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    pit = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=floor, pitch_ceiling=ceiling, time_step=0.005)
    xs, f0 = pit.xs(), pit.selected_array["frequency"]
    out, rejected = [], []
    for g in groups:
        a, b = g[0][0], g[-1][1]
        m = (xs >= a) & (xs < b) & (f0 > 0)
        v = f0[m]
        if len(v) < 2:
            out.append(np.nan); rejected.append((0, 0)); continue
        st = 12 * np.log2(v / 100.0)
        med = float(np.median(st))
        keep = np.ones(len(st), dtype=bool)
        for _ in range(iters):
            keep = np.abs(st - med) <= tol
            if keep.sum() < 2:
                break
            med = float(np.median(st[keep]))
        out.append(med)
        rejected.append((int((~keep).sum()), len(st)))
    return np.array(out), rejected


for tag in ("standard", "flat"):
    src = os.path.join(D, f"VOICEACTRESS100_003_{tag}.wav")
    p = jp.prepare_learner_audio(src)
    spans, score = align(p, TEXT, CKPT)
    g = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                        if s["start"] is not None])
    v_old = jp.mora_f0_st(p, g)
    v_new, rej = robust(p, g)
    print("=" * 78)
    print(f"{tag}  morae={len(g)}  score={score:.1f}")
    for name, v in (("old", v_old), ("robust", v_new)):
        a = v - np.nanmean(v)
        ok = np.isfinite(a) & np.isfinite(tmpl)
        r = float(np.corrcoef(a[ok], tmpl[ok])[0, 1])
        d = np.diff(a)
        fin = np.where(np.isfinite(d))[0]
        falls = [int(i) + 1 for i in fin if d[i] <= -4.0]
        print(f"  {name:7} r={r:+.3f}  falls={falls}")
    print(f"\n  {'#':>3} {'tmpl':>7} {'old':>7} {'robust':>7} {'rejected':>9}")
    for i in range(min(len(tmpl), len(v_new))):
        nrej, ntot = rej[i]
        mark = "  <-- 剔除了异常帧" if nrej > 0 else ""
        print(f"  {i+1:3d} {tmpl[i]:+7.2f} {v_old[i]:+7.2f} {v_new[i]:+7.2f} "
              f"{nrej:4d}/{ntot:<4d}{mark}")
