#!/usr/bin/env python3
"""Determinism check before trusting any of the robustness numbers.

Two scripts measured r for the SAME clean file and got 0.948 and 0.911. Pearson is
invariant to shifting, so those runs cannot share the same contour -- the alignment must
be producing different mora boundaries between runs. That would mean the metric is partly
noise, which invalidates any delta smaller than its run-to-run spread.

Measure the same file 3 times in-process and report the spread.
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from align_phones import align  # noqa: E402

UTT = "VOICEACTRESS100_003"
TEXT = jp.transcripts()[UTT]
CKPT = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
TMP = "/tmp/deg"
tmpl = np.load(os.path.join(AC, "dataset", "jvs_sentence_std_100.npz"),
               allow_pickle=True)[UTT]


def one(path):
    prep = jp.prepare_learner_audio(path)
    spans, score = align(prep, TEXT, CKPT)
    g = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                        if s["start"] is not None])
    v = jp.mora_f0_st(prep, g)
    a = v - np.nanmean(v)
    ok = np.isfinite(a) & np.isfinite(tmpl)
    r = float(np.corrcoef(a[ok], tmpl[ok])[0, 1]) if ok.sum() > 5 else float("nan")
    return r, score, v, np.array([(x[-1][1] - x[0][0]) * 1000 for x in g])


for name in ("clean.wav", "hp180.wav"):
    p = os.path.join(TMP, name)
    if not os.path.exists(p):
        continue
    print("=" * 60)
    print(name)
    rs, ss, vs, ds = [], [], [], []
    for k in range(3):
        r, sc, v, d = one(p)
        rs.append(r); ss.append(score := sc); vs.append(v); ds.append(d)
        print(f"  run {k+1}: r={r:+.4f}  ctc={sc:7.2f}  morae={len(v)}  "
              f"mean_mora={d.mean():.1f}ms")
    print(f"  r spread = {max(rs) - min(rs):.4f}   ctc spread = {max(ss)-min(ss):.3f}")
    if len(vs) == 3 and all(len(x) == len(vs[0]) for x in vs):
        d01 = np.abs(vs[0] - vs[1])
        fin = np.isfinite(d01)
        print(f"  per-mora |Δ| run1 vs run2: mean {np.mean(d01[fin]):.3f}  "
              f"max {np.max(d01[fin]):.3f}")
    if len(ds) == 3 and all(len(x) == len(ds[0]) for x in ds):
        dd = np.abs(ds[0] - ds[1])
        print(f"  mora-duration |Δ| run1 vs run2: mean {dd.mean():.1f}ms  max {dd.max():.1f}ms")
