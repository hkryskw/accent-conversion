#!/usr/bin/env python3
"""Reconcile the two measurement paths for the SAME file.

robustness_sweep gave clean.wav r=0.911 (1 mora gated, then 0.939).
evaluate_gate_impact / judge gave r=0.948 (0 morae gated).
They cannot both be right for the same contour, so dump and compare.
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from align_phones import align  # noqa: E402
from sentence_standard import gate_contour, judge  # noqa: E402

UTT = "VOICEACTRESS100_003"
TEXT = jp.transcripts()[UTT]
CKPT = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
P = os.path.join(AC, "dataset", "robustness", "clean.wav")
tmpl = np.load(os.path.join(AC, "dataset", "jvs_sentence_std_100.npz"),
               allow_pickle=True)[UTT]

prep = jp.prepare_learner_audio(P)
print("prepared:", prep)

# path A: sweep style
spansA, scA = align(prep, TEXT, CKPT)
gA = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spansA
                     if s["start"] is not None])
vA = jp.mora_f0_st(prep, gA)

# path B: contour_from_audio (used by judge callers)
vB, scB = jp.contour_from_audio(prep, TEXT)

print(f"path A: n={len(vA)} ctc={scA:.3f}")
print(f"path B: n={len(vB)} ctc={scB:.3f}")
if len(vA) == len(vB):
    d = np.abs(vA - vB)
    fin = np.isfinite(d)
    print(f"  max|Δ| between paths = {np.nanmax(d):.4f} st  "
          f"(nan-matched: {int(np.sum(np.isnan(vA) == np.isnan(vB)))}/{len(vA)})")

st = 12 * np.log2(np.clip(vB, 1e-6, None) / 100.0)
st = st - np.nanmedian(st)
stg, nout = gate_contour(st)
print(f"\ngate: n_out={nout}  tol=...")
med = np.nanmedian(st)
mad = np.nanmedian(np.abs(st - med)) * 1.4826
print(f"  median={med:+.3f}  MAD={mad:.3f}  3*MAD={3*mad:.3f}  "
      f"tol={max(3*mad, 12.0):.3f}")
dev = np.abs(st - med)
big = np.argsort(-dev)[:5]
print("  top-5 deviations (mora, dev_st, value_st):")
for i in big:
    print(f"    {i+1:3d}  {dev[i]:7.3f}  {st[i]:+8.3f}")

base_t = tmpl - np.nanmedian(tmpl)
ok = np.isfinite(st) & np.isfinite(base_t)
print(f"\nr via each path:")
print(f"  A raw : {np.corrcoef(st[np.isfinite(st) & np.isfinite(tmpl)][:0].tolist() or 1, [1]) if False else np.corrcoef(st[np.isfinite(st)], tmpl[np.isfinite(st)])[0,1]:+.4f}")
print(f"  B raw : {np.corrcoef(st[ok], base_t[ok])[0,1]:+.4f}")
okg = np.isfinite(stg) & np.isfinite(base_t)
print(f"  B gated: {np.corrcoef(stg[okg], base_t[okg])[0,1]:+.4f}")

res = judge(vB, tmpl, [], 0.0)
print(f"  judge() : r={res.get('r'):+.4f} n_out={res.get('n_outliers')} "
      f"delta={res.get('delta_r'):+.4f}")
