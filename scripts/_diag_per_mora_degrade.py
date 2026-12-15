#!/usr/bin/env python3
"""Localise the r collapse: compare PER-MORA F0 between clean and degraded.

The global median F0 is unchanged (154-160 Hz) under high-pass 180 and band-limit, so the
loss is not an octave error. Either specific morae go wrong, or the mora boundaries move.
Print per-mora measured Hz for clean vs each degraded condition, plus the mora duration,
so a boundary shift is distinguishable from a pitch error.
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


def contour(path):
    prep = jp.prepare_learner_audio(path)
    spans, score = align(prep, TEXT, CKPT)
    g = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                        if s["start"] is not None])
    v = jp.mora_f0_st(prep, g)
    durs = [(x[-1][1] - x[0][0]) * 1000 for x in g]
    return v, np.array(durs), score


cases = [("clean", os.path.join(TMP, "clean.wav")),
         ("hp180", os.path.join(TMP, "hp180.wav")),
         ("bandlimit", os.path.join(TMP, "tel.wav")),
         ("reverb", os.path.join(TMP, "reverb.wav"))]

out = {}
for name, p in cases:
    if not os.path.exists(p):
        continue
    v, d, sc = contour(p)
    out[name] = (v, d, sc)
    a = v - np.nanmean(v)
    ok = np.isfinite(a) & np.isfinite(tmpl)
    r = float(np.corrcoef(a[ok], tmpl[ok])[0, 1]) if len(v) == len(tmpl) and ok.sum() > 5 else float("nan")
    print(f"{name:10} n={len(v)} ctc={sc:7.1f} r={r:+.3f}  "
          f"mean_mora={np.mean(d):.0f}ms")

base = out.get("clean")
print(f"\n{'#':>3} {'tmpl':>7} " + " ".join(f"{k:>10}" for k in out))
for i in range(len(tmpl)):
    row = f"{i+1:3d} {tmpl[i]:+7.2f} "
    for k, (v, d, sc) in out.items():
        row += f"{v[i]:+10.2f} " if i < len(v) else f"{'--':>10} "
    print(row)

print(f"\n{'#':>3} {'dur':>7} " + " ".join(f"{k:>10}" for k in out))
for i in range(len(tmpl)):
    row = f"{i+1:3d} {'':>7} "
    for k, (v, d, sc) in out.items():
        row += f"{d[i]:10.0f} " if i < len(d) else f"{'--':>10} "
    print(row)

if base is not None and "hp180" in out:
    v0, d0, _ = base
    v1, d1, _ = out["hp180"]
    st0 = 12 * np.log2(np.clip(v0, 1e-6, None) / 100.0)
    st1 = 12 * np.log2(np.clip(v1, 1e-6, None) / 100.0)
    diff = st1 - st0
    fin = np.isfinite(diff)
    print(f"\nclean vs hp180 逐拍差（半音）："
          f"mean|Δ|={np.mean(np.abs(diff[fin])):.2f}  max|Δ|={np.max(np.abs(diff[fin])):.2f}")
    big = [i + 1 for i in np.where(np.abs(diff) > 3)[0]]
    print(f"  偏差 >3 半音的拍：{big}")
    print(f"  拍长变化 mean|Δ|={np.mean(np.abs(d1-d0)):.0f}ms")
