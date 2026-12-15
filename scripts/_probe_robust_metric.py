#!/usr/bin/env python3
"""Is the metric or the data at fault? Test outlier-robust scoring variants.

Finding: under high-pass / band-limit, ONE mora (37) jumps to +27.7 st while every other
mora moves by ~1.1 st on average. Pearson r over 40 morae collapses 0.948 -> 0.626 from
that single value. So the cross-device fragility is largely a METRIC problem, not a
data problem -- which means it can be fixed cheaply, without denoising.

Variants tested (all on identical contours):
  pearson           current behaviour
  pearson+gate      drop morae outside median +/- K*MAD before correlating
  spearman          rank correlation (outlier-resistant by construction)
  spearman+gate     both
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
    spans, _ = align(prep, TEXT, CKPT)
    g = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                        if s["start"] is not None])
    return jp.mora_f0_st(prep, g)


def gate(st, k=3.0, floor=12.0):
    """Keep morae within max(k*MAD, floor) semitones of the median."""
    med = np.nanmedian(st)
    mad = np.nanmedian(np.abs(st - med)) * 1.4826
    tol = max(k * mad, floor)
    out = st.copy()
    out[np.abs(st - med) > tol] = np.nan
    return out


def pearson(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok]))
    rb = np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


CASES = [("clean", "clean.wav"), ("noise SNR20", "snr20.wav"),
         ("noise SNR10", "snr10.wav"), ("noise SNR5", "snr5.wav"),
         ("hp180", "hp180.wav"), ("bandlimit", "tel.wav"),
         ("reverb", "reverb.wav"), ("AAC32", "aac32.wav"),
         ("clipping", "clip.wav")]

print(f"{'condition':14} {'pearson':>8} {'pear+gate':>10} {'spearman':>9} "
      f"{'spear+gate':>11} {'n_dropped':>10}")
print("-" * 68)
base_tmpl = tmpl - np.nanmedian(tmpl)
for name, fn in CASES:
    p = os.path.join(TMP, fn)
    if not os.path.exists(p):
        print(f"{name:14} (missing)")
        continue
    v = contour(p)
    if len(v) != len(tmpl):
        print(f"{name:14} n={len(v)} != {len(tmpl)}")
        continue
    st = 12 * np.log2(np.clip(v, 1e-6, None) / 100.0)
    st = st - np.nanmedian(st)
    stg = gate(st)
    dropped = int(np.sum(np.isfinite(st) & ~np.isfinite(stg)))
    print(f"{name:14} {pearson(st, base_tmpl):8.3f} {pearson(stg, base_tmpl):10.3f} "
          f"{spearman(st, base_tmpl):9.3f} {spearman(stg, base_tmpl):11.3f} "
          f"{dropped:10d}")
