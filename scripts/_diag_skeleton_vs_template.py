#!/usr/bin/env python3
"""Why does the AP skeleton correlate only ~0.44 with native templates?

Print template and skeleton side by side (both centred) for a few sentences, so the mismatch
is visible rather than inferred: is the skeleton inverted, offset, too coarse, or missing the
AP-reset sawtooth that real speech has?
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from ap_skeleton import ap_skeleton, ap_words, mora_kana  # noqa: E402
import jvs_prosody as jp  # noqa: E402

DS = os.path.join(AC, "dataset")
tdb = np.load(os.path.join(DS, "jvs_sentence_std_100.npz"), allow_pickle=True)
tr = jp.transcripts()
DOWN, DECL, CATA = 2.5, 0.16, 0.0

for u in ("VOICEACTRESS100_001", "VOICEACTRESS100_003", "VOICEACTRESS100_006"):
    text = tr[u]
    kana = mora_kana(text)
    sk = ap_skeleton(text, down_step=DOWN, decl_per_mora=DECL, catathesis=CATA)
    t = tdb[u]
    if len(sk) != len(t):
        print(f"{u}: length mismatch {len(sk)} vs {len(t)}")
        continue
    sk_c = sk - np.nanmean(sk)
    t_c = t - np.nanmean(t)
    ok = np.isfinite(t_c)
    r = float(np.corrcoef(sk_c[ok], t_c[ok])[0, 1])
    aps = ap_words(text)
    bounds, c = [], 0
    for a in aps:
        c += sum(len(m) for _, m, _ in a)
        bounds.append(c)
    print("=" * 96)
    print(f"{u}  {len(t)} morae  r={r:+.3f}")
    print(f"  AP ends at morae: {bounds}")
    print(f"  {'#':>3} {'mora':6} {'template':>9} {'skeleton':>9}")
    for i in range(len(t)):
        mark = " |" if (i + 1) in bounds else ""
        print(f"  {i+1:3d} {kana[i]:6} {t_c[i]:+9.2f} {sk_c[i]:+9.2f}{mark}")
