#!/usr/bin/env python3
"""Per-mora F0 for the user's two takes, judged against VOICEACTRESS100_006.

Purpose: decide whether the standard take's near-miss (r = 0.852) is a genuine property of
the recording or a measurement artifact. The hint claimed the largest fall sits at mora 1,
which would be odd -- check the raw contour, the voiced/unvoiced pattern, and the template
side by side.
"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
from align_phones import align  # noqa: E402

UTT = "VOICEACTRESS100_006"
TEXT = jp.transcripts()[UTT]
D = os.path.join(AC, "samples")

db = np.load(os.path.join(AC, "dataset", "jvs_sentence_std.npz"), allow_pickle=True)
tmpl = db[UTT]
print(f"text: {TEXT}")
print(f"template: {len(tmpl)} morae\n")

rows = {}
for tag in ("standard", "flat"):
    src = os.path.join(D, f"VOICEACTRESS100_003_{tag}.wav")
    p = jp.prepare_learner_audio(src)
    spans, score = align(p, TEXT)
    triples = [(s["start"], s["end"], s["phone"]) for s in spans if s["start"] is not None]
    groups = jp.group_morae(triples)
    v = jp.mora_f0_st(p, groups)
    rows[tag] = (v, groups, score)
    print(f"{tag}: score={score:.1f} morae={len(v)}")

n = len(tmpl)
print(f"\n{'#':>3} {'mora':8} {'template':>9} " + " ".join(f"{t:>9}" for t in rows))
for i in range(n):
    line = f"{i+1:3d} "
    ph = ""
    for tag, (v, g, _) in rows.items():
        if i < len(g):
            ph = "".join(x[2] for x in g[i])
            break
    line += f"{ph:8} {tmpl[i]:+9.2f} "
    for tag, (v, g, _) in rows.items():
        line += f"{v[i]:+9.2f} " if i < len(v) else f"{'--':>9} "
    print(line)

print()
for tag, (v, g, _) in rows.items():
    nn = int(np.sum(~np.isfinite(v)))
    print(f"{tag}: unvoiced morae {nn}/{len(v)}")
    a = v - np.nanmean(v)
    ok = np.isfinite(a) & np.isfinite(tmpl)
    r = float(np.corrcoef(a[ok], tmpl[ok])[0, 1])
    print(f"   r = {r:.3f}")
    d = np.diff(a)
    finite = np.where(np.isfinite(d))[0]
    if len(finite):
        k = int(finite[np.argmin(d[finite])])
        print(f"   largest fall after mora {k+1}: {d[k]:+.2f} st")
        print(f"   falls <= -4 st after morae: {[int(i)+1 for i in finite if d[i] <= -4]}")
    # where does the template put its downsteps?
dt = np.diff(tmpl)
print(f"\ntemplate falls <= -4 st after morae: {[i+1 for i, x in enumerate(dt) if x <= -4]}")
