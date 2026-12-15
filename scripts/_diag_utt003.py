#!/usr/bin/env python3
"""Per-mora contour for the 003 takes, with both CTC aligners, next to the native target.

0.718 with downsteps detected at [4, 7, 11, 20] while the standard has a single downstep at
8 -- that pattern is either a genuinely wobbly reading or a shaky alignment. Decide by
looking at the numbers, and by checking whether the two aligners agree.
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
D = os.path.join(AC, "samples")
CKPTS = {
    "adapted": os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt"),
    "generic": os.path.join(AC, "dataset", "ctc", "ctc_model_aug.pt"),
}

db = np.load(os.path.join(AC, "dataset", "jvs_sentence_std.npz"), allow_pickle=True)
tmpl = db[UTT]


def contour(p, text, ckpt):
    spans, score = align(p, text, ckpt)
    triples = [(s["start"], s["end"], s["phone"]) for s in spans if s["start"] is not None]
    g = jp.group_morae(triples)
    v = jp.mora_f0_st(p, g)
    durs = [round((x[-1][1] - x[0][0]) * 1000) for x in g]
    return v, score, durs


print(f"{UTT}: {TEXT}\n{len(tmpl)} morae\n")
res = {}
for tag in ("standard", "flat"):
    src = os.path.join(D, f"VOICEACTRESS100_003_{tag}.wav")
    p = jp.prepare_learner_audio(src)
    for cname, ck in CKPTS.items():
        v, score, durs = contour(p, TEXT, ck)
        a = v - np.nanmean(v) if len(v) else v
        ok = np.isfinite(a) & np.isfinite(tmpl) if len(a) == len(tmpl) else None
        r = float(np.corrcoef(a[ok], tmpl[ok])[0, 1]) if ok is not None and ok.sum() > 5 else float("nan")
        res[(tag, cname)] = (a, score, durs)
        print(f"{tag:9} {cname:8} n={len(v):3d} score={score:8.1f} r={r:+.3f}")

print(f"\n{'#':>3} {'tmpl':>7} " + " ".join(f"{t[:4]}_{c[:4]:>4}" for t in ("standard", "flat") for c in ("adapted", "generic")))
for i in range(len(tmpl)):
    line = f"{i+1:3d} {tmpl[i]:+7.2f} "
    for t in ("standard", "flat"):
        for c in ("adapted", "generic"):
            v = res[(t, c)][0]
            line += f"{v[i]:+10.2f} " if i < len(v) else f"{'--':>10} "
    print(line)

print("\n--- mora durations (ms) by aligner, standard take ---")
for c in ("adapted", "generic"):
    print(f"  {c:8} {res[('standard', c)][2]}")

print("\n--- falls <= -4 st ---")
for k, (a, score, durs) in res.items():
    d = np.diff(a)
    fin = np.where(np.isfinite(d))[0]
    falls = [int(i) + 1 for i in fin if d[i] <= -4.0]
    print(f"  {k[0]:9} {k[1]:8} falls={falls}")
dt = np.diff(tmpl)
print(f"  template falls={[i+1 for i, x in enumerate(dt) if x <= -4.0]}")
