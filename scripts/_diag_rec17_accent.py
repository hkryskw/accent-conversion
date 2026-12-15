#!/usr/bin/env python3
"""Where did rec17's READING deviate? Standard accent vs observed contour, mora by mora."""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from accent_nucleus import words  # noqa: E402

TEXT = "心からの自信が満ちた"
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/rec17/rec17.wav"))
spans, _ = SR.align(prep, TEXT, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
st = jp.mora_f0_st(prep, groups)

ws = words(TEXT)
print(f"{'word':10} {'read':12} {'morae':>5} {'acc':>3} kind")
std = []
for w in ws:
    print(f"  {w['surface']:8} {w['read']:10} {w['mora_n']:5} {str(w['acc']):>3} {w['kind_ja']}")
    if w.get("pattern"):
        std.extend(w["pattern"])

print(f"\nmorae {len(groups)}, standard H/L pattern {len(std)}")
print(f"  {'i':>2} {'phone':8} {'std':>3} {'st':>7}")
for i, g in enumerate(groups):
    ph = "+".join(p for (_, _, p) in g)
    s = std[i] if i < len(std) else "?"
    if i < len(st):
        print(f"  {i:2d} {ph:8} {s:>3} {st[i]:+7.2f}")

# where is a fall observed / expected
print("\nadjacent deltas (st):")
d = np.diff(st)
for i in range(1, len(st)):
    flag = ""
    if np.isfinite(d[i-1]) and d[i-1] <= -1.4:
        flag = "  <- drop"
    print(f"  {i-1:2d}->{i:2d}  {d[i-1]:+6.2f}{flag}")
