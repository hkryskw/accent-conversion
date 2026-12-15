#!/usr/bin/env python3
"""Compare mora timing of the original rec16 vs the native TTS."""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

TEXT = "見て見て、あのさ、この飼い主は"


def morae(path, tag):
    prep = jp.prepare_learner_audio(path)
    spans, score = SR.align(prep, TEXT, SR.CKPT)
    groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                             if s["start"] is not None])
    print(f"\n{tag}: CTC {score:.1f}, {len(groups)} morae, "
          f"total {groups[-1][-1][1] - groups[0][0][0]:.2f}s")
    durs = []
    for i, g in enumerate(groups):
        a, b = g[0][0], g[-1][1]
        ph = "+".join(p for (_, _, p) in g)
        durs.append(b - a)
        print(f"   {i:2d}  {a:5.2f}-{b:5.2f}  {b-a:4.2f}s  {ph}")
    return groups, durs


g_o, d_o = morae(os.path.join(AC, "samples/rec16/rec16.wav"), "original")
g_t, d_t = morae(os.path.join(AC, "samples/rec16/dir3/tts.wav"), "TTS")
print("\nper-mora durations (s):")
print("  orig:", " ".join(f"{x:.2f}" for x in d_o))
print("  tts :", " ".join(f"{x:.2f}" for x in d_t))
