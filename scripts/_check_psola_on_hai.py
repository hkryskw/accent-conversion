import json
import os
import sys

import numpy as np

base = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(base, "scripts"))
import jvs_prosody as jp
import sentence_repair as SR
import evaluate_repair as E

TEXT = json.load(open(os.path.join(base, "my_shadowing_16k/transcripts.json"),
                      encoding="utf-8"))["s01.wav"]
prep = jp.prepare_learner_audio(os.path.join(base, "my_shadowing_16k/s01.wav"))
spans, _ = SR.align(prep, TEXT, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])

orig = E.centre(E.robust_contour(os.path.join(base, "my_shadowing_16k/s01.wav"),
                                 groups))
psola = E.centre(E.robust_contour(os.path.join(base, "samples/s01_variants",
                                              "psola_current.wav"), groups))
print("mora phones  original  psola_current  shift")
for i in range(32, 41):
    g = groups[i]
    phones = "".join(p for _, _, p in g)
    print(f"{i:2d}  {phones:5}  {orig[i]:+7.2f}  {psola[i]:+10.2f}  "
          f"{psola[i]-orig[i]:+6.2f}")
