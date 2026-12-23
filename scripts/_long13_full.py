#!/usr/bin/env python3
"""Full-correction long13 variants: strength=1.0, cap=8 st (follow target as far as possible)."""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
import evaluate_repair as E  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

BASE = os.path.join(AC, "samples/long1")
WAV = os.path.join(BASE, "long13.wav")
parts = [ln.strip() for ln in open(os.path.join(BASE, "ref.txt"), encoding="utf-8")
         if ln.strip()]

for engine in ("psola", "world"):
    out = os.path.join(BASE, f"long13_{engine}_full.wav")
    info = SR.repair(WAV, None, out, engine=engine, mode="offset",
                     text_parts=parts, strength=1.0, max_shift_st=8.0)
    print(f"{engine} FULL internal r: {info['r_before']:+.3f} -> "
          f"{info['r_after']:+.3f}", flush=True)

prep = jp.prepare_learner_audio(WAV)
spans, _ = SR.align(prep, "".join(parts), SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
tmpl = np.concatenate([predict_sentence_contour(p) for p in parts])
tmpl = tmpl - np.nanmedian(tmpl)

print("\nharvest metric (r vs target / rmse / span):")
for name, p in [("original", WAV),
                ("psola_full", os.path.join(BASE, "long13_psola_full.wav")),
                ("world_full", os.path.join(BASE, "long13_world_full.wav"))]:
    st = E.centre(E.robust_contour(p, groups))
    print(f"  {name:12} r {E.pearson(st, tmpl):+.3f}  rmse {E.rmse(st, tmpl):5.2f} "
          f"span {E.span(st):5.2f}")
print("DONE")
