#!/usr/bin/env python3
"""Fair long13 comparison: regenerate WORLD with CURRENT defaults, compare with PSOLA."""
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

out_world = os.path.join(BASE, "long13_world_current.wav")
info = SR.repair(WAV, None, out_world, engine="world", mode="offset",
                 text_parts=parts, strength=0.6, max_shift_st=2.5)
print("world current internal r:", round(info["r_before"], 3), "->",
      round(info["r_after"], 3))

prep = jp.prepare_learner_audio(WAV)
spans, _ = SR.align(prep, "".join(parts), SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
preds = [predict_sentence_contour(p) for p in parts]
tmpl = np.concatenate(preds)
tmpl = tmpl - np.nanmedian(tmpl)

files = {
    "original": WAV,
    "psola_current": os.path.join(BASE, "long13_psola_api.wav"),
    "world_current": out_world,
}
st = {}
for name, p in files.items():
    st[name] = E.centre(E.robust_contour(p, groups))
print("\nharvest metric (r vs target / rmse / span):")
for name in files:
    r = E.pearson(st[name], tmpl)
    rm = E.rmse(st[name], tmpl)
    print(f"  {name:14} r {r:+.3f}  rmse {rm:5.2f} st  span {E.span(st[name]):5.2f}")

# save contours for the plot
np.savez(os.path.join(BASE, "_long13_diag.npz"),
         t=np.array([np.mean([g[0][0], g[-1][1]]) for g in groups]),
         original=st["original"], target=tmpl,
         psola=st["psola_current"], world=st["world_current"],
         groups_t=[(g[0][0], g[-1][1]) for g in groups])
print("saved _long13_diag.npz")
