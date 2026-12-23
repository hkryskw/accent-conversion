#!/usr/bin/env python3
"""Full-correction PSOLA versions for the short recordings (rec15-17 + s01)."""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, AC)
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
import evaluate_repair as E  # noqa: E402
from accent_api import repair_file  # noqa: E402

# rec15-17 through the public API (style matching on, full correction)
for name, text in [("rec15", "見て見てあのさあこの飼い主は"),
                   ("rec16", "見て見て、あのさ、この飼い主は"),
                   ("rec17", "心からの自信が満ちた")]:
    wav = os.path.join(AC, "samples", name, f"{name}.wav")
    out = os.path.join(AC, "samples", name, f"{name}_psola_full.wav")
    info = repair_file(wav, text, out, engine="psola", strength=1.0,
                       max_shift_st=8.0)
    print(f"{name} FULL internal r {info['r_before']:+.3f} -> {info['r_after']:+.3f}",
          flush=True)

# s01 full correction toward the native median (template)
TEXTS = json.load(open(os.path.join(AC, "my_shadowing_16k/transcripts.json"),
                       encoding="utf-8"))
wav = os.path.join(AC, "my_shadowing_16k/s01.wav")
text = TEXTS["s01.wav"]
nd = E.native_distribution("VOICEACTRESS100_001")
out = os.path.join(AC, "samples/s01_variants/psola_full.wav")
info = SR.repair(wav, None, out, engine="psola", mode="offset",
                 text_parts=[text], strength=1.0, max_shift_st=8.0,
                 target_override=E.centre(nd["median"]))
prep = jp.prepare_learner_audio(wav)
spans, _ = SR.align(prep, text, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
st = E.robust_contour(out, groups)
r = E.pearson(E.centre(st), E.centre(nd["median"]))
pct = float(np.mean(np.asarray(nd["r"]) < r) * 100)
print(f"s01 FULL internal r {info['r_before']:+.3f} -> {info['r_after']:+.3f} | "
      f"harvest r {r:+.3f} percentile {pct:.1f}%", flush=True)
print("DONE")
