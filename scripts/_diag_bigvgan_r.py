#!/usr/bin/env python3
"""Pipeline-style r for the BigVGAN outputs, plus a look at their F0 tracks."""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402
from seq_contour_predictor import predict_sentence_contour  # noqa: E402

parts = [ln.strip() for ln in open(os.path.join(AC, "samples/long1/ref.txt"),
                                   encoding="utf-8") if ln.strip()]
full = "".join(parts)
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/long1/long13.wav"))
spans, _ = SR.align(prep, full, SR.CKPT)
groups = jp.group_morae([(s["start"], s["end"], s["phone"]) for s in spans
                         if s["start"] is not None])
tgt = np.concatenate([predict_sentence_contour(t) for t in parts])
tgt = tgt - np.nanmedian(tgt)

files = [
    ("original", "samples/long1/long13.wav"),
    ("world v6", "samples/long1/long13_v6.wav"),
    ("bigvgan (from world v6)", "samples/long1/long13_v6_bigvgan.wav"),
    ("bigvgan (repair engine)", "samples/long1/long13_bigvgan.wav"),
]
for tag, rel in files:
    p = jp.prepare_learner_audio(os.path.join(AC, rel))
    v = jp.mora_f0_st(p, groups)
    ok = np.isfinite(v)
    r = float(np.corrcoef(v[ok] - np.nanmean(v[ok]), tgt[ok])[0, 1])
    print(f"  {tag:26} r {r:+.3f}   voiced {int(ok.sum())}/{len(v)}   "
          f"median F0(Hz) {100*2**(np.nanmedian(v)/12):.1f}")
