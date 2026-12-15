#!/usr/bin/env python3
"""Check whether the masked (resynthesised) regions compare in RMS between outputs."""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

parts = [ln.strip() for ln in open(os.path.join(AC, "samples/long1/ref.txt"),
                                   encoding="utf-8") if ln.strip()]
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/long1/long13.wav"))
spans, _ = SR.align(prep, "".join(parts), SR.CKPT)
y0, sr = sf.read(os.path.join(AC, "samples/long1/long13.wav"), dtype="float64")
if y0.ndim > 1:
    y0 = y0.mean(axis=1)
may = SR._span_mask(spans, len(y0), sr, y=y0)
for tag, rel in (("original", "samples/long1/long13.wav"),
                 ("WORLD v6", "samples/long1/long13_v6.wav"),
                 ("BigVGAN", "samples/long1/long13_bigvgan.wav")):
    y, _ = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    n = min(len(y), len(y0))
    m = may[:n]
    r = 20 * np.log10(np.sqrt((y[:n][m] ** 2).mean()) + 1e-12)
    print(f"  {tag:9} masked RMS {r:7.2f} dBFS   (mask {m.mean()*100:.1f}% of file)")
