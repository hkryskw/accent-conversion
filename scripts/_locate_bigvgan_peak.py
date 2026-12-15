#!/usr/bin/env python3
"""Where is the BigVGAN output peak (0.153) and is it inside an unmatched short island?"""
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
                 ("WORLD", "samples/long1/long13_v6.wav"),
                 ("BigVGAN", "samples/long1/long13_bigvgan.wav")):
    y, _ = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    k = int(np.argmax(np.abs(y)))
    # mask run containing k
    i = k
    while i > 0 and may[i - 1]:
        i -= 1
    j = k
    while j < len(y) - 1 and may[j + 1]:
        j += 1
    print(f"  {tag:8} peak {y[k]:+.4f} at {k/sr:.3f}s  masked={bool(may[k])}  "
          f"mask run {i/sr:.3f}-{j/sr:.3f} ({(j-i)/sr*1000:.0f} ms)")
    print(f"           rms around peak ±50ms: "
          f"{np.sqrt((y[max(0,k-sr//20):k+sr//20]**2).mean()):.4f}")
