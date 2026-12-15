#!/usr/bin/env python3
"""Check the silent segments of rec17: is BigVGAN leaving a noise floor there?"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

TEXT = "心からの自信が満ちた"
prep = jp.prepare_learner_audio(os.path.join(AC, "samples/rec17/rec17.wav"))
spans, _ = SR.align(prep, TEXT, SR.CKPT)
sils = [(s["start"], s["end"]) for s in spans if s["phone"] == "sil" and s["start"] is not None]
print("silences:", [(round(a, 2), round(b, 2)) for a, b in sils])

FILES = [("original", "samples/rec17/rec17.wav"),
         ("bigvgan low", "samples/rec17/rec17_fixed_low.wav"),
         ("world low", "samples/rec17/rec17_fixed_world.wav"),
         ("psola low", "samples/rec17/rec17_fixed_psola.wav")]
for tag, rel in FILES:
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    vals = []
    for a, b in sils:
        seg = y[int(a * sr):int(b * sr)]
        if len(seg):
            vals.append(20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-12))
    print(f"  {tag:13} silence RMS dBFS: {['%.1f' % v for v in vals]}")
