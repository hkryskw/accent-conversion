#!/usr/bin/env python3
"""Where does the +3.4 dB RMS difference of the BigVGAN output come from?"""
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
s0, e0 = spans[0]["start"], spans[-1]["end"]

y0, sr = sf.read(os.path.join(AC, "samples/long1/long13.wav"), dtype="float64")
if y0.ndim > 1:
    y0 = y0.mean(axis=1)
for tag, rel in (("WORLD v6", "samples/long1/long13_v6.wav"),
                 ("BigVGAN", "samples/long1/long13_bigvgan.wav")):
    y, _ = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    n = min(len(y), len(y0))
    # whole-file RMS and speech-only RMS (between first and last non-sil phoneme)
    a, b = int(s0 * sr), int(e0 * sr)
    def db(x):
        return 20 * np.log10(float(np.sqrt((x ** 2).mean())) + 1e-12)
    print(f"  {tag:8} whole {db(y[:n]):7.2f}  speech span {db(y[a:b]):7.2f}  "
          f"peak {np.abs(y).max():.4f}")
    # high-frequency energy ratio (vocoder noise)
    S = np.abs(np.fft.rfft(y[:n][:48000 * 5]))
    f = np.fft.rfftfreq(min(n, 48000 * 5), 1 / sr)
    print(f"           HF>8k share {100*(S[f>8000]**2).sum()/(S**2).sum():.2f}%")
