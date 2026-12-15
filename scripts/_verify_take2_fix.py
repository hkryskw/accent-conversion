#!/usr/bin/env python3
"""Verify the two complaints are fixed: sokuon intact, noise character unchanged."""
import os
import sys

import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402
import sentence_repair as SR  # noqa: E402

TEXT = "インターネット"
FILES = (("before", "samples/colleague2/take2.wav"),
         ("old fix", "samples/colleague2/take2_fixed.wav"),
         ("new fix", "samples/colleague2/take2_fixed2.wav"))

prep = jp.prepare_learner_audio("samples/colleague2/take2.wav")
spans, _ = SR.align(prep, TEXT, SR.CKPT)
cl = [(s["start"], s["end"]) for s in spans if s["phone"] == "cl"]
print(f"cl (促音) span: {cl}")

TARGET = 10 ** (-1.0 / 20)
print(f"\n  {'version':9} {'cl voiced frames':>17} {'cl F0':>7} {'p5 floor':>9} "
      f"{'flatness':>9} {'HF>4k share':>11}")
for tag, path in FILES:
    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y * (TARGET / np.abs(y).max())
    f0, t = pw.harvest(y, sr, f0_floor=70, f0_ceil=600, frame_period=5.0)
    nv, cf0 = 0, float("nan")
    for (a, b) in cl:
        m = (t >= a) & (t <= b)
        seg = f0[m]
        vs = seg[seg > 0]
        nv += len(vs)
        if len(vs):
            cf0 = float(np.median(vs))
    hop = int(sr * 0.01)
    n = len(y) // hop
    db = 20 * np.log10(np.sqrt((y[:n*hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-12)
    # spectral flatness and HF share: proxies for "grainy / hissy" character
    import librosa
    S = np.abs(librosa.stft(y.astype("float32"), n_fft=2048, hop_length=512))
    flat = float(np.mean(librosa.feature.spectral_flatness(S=S)))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    hf = float((S[freqs > 4000] ** 2).sum() / ((S ** 2).sum() + 1e-30))
    print(f"  {tag:9} {nv:17d} {cf0:7.0f} {np.percentile(db,5):8.1f}dB "
          f"{flat:9.5f} {hf*100:10.2f}%")
