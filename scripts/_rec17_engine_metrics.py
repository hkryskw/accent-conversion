#!/usr/bin/env python3
"""Where could rec17's 'electric noise' come from? Compare engines on the same take."""
import os

import librosa
import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
FILES = [("original", "samples/rec17/rec17.wav"),
         ("bigvgan low", "samples/rec17/rec17_fixed_low.wav"),
         ("world low", "samples/rec17/rec17_fixed_world.wav"),
         ("psola low", "samples/rec17/rec17_fixed_psola.wav"),
         ("bigvgan force", "samples/rec17/rec17_fixed.wav")]
y0, sr = sf.read(os.path.join(AC, FILES[0][1]), dtype="float64")
if y0.ndim > 1:
    y0 = y0.mean(axis=1)
print(f"  {'variant':16} {'HF>4k':>7} {'HF>8k':>7} {'flatness':>9} {'peak':>7} "
      f"{'same-as-orig':>12}")
for tag, rel in FILES:
    y, _ = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    n = min(len(y), len(y0))
    S = np.abs(librosa.stft(y[:n].astype("float32"), n_fft=1024, hop_length=256))
    f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    tot = (S ** 2).sum() + 1e-30
    hf4 = (S[f > 4000] ** 2).sum() / tot
    hf8 = (S[f > 8000] ** 2).sum() / tot
    flat = float(np.mean(librosa.feature.spectral_flatness(S=S)))
    same = float(np.mean(np.abs(y[:n] - y0[:n]) < 1e-7)) if n else 0.0
    print(f"  {tag:16} {hf4*100:6.2f}% {hf8*100:6.2f}% {flat:9.5f} "
          f"{np.abs(y).max():7.4f} {same*100:11.1f}%")
