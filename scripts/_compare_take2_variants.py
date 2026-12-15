#!/usr/bin/env python3
"""Compare the three repair variants on take2: level, graininess, and the sokuon closure."""
import sys

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, "/mnt/d/自研模型/accent-conversion/scripts")

TARGET = 10 ** (-1.0 / 20)
FILES = (("before", "samples/colleague2/take2.wav"),
         ("fixed2", "samples/colleague2/take2_fixed2.wav"),
         ("fixed3", "samples/colleague2/take2_fixed3.wav"))

print(f"  {'version':8} {'p5 floor':>10} {'flatness':>10} {'HF>4k':>8}")
for tag, p in FILES:
    y, sr = sf.read(p, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y * (TARGET / np.abs(y).max())
    hop = int(sr * 0.01)
    n = len(y) // hop
    db = 20 * np.log10(np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-12)
    S = np.abs(librosa.stft(y.astype("float32"), n_fft=2048, hop_length=512))
    flat = float(np.mean(librosa.feature.spectral_flatness(S=S)))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    hf = float((S[freqs > 4000] ** 2).sum() / ((S ** 2).sum() + 1e-30))
    print(f"  {tag:8} {np.percentile(db,5):9.1f}dB {flat:10.5f} {hf*100:7.2f}%")
