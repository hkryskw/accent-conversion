#!/usr/bin/env python3
"""Compare v3 (before level-matching) and v4 (after) in the 3.65-3.85 s window."""
import os
import sys

import librosa
import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))

T0, T1 = 3.65, 3.85
FILES = (("original", "samples/long1/long13.wav"),
         ("v3 (no level match)", "samples/long1/long13_v3.wav"),
         ("v4 (level matched)", "samples/long1/long13_v4.wav"))


def db(x):
    return 20 * np.log10(float(np.sqrt((x ** 2).mean())) + 1e-12)


print(f"  {'version':22} {'RMS dBFS':>9} {'flatness':>10} {'HF>4k':>7} {'speech/noise':>13}")
for tag, p in FILES:
    y, sr = sf.read(os.path.join(AC, p), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    seg = y[int(T0 * sr):int(T1 * sr)]
    S = np.abs(librosa.stft(seg.astype("float32"), n_fft=1024, hop_length=128))
    flat = float(np.mean(librosa.feature.spectral_flatness(S=S)))
    f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    hf = float((S[f > 4000] ** 2).sum() / ((S ** 2).sum() + 1e-30))
    # crude SNR: the vowel is the loudest; the 10th percentile frame is the floor
    hop = int(sr * 0.01)
    n = len(seg) // hop
    fr = 20 * np.log10(np.sqrt((seg[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-12)
    print(f"  {tag:22} {db(seg):9.1f} {flat:10.5f} {hf*100:6.1f}% "
          f"{(np.median(fr) - np.percentile(fr, 10)):12.1f} dB")

print("\n  全曲电平（验证没有整体改变）:")
for tag, p in FILES:
    y, sr = sf.read(os.path.join(AC, p), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    print(f"    {tag:22} RMS {db(y):7.1f} dBFS  peak {np.abs(y).max():.4f}")
