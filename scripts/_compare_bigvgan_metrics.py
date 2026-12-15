#!/usr/bin/env python3
"""WORLD vs BigVGAN output: glitchiness / flatness / peaks, plus where the waveform differs."""
import os
import sys

import librosa
import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
T0, T1 = 3.65, 3.85
FILES = [
    ("original", "samples/long1/long13.wav"),
    ("WORLD v6", "samples/long1/long13_v6.wav"),
    ("BigVGAN", "samples/long1/long13_bigvgan.wav"),
]


def db(x):
    return 20 * np.log10(float(np.sqrt((x ** 2).mean())) + 1e-12)


print(f"  {'version':10} {'dur':>7} {'RMS':>8} {'peak':>7} {'flat_all':>9} {'flat_pause':>10}")
for tag, rel in FILES:
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    seg = y[int(T0 * sr):int(T1 * sr)]
    S = np.abs(librosa.stft(y.astype("float32"), n_fft=1024, hop_length=256))
    Sp = np.abs(librosa.stft(seg.astype("float32"), n_fft=1024, hop_length=256))
    print(f"  {tag:10} {len(y)/sr:7.3f} {db(y):8.1f} {np.abs(y).max():7.4f} "
          f"{float(np.mean(librosa.feature.spectral_flatness(S=S))):9.5f} "
          f"{float(np.mean(librosa.feature.spectral_flatness(S=Sp))):10.5f}")

# a crude "stutter" metric: sudden sample-to-sample energy drops inside voiced runs
for tag, rel in FILES:
    y, sr = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    hop = int(sr * 0.01)
    n = len(y) // hop
    e = np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    d = np.abs(np.diff(20 * np.log10(e + 1e-9)))
    print(f"  {tag:10} 10ms 电平突降 >12dB 次数: {int((d > 12).sum())} / {len(d)}   "
          f">6dB: {int((d > 6).sum())}")
