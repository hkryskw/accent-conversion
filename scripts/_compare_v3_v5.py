#!/usr/bin/env python3
"""Did the quiet-segment guard fix the 3.65-3.85 s noise? Compare v3 and v5 there."""
import os
import sys

import librosa
import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
T0, T1 = 3.65, 3.85
FILES = (("original", "samples/long1/long13.wav"),
         ("v3 before guard", "samples/long1/long13_v3.wav"),
         ("v5 with guard", "samples/long1/long13_v5.wav"))


def db(x):
    return 20 * np.log10(float(np.sqrt((x ** 2).mean())) + 1e-12)


print(f"  {'version':18} {'RMS dBFS':>9} {'flatness':>10} {'HF>4k':>7}")
for tag, p in FILES:
    y, sr = sf.read(os.path.join(AC, p), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    seg = y[int(T0 * sr):int(T1 * sr)]
    S = np.abs(librosa.stft(seg.astype("float32"), n_fft=1024, hop_length=128))
    flat = float(np.mean(librosa.feature.spectral_flatness(S=S)))
    f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    hf = float((S[f > 4000] ** 2).sum() / ((S ** 2).sum() + 1e-30))
    print(f"  {tag:18} {db(seg):9.1f} {flat:10.5f} {hf*100:6.1f}%")

# also check the guard did not eat normal speech: compare r_after of v3 and v5 and the
# fraction of the file whose waveform is now identical to the source
for tag, p in (("v3", "samples/long1/long13_v3.wav"), ("v5", "samples/long1/long13_v5.wav")):
    y, sr = sf.read(os.path.join(AC, p), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y0, _ = sf.read(os.path.join(AC, "samples/long1/long13.wav"), dtype="float64")
    if y0.ndim > 1:
        y0 = y0.mean(axis=1)
    n = min(len(y), len(y0))
    same = np.mean(np.abs(y[:n] - y0[:n]) < 1e-6) * 100
    print(f"  {tag}: 与原声逐样本相同的时间占比 {same:.1f}%")
