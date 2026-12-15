#!/usr/bin/env python3
"""long13: WORLD+buffer vs BigVGAN+buffer vs original — buzz/stutter indicators."""
import os

import librosa
import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
FILES = [("original", "samples/long1/long13.wav"),
         ("WORLD buffered", "samples/long1/long13_world_buffered.wav"),
         ("BigVGAN buffered", "samples/long1/long13_bigvgan.wav"),
         ("WORLD v6 old", "samples/long1/long13_v6.wav")]
y0, sr = sf.read(os.path.join(AC, FILES[0][1]), dtype="float64")
if y0.ndim > 1:
    y0 = y0.mean(axis=1)
print(f"  {'variant':16} {'RMS':>8} {'peak':>7} {'flat':>8} {'HF>8k':>7} {'crest>4':>8} "
      f"{'same':>6}")
for tag, rel in FILES:
    y, _ = sf.read(os.path.join(AC, rel), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    n = min(len(y), len(y0))
    S = np.abs(librosa.stft(y[:n].astype("float32"), n_fft=1024, hop_length=256))
    f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    tot = (S ** 2).sum() + 1e-30
    hf8 = (S[f > 8000] ** 2).sum() / tot
    flat = float(np.mean(librosa.feature.spectral_flatness(S=S)))
    hop = int(sr * 0.01)
    nfr = n // hop
    fr = y[:nfr * hop].reshape(nfr, hop)
    peak = np.abs(fr).max(axis=1)
    rms = np.sqrt((fr ** 2).mean(axis=1))
    crest = peak / (rms + 1e-12)
    loud = rms > np.median(rms)
    same = float(np.mean(np.abs(y[:n] - y0[:n]) < 1e-7))
    print(f"  {tag:16} {20*np.log10(np.sqrt((y[:n]**2).mean())+1e-12):8.1f} "
          f"{np.abs(y[:n]).max():7.4f} {flat:8.5f} {hf8*100:6.2f}% "
          f"{int((crest[loud] > 4).sum()):8d} {same*100:5.1f}%")
