#!/usr/bin/env python3
"""Is the synthesised audio actually speech, or just a noise floor?

Compares level, spectral flatness and low/high energy balance between the learner's
original recording and the synthesised samples.
"""
import os

import numpy as np
import soundfile as sf


def stats(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    rms = float(np.sqrt(np.mean(y.astype("float64") ** 2)) + 1e-12)
    peak = float(np.abs(y).max())
    # spectral flatness: ~0 for tonal/speech, ~1 for white noise
    n = 1024
    frames = [y[i:i + n] for i in range(0, max(1, len(y) - n), n)]
    flats = []
    for f in frames[:200]:
        if len(f) < n:
            continue
        p = np.abs(np.fft.rfft(f * np.hanning(n))) ** 2 + 1e-12
        flats.append(np.exp(np.mean(np.log(p))) / np.mean(p))
    flat = float(np.mean(flats)) if flats else 0.0
    # energy modulation over 50 ms windows: speech is highly modulated
    hop = int(0.05 * sr)
    env = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2) + 1e-12)
                    for i in range(0, len(y) - hop, hop)])
    mod = float(np.std(env) / (np.mean(env) + 1e-12))
    return dict(dur=len(y) / sr, rms_db=20 * np.log10(rms + 1e-12), peak=peak,
                flat=flat, mod=mod)


AC = "/mnt/d/自研模型/accent-conversion"
print(f"{'file':46} {'dur':>6} {'rms dB':>8} {'flat':>6} {'mod':>6}")
paths = [
    os.path.join(AC, "my_shadowing_16k", "s01.wav"),
    os.path.join(AC, "baseline_outputs", "p4_synth", "s01_bypass.wav"),
    os.path.join(AC, "baseline_outputs", "p4_synth", "s01_pred.wav"),
    os.path.join(AC, "baseline_outputs", "vocoder_smoke.wav"),
]
d = os.path.join(AC, "baseline_outputs", "p4v2_synth")
if os.path.isdir(d):
    for f in sorted(os.listdir(d))[:4]:
        paths.append(os.path.join(d, f))

for p in paths:
    if not os.path.exists(p):
        print(f"{os.path.basename(p):46} (missing)")
        continue
    try:
        s = stats(p)
        print(f"{os.path.basename(p):46} {s['dur']:6.2f} {s['rms_db']:8.1f} "
              f"{s['flat']:6.3f} {s['mod']:6.3f}")
    except Exception as e:
        print(os.path.basename(p), "ERR", e)
