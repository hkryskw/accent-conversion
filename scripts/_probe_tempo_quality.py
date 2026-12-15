#!/usr/bin/env python3
"""Find rubberband settings that keep F0 AND formants stable across 0.5x..2x.

The first self-test showed +2.9 semitones at rate 2.0. That is the classic symptom of
tempo stretching WITHOUT formant preservation: the spectral envelope slides, and both
the perceived timbre and (indirectly) the F0 estimate move.
"""
import os
import subprocess

import numpy as np
import soundfile as sf

SRC = "/mnt/d/自研模型/test-audio/前に進んでください.wav"
OUT = "/tmp/_tempo_probe.wav"

VARIANTS = {
    "plain":      "rubberband=tempo={r}:pitch=1.0:pitchq=quality",
    "formant":    "rubberband=tempo={r}:pitch=1.0:pitchq=quality:formant=preserved",
    "formant_hi": ("rubberband=tempo={r}:pitch=1.0:pitchq=quality:formant=preserved:"
                   "transients=mixed:window=short"),
}


def median_f0(path):
    import parselmouth
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    p = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr).to_pitch(
        pitch_floor=70, pitch_ceiling=400, time_step=0.005)
    f = p.selected_array["frequency"]
    f = f[f > 0]
    return float(np.median(f)) if len(f) else float("nan")


def run(filter_str):
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", SRC,
                        "-filter:a", filter_str, "-ac", "1", OUT],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return OUT


d0 = float(sf.info(SRC).duration)
f0_0 = median_f0(SRC)
print(f"source dur={d0:.3f}s  median_F0={f0_0:.2f} Hz\n")

for name, tpl in VARIANTS.items():
    print(f"--- {name}: {tpl}")
    print(f"  {'rate':>5} {'ratio':>7} {'f0':>8} {'Δst':>8}")
    for rate in (0.5, 0.7, 1.0, 1.4, 2.0):
        p = run(tpl.format(r=rate))
        if p is None:
            print(f"  {rate:5.2f}  ffmpeg failed")
            continue
        d1 = float(sf.info(p).duration)
        f0_1 = median_f0(p)
        st = 12 * np.log2(f0_1 / f0_0) if f0_1 > 0 else float("nan")
        flag = "  <-- drift" if abs(st) > 1.0 else ""
        print(f"  {rate:5.2f} {d1/d0:7.3f} {f0_1:8.2f} {st:+8.3f}{flag}")
    print()

if os.path.exists(OUT):
    os.remove(OUT)
