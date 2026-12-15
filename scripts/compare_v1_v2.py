#!/usr/bin/env python3
"""Compare the v1 (conv) and v2 (transformer + F0) model outputs on the same sentence."""
import os
import sys

import numpy as np
import parselmouth
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
FILES = [
    ("original s10", os.path.join(AC, "my_shadowing_16k", "s10.wav")),
    ("v1 conv  bypass", os.path.join(AC, "baseline_outputs", "resynth_check", "s10_bypass.wav")),
    ("v2+F0   bypass", os.path.join(AC, "baseline_outputs", "p4v2_synth", "s10_bypass.wav")),
    ("v2+F0   pred", os.path.join(AC, "baseline_outputs", "p4v2_synth", "s10_pred.wav")),
    ("real mel (ceiling)", os.path.join(AC, "baseline_outputs", "resynth_check", "s10_realmel.wav")),
]


def analyse(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    p = parselmouth.Sound(y.astype("float64"),
                          sampling_frequency=sr).to_pitch(pitch_floor=60,
                                                          pitch_ceiling=500, time_step=0.01)
    f = p.selected_array["frequency"]
    v = f[f > 0]
    hop = int(0.02 * sr)
    e = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2) + 1e-12)
                  for i in range(0, len(y) - hop, hop)])
    quiet, speech = np.percentile(e, 20), np.percentile(e, 80)
    crest = 20 * np.log10(float(np.abs(y).max()) / (float(np.sqrt((y ** 2).mean())) + 1e-12))
    return (float(np.median(v)) if v.size else 0.0,
            20 * np.log10((speech + 1e-12) / (quiet + 1e-12)), crest)


print(f"{'file':22} {'median F0':>10} {'noise':>8} {'crest':>7}")
for name, p in FILES:
    if not os.path.exists(p):
        print(f"{name:22} (missing)")
        continue
    f0, snr, crest = analyse(p)
    print(f"{name:22} {f0:10.1f} {snr:6.1f} dB {crest:6.1f} dB")
print("\nreference: speech crest is 12-18 dB; the learner's median F0 is 127.6 Hz")
