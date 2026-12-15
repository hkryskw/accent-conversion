#!/usr/bin/env python3
"""Is the pitch shifted (the 'smurf' impression) and how loud is the noise floor?"""
import os

import numpy as np
import parselmouth
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
FILES = [
    ("original s10", os.path.join(AC, "my_shadowing_16k", "s10.wav")),
    ("bypass", os.path.join(AC, "baseline_outputs", "resynth_check", "s10_bypass.wav")),
    ("pred", os.path.join(AC, "baseline_outputs", "resynth_check", "s10_pred.wav")),
    ("real-mel (vocoder ceiling)",
     os.path.join(AC, "baseline_outputs", "resynth_check", "s10_realmel.wav")),
    ("seed-vc v1 keep", os.path.join(AC, "test_inbox", "out", "massugu_keep_v1.wav")),
    ("massugu original", os.path.join(AC, "test_inbox", "out", "massugu-test_raw.wav")),
]


def analyse(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    snd = parselmouth.Sound(y.astype("float64"), sampling_frequency=sr)
    p = snd.to_pitch(pitch_floor=60, pitch_ceiling=500, time_step=0.01)
    f = p.selected_array["frequency"]
    v = f[f > 0]
    # noise floor: energy in the quietest 20% of 20 ms frames vs the median speech level
    hop = int(0.02 * sr)
    e = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2) + 1e-12)
                  for i in range(0, len(y) - hop, hop)])
    quiet = np.percentile(e, 20)
    speech = np.percentile(e, 80)
    return dict(median_f0=float(np.median(v)) if v.size else 0.0,
                p10=float(np.percentile(v, 10)) if v.size else 0.0,
                p90=float(np.percentile(v, 90)) if v.size else 0.0,
                snr=20 * np.log10((speech + 1e-12) / (quiet + 1e-12)))


print(f"{'file':30} {'median F0':>10} {'p10':>7} {'p90':>7} {'quiet/speech':>13}")
for name, p in FILES:
    if not os.path.exists(p):
        print(f"{name:30} (missing)")
        continue
    s = analyse(p)
    print(f"{name:30} {s['median_f0']:10.1f} {s['p10']:7.1f} {s['p90']:7.1f} "
          f"{s['snr']:11.1f} dB")
