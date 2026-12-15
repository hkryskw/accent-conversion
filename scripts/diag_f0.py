#!/usr/bin/env python3
"""Diagnose jvs001's apparently high F0: print distribution and octave-error share
on the same sentence for jvs001, jvs031 and the learner."""
import numpy as np
import parselmouth
import soundfile as sf

CASES = [
    ("jvs001", "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit/VOICEACTRESS100_006.wav"),
    ("jvs031", "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs031/parallel100/wav24kHz16bit/VOICEACTRESS100_006.wav"),
    ("user s06", "/mnt/d/自研模型/accent-conversion/my_shadowing_16k/s06.wav"),
]


def describe(path, floor, ceil):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    snd = parselmouth.Sound(y, sampling_frequency=sr)
    p = snd.to_pitch(pitch_floor=floor, pitch_ceiling=ceil, time_step=0.01)
    f0 = p.selected_array["frequency"]
    v = f0[f0 > 0]
    return (np.percentile(v, [10, 25, 50, 75, 90]), v, f0)


for name, path in CASES:
    pcts, v, f0 = describe(path, 60, 500)
    print(f"\n{name}  n_voiced={v.size}")
    print(f"  p10..p90 = {pcts.round(1)}  mean={v.mean():.1f}")
    for floor, ceil in ((60, 300), (60, 200)):
        p2, v2, _ = describe(path, floor, ceil)
        print(f"  floor={floor} ceil={ceil}: median={p2[2]:.1f} p90={p2[4]:.1f}")

    # octave-error proxy: fraction of frames that jump an octave from a 12-frame median
    med = np.median(v)
    near = np.mean((v > med * 0.9) & (v < med * 1.1))
    print(f"  share within ±10% of median={near:.2f}")
