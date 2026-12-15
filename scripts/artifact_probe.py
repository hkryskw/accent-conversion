#!/usr/bin/env python3
"""Locate the source of the "mechanical" timbre: which stage introduces it?

Compares five versions of the same sentence with objective proxies for buzziness:
  HNR (harmonic-to-noise ratio, dB)      lower  = buzzier
  spectral flatness                      higher = noisier / more metallic
  pitch jitter (median |d log2 F0|)      higher = rougher
  voiced/unvoiced flip rate              higher = crackly

Stages isolated:
  learner   : the original recording
  v3        : WSOLA stretch + Seed-VC   (neural vocoder only)
  world_rt  : v3 through WORLD and back, F0 untouched   (WORLD cost only)
  v6_a0.7   : v3 + WORLD with blended F0
"""
import glob
import os

import numpy as np
import parselmouth
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion/baseline_outputs"
D16 = "/mnt/d/自研模型/accent-conversion/my_shadowing_16k"

VARIANTS = [
    ("learner ", D16),
    ("v3(VC)  ", os.path.join(AC, "bridge_v3")),
    ("worldRT ", os.path.join(AC, "bridge_world_roundtrip")),
    ("v6 a0.7 ", os.path.join(AC, "bridge_v6_a0.7")),
]


def metrics(path):
    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    # HNR via Praat
    snd = parselmouth.Sound(y, sampling_frequency=sr)
    harm = snd.to_harmonicity(time_step=0.01, minimum_pitch=75.0)
    h = harm.values[0]
    h = h[np.isfinite(h) & (h > -100)]

    # F0 + jitter
    f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=400, frame_period=5.0)
    v = f0 > 0
    lf = np.log2(np.maximum(f0[v], 1e-6))
    jitter = float(np.median(np.abs(np.diff(lf)))) if lf.size > 2 else 0.0
    flips = int(np.sum(np.diff(v.astype(int)) != 0))

    # spectral flatness on voiced-ish frames
    n_fft, hop = 1024, 256
    win = np.hanning(n_fft)
    flats = []
    for i in range(0, len(y) - n_fft, hop * 4):
        seg = y[i:i + n_fft] * win
        if np.sqrt(np.mean(seg ** 2)) < 1e-4:
            continue
        mag = np.abs(np.fft.rfft(seg)) + 1e-12
        flats.append(np.exp(np.mean(np.log(mag))) / np.mean(mag))
    return {
        "hnr": float(np.mean(h)) if h.size else float("nan"),
        "jitter": jitter,
        "flips_per_s": flips / (len(y) / sr),
        "flatness": float(np.mean(flats)) if flats else float("nan"),
        "dur": len(y) / sr,
    }


def main():
    print(f"{'version':10}{'HNR dB':>9}{'jitter':>9}{'flips/s':>9}{'flatness':>10}{'dur s':>8}")
    print("-" * 55)
    for label, d in VARIANTS:
        rows = []
        for name in [f"s{i:02d}.wav" for i in range(1, 11)]:
            p = os.path.join(d, name if d == D16 else f"conv_{name}")
            if os.path.exists(p):
                rows.append(metrics(p))
        if not rows:
            print(f"{label} (no files)")
            continue
        print(f"{label:10}"
              f"{np.nanmean([r['hnr'] for r in rows]):>9.2f}"
              f"{np.mean([r['jitter'] for r in rows]):>9.4f}"
              f"{np.mean([r['flips_per_s'] for r in rows]):>9.2f}"
              f"{np.mean([r['flatness'] for r in rows]):>10.5f}"
              f"{np.mean([r['dur'] for r in rows]):>8.2f}")


if __name__ == "__main__":
    main()
