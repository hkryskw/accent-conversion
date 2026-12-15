#!/usr/bin/env python3
"""Quantify the "robot voice" mechanism: how much natural aperiodicity (breathiness)
survives each stage, and how smooth the spectral envelope has become.

Robot/vocoder timbre == excitation too periodic + spectral envelope too smooth.
  aperiodicity : mean d4c value (higher = breathier/more natural noise)
  env_detail   : std of log spectral envelope across frequency (higher = more detail)
  pulse_regular: share of voiced frames whose F0 deviation from a 5-frame median
                 is < 0.5% (higher = more machine-regular)
"""
import os

import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion/baseline_outputs"
D16 = "/mnt/d/自研模型/accent-conversion/my_shadowing_16k"

VARIANTS = [
    ("learner ", D16, None),
    ("v3(VC)  ", os.path.join(AC, "bridge_v3"), "conv_"),
    ("worldRT ", os.path.join(AC, "bridge_world_roundtrip"), "conv_"),
    ("v6 a0.7 ", os.path.join(AC, "bridge_v6_a0.7"), "conv_"),
    ("v7 smooth", os.path.join(AC, "bridge_v7_smooth"), "conv_"),
]


def analyse(path):
    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=400, frame_period=5.0)
    sp = pw.cheaptrick(y, f0, t, sr)
    ap = pw.d4c(y, f0, t, sr)

    v = f0 > 0
    # aperiodicity on voiced frames, mid band (0.5-4 kHz)
    freqs = np.linspace(0, sr / 2, sp.shape[1])
    band = (freqs > 500) & (freqs < 4000)
    aper = float(np.mean(ap[v][:, band])) if v.any() else float("nan")

    # envelope detail: std of log envelope across frequency, per voiced frame
    logsp = np.log(sp[v] + 1e-12)
    env_detail = float(np.mean(np.std(logsp, axis=1))) if v.any() else float("nan")

    # pulse regularity: |F0 - median5| / F0
    lf = np.log2(np.maximum(f0, 1e-6))
    med = np.copy(lf)
    k = 5
    for i in range(len(lf)):
        lo, hi = max(0, i - k), min(len(lf), i + k + 1)
        seg = lf[lo:hi][v[lo:hi]]
        if seg.size:
            med[i] = np.median(seg)
    dev = np.abs(lf[v] - med[v])
    regular = float(np.mean(dev < 0.005)) if v.any() else float("nan")
    return aper, env_detail, regular


def main():
    print(f"{'version':10}{'aperiodicity':>14}{'env_detail':>12}{'pulse_regular':>15}")
    print("-" * 51)
    for label, d, prefix in VARIANTS:
        rows = []
        for i in range(1, 11):
            name = f"s{i:02d}.wav" if prefix is None else f"{prefix}s{i:02d}.wav"
            p = os.path.join(d, name)
            if os.path.exists(p):
                rows.append(analyse(p))
        if not rows:
            print(f"{label} (missing)")
            continue
        a = np.array(rows)
        print(f"{label:10}{np.nanmean(a[:,0]):>14.4f}{np.nanmean(a[:,1]):>12.3f}"
              f"{np.nanmean(a[:,2]):>15.3f}")


if __name__ == "__main__":
    main()
