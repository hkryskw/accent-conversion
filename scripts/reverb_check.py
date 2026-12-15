#!/usr/bin/env python3
"""Is the VC output really reverberant? Measure residual energy inside the learner's
own silence regions, and compare spectral tilt.

If the VC keeps ringing where the original was silent, that is perceived as reverb and
can be gated out using the learner's own silence mask.
"""
import argparse
import os

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"


def frames(y, sr, win=0.02, hop=0.01):
    n = int(win * sr)
    h = int(hop * sr)
    m = 1 + max(0, (len(y) - n) // h)
    return np.array([np.sqrt(np.mean(y[i * h:i * h + n] ** 2) + 1e-12) for i in range(m)]), h / sr


def analyse(raw, keep):
    yr, sr = sf.read(raw, dtype="float32")
    yk, sr2 = sf.read(keep, dtype="float32")
    if yr.ndim > 1:
        yr = yr.mean(axis=1)
    if yk.ndim > 1:
        yk = yk.mean(axis=1)
    if sr2 != sr:
        import librosa
        yk = librosa.resample(yk, orig_sr=sr2, target_sr=sr)

    er, hop = frames(yr, sr)
    ek, _ = frames(yk, sr)
    n = min(len(er), len(ek))
    er, ek = er[:n], ek[:n]

    speech = er > (np.percentile(er, 90) * 0.30)
    silence = er < (np.percentile(er, 90) * 0.08)
    if silence.sum() < 5:
        print("  (too little silence to judge)")
        return

    sp_db = 20 * np.log10(np.mean(er[speech]) + 1e-12)
    res_k = 20 * np.log10(np.mean(ek[silence]) + 1e-12)
    res_r = 20 * np.log10(np.mean(er[silence]) + 1e-12)
    print(f"  frames speech={speech.sum()} silence={silence.sum()}")
    print(f"  raw : speech {sp_db:.1f} dB, silence {res_r:.1f} dB -> "
          f"dynamic range {sp_db-res_r:.1f} dB")
    print(f"  keep: speech {20*np.log10(np.mean(ek[speech])+1e-12):.1f} dB, "
          f"silence {res_k:.1f} dB")
    print(f"  => VC residual in silence is {res_k-res_r:+.1f} dB vs the original")
    print(f"  => VC dynamic range lost { (sp_db-res_r) - ((20*np.log10(np.mean(ek[speech])+1e-12)) - res_k):.1f} dB")


def gate(raw, keep, out, floor_db=-18.0, ramp=0.03):
    """Attenuate the VC output wherever the learner's original is silent."""
    yr, sr = sf.read(raw, dtype="float32")
    yk, sr2 = sf.read(keep, dtype="float32")
    if yr.ndim > 1:
        yr = yr.mean(axis=1)
    if yk.ndim > 1:
        yk = yk.mean(axis=1)
    if sr2 != sr:
        import librosa
        yk = librosa.resample(yk, orig_sr=sr2, target_sr=sr)

    # sample-level mask from the original's smoothed envelope
    env = np.abs(yr)
    k = int(0.02 * sr)
    env = np.convolve(env, np.ones(k) / k, mode="same")
    thr = np.percentile(env, 90) * 0.06
    mask = (env > thr).astype("float32")
    r = int(ramp * sr)
    if r > 8:
        ker = np.hanning(2 * r)
        ker /= ker.sum()
        mask = np.convolve(mask, ker, mode="same")
    mask = np.clip(mask, 0.0, 1.0)
    g = (10 ** (floor_db / 20.0)) + (1 - 10 ** (floor_db / 20.0)) * mask
    n = min(len(yk), len(g))
    y = yk[:n] * g[:n]
    sf.write(out, y, sr)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--keep", required=True)
    ap.add_argument("--gate-out", default=None)
    ap.add_argument("--floor-db", type=float, default=-18.0)
    args = ap.parse_args()
    print("=== reverb / dynamic-range check ===")
    analyse(args.raw, args.keep)
    if args.gate_out:
        gate(args.raw, args.keep, args.gate_out, args.floor_db)
        print("gated ->", args.gate_out)
        print("=== after gating ===")
        analyse(args.raw, args.gate_out)
