#!/usr/bin/env python3
"""Recording-level gain normalisation.

The learner's takes were ~20 dB quieter than JVS, which is what broke phone decoding.
Everything that consumes their audio should pass through this first: resample to 16 kHz
mono and scale to a target RMS (-25 dBFS, the JVS level) with peak limiting.
"""
import argparse
import os

import numpy as np
import soundfile as sf

TARGET_DBFS = -25.0


def load_normalised(path, sr_out=16000, target_db=TARGET_DBFS, limit=0.98):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != sr_out:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_out)
    rms = float(np.sqrt(np.mean(y.astype("float64") ** 2)) + 1e-12)
    gain = 10 ** (target_db / 20.0) / rms
    y = y * gain
    peak = float(np.abs(y).max())
    if peak > limit:
        y = y * (limit / peak)
    return y.astype("float32"), sr_out


def normalise_file(src, dst, sr_out=16000, target_db=TARGET_DBFS):
    y, sr = load_normalised(src, sr_out, target_db)
    sf.write(dst, y, sr)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--db", type=float, default=TARGET_DBFS)
    args = ap.parse_args()
    normalise_file(args.src, args.dst, target_db=args.db)
    y, sr = sf.read(args.dst, dtype="float32")
    r = float(np.sqrt((y ** 2).mean()))
    print(f"{os.path.basename(args.dst)}: sr={sr} rms={20*np.log10(r+1e-12):.1f} dBFS "
          f"peak={np.abs(y).max():.3f}")


if __name__ == "__main__":
    main()
