#!/usr/bin/env python3
"""Raise timbre similarity WITHOUT touching the F0 contour: long-term average
spectrum (LTAS) matching.

The learner's recordings and Seed-VC's output differ in channel/EQ (phone recording
vs 22 kHz vocoder output). CAMPPlus is sensitive to that, so a static spectral
correction can raise cos while leaving the pitch contour (and thus the F0 metrics)
essentially intact.
"""
import argparse
import glob
import os

import numpy as np
import soundfile as sf


def stft_mag(y, n_fft=1024, hop=256):
    win = np.hanning(n_fft)
    n = 1 + max(0, (len(y) - n_fft) // hop)
    frames = np.empty((n, n_fft // 2 + 1))
    for i in range(n):
        seg = y[i * hop:i * hop + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        frames[i] = np.abs(np.fft.rfft(seg * win))
    return frames


def ltas_db(y, n_fft=1024, hop=256, smooth=31):
    frames = stft_mag(y, n_fft, hop)
    # average only over louder-than-median frames (skip silence)
    e = frames.mean(axis=1)
    keep = e > np.median(e)
    avg = (frames[keep] ** 2).mean(axis=0) + 1e-12
    db = 10 * np.log10(avg)
    k = np.ones(smooth) / smooth
    return np.convolve(db, k, mode="same")


def apply_filter(y, gain_db, n_fft=1024, hop=256):
    win = np.hanning(n_fft)
    n = 1 + max(0, (len(y) - n_fft) // hop)
    out = np.zeros(len(y) + n_fft)
    wsum = np.zeros(len(y) + n_fft)
    gain = 10 ** (gain_db / 20.0)
    for i in range(n):
        seg = y[i * hop:i * hop + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        spec = np.fft.rfft(seg * win) * gain
        out[i * hop:i * hop + n_fft] += np.fft.irfft(spec, n_fft) * win
        wsum[i * hop:i * hop + n_fft] += win ** 2
    out = out[:len(y)] / np.maximum(wsum[:len(y)], 1e-6)
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-dir", required=True)
    ap.add_argument("--src-dir", default="/mnt/d/自研模型/accent-conversion/my_shadowing_16k")
    ap.add_argument("--out", required=True)
    ap.add_argument("--strength", type=float, default=1.0,
                    help="1.0 = full LTAS match, 0 = no change")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for conv in sorted(glob.glob(os.path.join(args.conv_dir, "conv_s*.wav"))):
        name = os.path.basename(conv).replace("conv_", "")
        src = os.path.join(args.src_dir, name)
        y_out, sr = sf.read(conv, dtype="float32")
        y_src, sr_src = sf.read(src, dtype="float32")
        if y_out.ndim > 1:
            y_out = y_out.mean(axis=1)
        if y_src.ndim > 1:
            y_src = y_src.mean(axis=1)
        if sr_src != sr:
            import librosa
            y_src = librosa.resample(y_src, orig_sr=sr_src, target_sr=sr)

        n = min(len(y_out), len(y_src))
        # level-normalise first: the correction must capture spectral SHAPE only
        yo, ys = y_out[:n], y_src[:n]
        ro = float(np.sqrt(np.mean(yo ** 2)) + 1e-9)
        rs = float(np.sqrt(np.mean(ys ** 2)) + 1e-9)
        a = ltas_db(yo / ro)
        b = ltas_db(ys / rs)
        gain = np.clip((b - a) * args.strength, -12.0, 12.0)
        y2 = apply_filter(y_out, gain)
        # restore the original loudness
        y2 *= float(np.sqrt(np.mean(y_out ** 2)) + 1e-9) / (np.sqrt(np.mean(y2 ** 2)) + 1e-9)
        sf.write(os.path.join(args.out, f"conv_{name}"), y2, sr)
        print(f"{name:10} LTAS correction: mean {gain.mean():+.2f} dB, "
              f"range [{gain.min():+.1f}, {gain.max():+.1f}]")

    print("out ->", args.out)


if __name__ == "__main__":
    main()
