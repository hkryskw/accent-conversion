#!/usr/bin/env python3
"""Isolate the cause of 毛刺 / 发闷: WORLD round-trip itself, or the F0 modification?

Three signals compared:
  original      the take as recorded
  identity      WORLD analysis -> resynthesis with the ORIGINAL F0 (pitch unchanged)
  repaired      WORLD with the pitch-correction field

If `identity` already loses high-frequency energy and gains spectral flux, then the
artifacts come from the resynthesis route (or the source recording's SNR), not from the
pitch change -- and adding more pitch surgery cannot fix it.

Metrics:
  HF ratio      energy above 4 kHz / total      (发闷 drops this)
  centroid      spectral centroid              (发闷 lowers this)
  flux          mean |d(log-mel)| per frame    (毛刺 raises this)
  log-mel corr  vs original, split into bands
"""
import os
import sys

import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
D = os.path.join(AC, "samples")
SRC = os.path.join(D, "VOICEACTRESS100_003_standard_take3.wav")
FIX = os.path.join(D, "take3_fix_offset.wav")
IDN = os.path.join(D, "take3_identity_roundtrip.wav")

SR = 48000
FP = 5.0


def world_roundtrip(src, dst, modify=None):
    y, sr = sf.read(src, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=500, frame_period=FP)
    sp = pw.cheaptrick(y, f0, t, sr)
    ap = pw.d4c(y, f0, t, sr)
    f0_use = f0 if modify is None else modify(f0)
    y2 = pw.synthesize(f0_use, sp, ap, sr, frame_period=FP)
    sf.write(dst, y2.astype("float32"), sr)
    return dst


def stats(path):
    import librosa
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    m = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=80, n_fft=1024,
                                       hop_length=256, fmax=sr / 2)
    lm = librosa.power_to_db(m + 1e-10)
    freqs = librosa.mel_frequencies(n_mels=80, fmax=sr / 2)
    hf = float(lm[freqs > 4000].mean())
    lf = float(lm[freqs <= 1000].mean())
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
    freqs_s = np.fft.rfftfreq(1024, 1 / sr)
    tot = S.sum() + 1e-12
    hf_ratio = float(S[freqs_s > 4000].sum() / tot)
    centroid = float((S * freqs_s[:, None]).sum() / tot)
    flux = float(np.abs(np.diff(lm, axis=1)).mean())
    return {"hf_db": hf, "lf_db": lf, "hf_ratio": hf_ratio,
            "centroid": centroid, "flux": flux, "lm": lm}


print("building identity round-trip (no pitch change) ...")
world_roundtrip(SRC, IDN)

rows = {}
for name, p in (("original", SRC), ("identity", IDN), ("repaired", FIX)):
    if not os.path.exists(p):
        continue
    rows[name] = stats(p)

print(f"\n{'signal':10} {'HF dB':>8} {'LF dB':>8} {'HF ratio':>9} {'centroid':>9} "
      f"{'flux':>7} {'lm_corr':>8}")
base = rows["original"]["lm"]
for name, s in rows.items():
    corr = float(np.corrcoef(base.ravel(), s["lm"].ravel())[0, 1]) \
        if base.shape == s["lm"].shape else float("nan")
    print(f"{name:10} {s['hf_db']:8.2f} {s['lf_db']:8.2f} {s['hf_ratio']:9.4f} "
          f"{s['centroid']:9.1f} {s['flux']:7.3f} {corr:8.4f}")

print("\n诊断：")
if "identity" in rows:
    d_hf = rows["identity"]["hf_db"] - rows["original"]["hf_db"]
    d_fl = rows["identity"]["flux"] - rows["original"]["flux"]
    print(f"  仅往返（不改音高）：HF {d_hf:+.2f} dB, flux {d_fl:+.3f}")
    if d_hf < -1.0:
        print("    -> 发闷主要来自 WORLD 往返本身，不是改音高")
    if d_fl > 0.1:
        print("    -> 毛刺在往返阶段已出现，不是改音高引入的")
d_hf2 = rows["repaired"]["hf_db"] - rows["original"]["hf_db"]
d_fl2 = rows["repaired"]["flux"] - rows["original"]["flux"]
print(f"  完整修复：         HF {d_hf2:+.2f} dB, flux {d_fl2:+.3f}")

# source SNR: noise floor vs speech
y, sr = sf.read(SRC, dtype="float32")
if y.ndim > 1:
    y = y.mean(axis=1)
env = np.abs(y)
win = int(0.02 * sr)
rms = np.sqrt(np.convolve(env ** 2, np.ones(win) / win, mode="same"))
floor = float(np.percentile(rms, 10))
peak = float(np.percentile(rms, 95))
print(f"\n  源录音：底噪 {20*np.log10(floor+1e-12):.1f} dBFS, "
      f"语音 {20*np.log10(peak+1e-12):.1f} dBFS, "
      f"SNR ≈ {20*np.log10(peak/floor):.1f} dB")
