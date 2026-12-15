#!/usr/bin/env python3
"""Does TD-PSOLA pass the transparency test that WORLD fails?

Uses the user's real take (not synthetic material), because the roughness complaint came
from that recording.

Measures, for identity (target F0 == source F0):
  * PSOLA  : SNR and correlation vs the original
  * WORLD  : same, via analysis/resynthesis with the original F0
A transparent engine must be near-perfect; whatever it loses here it loses on every take.
"""
import os
import sys

import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from psola import f0_per_sample, identity_error, psola  # noqa: E402

WAV = os.path.join(AC, "samples", "VOICEACTRESS100_003_standard_take3.wav")
FP = 5.0
OUT = os.path.join(AC, "samples")


def load():
    y, sr = sf.read(WAV, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


y, sr = load()
print(f"{os.path.basename(WAV)}  sr={sr}  dur={len(y)/sr:.2f}s")

f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=500, frame_period=FP)
print(f"voiced frames: {(f0 > 0).sum()} / {len(f0)}")

print("\n=== identity (target F0 == source F0) ===")


def best_lag_metrics(a, b, max_lag_ms=40.0, sr=48000):
    """Compare after aligning: a naive comparison is meaningless if the engine delays output.

    Earlier this test reported WORLD corr = -0.24, which is impossible for a deterministic
    round-trip -- the two signals were simply offset by a fraction of a pitch period, which
    destroys correlation of a periodic signal.
    """
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    L = int(max_lag_ms / 1000.0 * sr)
    best = (-2.0, 0)
    for lag in range(-L, L + 1):
        if lag >= 0:
            x, y_ = a[lag:], b[:n - lag]
        else:
            x, y_ = a[:n + lag], b[-lag:]
        if len(x) < 1000:
            continue
        c = float(np.corrcoef(x, y_)[0, 1])
        if c > best[0]:
            best = (c, lag)
    c, lag = best
    if lag >= 0:
        x, y_ = a[lag:], b[:n - lag]
    else:
        x, y_ = a[:n + lag], b[-lag:]
    ref = float(np.sqrt((x ** 2).mean()) + 1e-12)
    err = float(np.sqrt(((x - y_) ** 2).mean()))
    return {"corr": c, "lag_samples": lag, "lag_ms": lag / sr * 1000,
            "snr_db": 20 * np.log10(ref / (err + 1e-12))}


f0_sp = f0_per_sample(f0, FP / 1000.0, len(y), sr)
y_ps = psola(y, sr, f0_sp, f0_sp)
m = best_lag_metrics(y, y_ps)
print(f"  TD-PSOLA : corr {m['corr']:.5f}  SNR {m['snr_db']:.1f} dB  "
      f"lag {m['lag_ms']:+.1f} ms")

sp = pw.cheaptrick(y, f0, t, sr)
ap = pw.d4c(y, f0, t, sr)
y_world = pw.synthesize(f0, sp, ap, sr, frame_period=FP)
m2 = best_lag_metrics(y, y_world)
print(f"  WORLD    : corr {m2['corr']:.5f}  SNR {m2['snr_db']:.1f} dB  "
      f"lag {m2['lag_ms']:+.1f} ms")

print(f"  voiced sample fraction: {(f0_sp > 0).mean()*100:.1f}%  "
      f"(PSOLA copies the rest bit-exactly)")

# ---- a real modification, to check output stays sane ----
print("\n=== 实际修改（整体 −3 半音）===")
target = np.where(f0_sp > 0, f0_sp / (2 ** (3 / 12)), 0.0)
y_mod = psola(y, sr, f0_sp, target)
out = os.path.join(OUT, "take3_psola_minus3st.wav")
sf.write(out, y_mod.astype("float32"), sr)
f0b, _ = pw.harvest(y_mod, sr, f0_floor=40, f0_ceil=500, frame_period=FP)
va, vb = f0[f0 > 0], f0b[f0b > 0]
if va.size and vb.size:
    print(f"  源中位 F0 {np.median(va):.1f} Hz -> 输出 {np.median(vb):.1f} Hz "
          f"（期望 ≈ {np.median(va)/(2**(3/12)):.1f}）")
print(f"  peak {np.abs(y_mod).max():.3f}（原 {np.abs(y).max():.3f}）")
print(f"  -> {out}")
