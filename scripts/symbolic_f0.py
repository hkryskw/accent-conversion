#!/usr/bin/env python3
"""Step 1: measure the TTS contour. Step 2: SYMBOLIC F0 -> WORLD on the original.

The accent is symbolic information (nucleus position), so it can be generated directly
instead of being extracted from a TTS that may not realise it.
"""
import os
import sys

import numpy as np
import parselmouth
import pyopenjtalk
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from align_phones import align  # noqa: E402

INBOX = os.path.join(AC, "test_inbox")
BASE = os.path.join(AC, "baseline_outputs", "accent_repair2")
OUT = os.path.join(AC, "baseline_outputs", "accent_repair4")
os.makedirs(OUT, exist_ok=True)
CTC = os.path.join(AC, "dataset", "ctc", "ctc_testaudio.pt")
SRC = os.path.join(INBOX, "kokoro_correct.wav")
TTS = os.path.join(BASE, "tts_clause.wav")
WORD, CLAUSE = "こころ", "こころが"
FS, FP = 22050, 5.0


def load(p, fs=FS):
    y, sr = sf.read(p, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != fs:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=fs)
    return y.astype(np.float64)


def mora_hz(path, text):
    y = load(path)
    spans, _ = align(path, text, CTC)
    pit = parselmouth.Sound(y, sampling_frequency=FS).to_pitch(
        pitch_floor=70, pitch_ceiling=400, time_step=0.005)
    xs, f = pit.xs(), pit.selected_array["frequency"]
    hz, cur, names = [], [], []
    for s in spans:
        if s["start"] is None or s["phone"] in ("sil", "pau"):
            continue
        cur.append(s)
        if s["phone"] in ("a", "i", "u", "e", "o", "N", "cl"):
            m = (xs >= cur[0]["start"]) & (xs < cur[-1]["end"]) & (f > 0)
            hz.append(float(np.median(f[m])) if m.sum() >= 2 else np.nan)
            names.append(f"{cur[0]['start']:.2f}")
            cur = []
    return np.array(hz)


print("=== 1. TTS original per-mora F0 (こころが) ===")
print("  ", np.round(mora_hz(TTS, CLAUSE), 1).tolist(), "Hz")

print("\n=== 2. symbolic accent (standard Tokyo: こころ = L H L) ===")
try:
    fe = pyopenjtalk.run_frontend(WORD)
    print("  run_frontend keys:", list(fe[0].keys())[:8])
    moras = fe[0].get("moras")
    pitch = [m.get("pitch", None) for m in moras] if moras else None
    print("  moras:", [m["mora"] for m in moras] if moras else None, " pitch:", pitch)
except Exception as e:
    print("  run_frontend unavailable:", e)
    pitch = None
if not pitch or any(p is None for p in pitch):
    pitch = [0, 1, 0]          # こころ: L H L (nakadaka, nucleus on mora 2)
    print("  using the standard pattern for こころ:", pitch)

# base pitch from the learner's own recording
y = load(SRC)
f0_o, t = pw.harvest(y, FS, f0_floor=70, f0_ceil=350, frame_period=FP)
f0_o = pw.stonemask(y, f0_o, t, FS)
base = 119.0                    # fixed: the learner's measured low-mora pitch
print(f"  L baseline fixed at {base:.0f} Hz")

H_UP, L_UP = 2.2, 0.0          # H = 119 * 2^(2.2/12) ~ 135 Hz
spans, _ = align(SRC, WORD, CTC)
vo = [s for s in spans if s["start"] is not None and s["phone"] not in ("sil", "pau")]
bounds = []
cur = []
for s in vo:
    cur.append(s)
    if s["phone"] in ("a", "i", "u", "e", "o", "N", "cl"):
        bounds.append((cur[0]["start"], cur[-1]["end"]))
        cur = []
print("  mora bounds:", [(round(a, 2), round(b, 2)) for a, b in bounds])

n = len(bounds)
lvl = [1.0 if (i < len(pitch) and pitch[i] == 1) else 0.0 for i in range(n)]
if sum(pitch) if all(p is not None for p in pitch) else 0 == 0:
    lvl = [0.0, 1.0, 0.0][:n]

# build the frame-level target curve with smooth 30 ms ramps
f0_new = f0_o.copy()
ramp = int(0.030 / (FP / 1000))
for i, (a, b) in enumerate(bounds):
    seg_lvl = lvl[i] if i < len(lvl) else 0.0
    target = base * 2 ** ((L_UP + seg_lvl * (H_UP - L_UP)) / 12)
    i0, i1 = int(a * 1000 / FP), int(b * 1000 / FP)
    for k in range(i0, min(i1, len(f0_new))):
        if f0_o[k] > 0:
            w = min(1.0, (k - i0 + 1) / ramp, (i1 - k) / ramp)
            w = max(0.0, min(1.0, w))
            f0_new[k] = f0_o[k] * (1 - w) + target * w
# gentle declination
idx = np.where(f0_new > 0)[0]
if len(idx):
    dec = np.linspace(0.15, -0.15, len(idx))
    f0_new[idx] *= 2 ** (dec / 12)

sp = pw.cheaptrick(y, f0_o, t, FS)
ap = pw.d4c(y, f0_o, t, FS)
out = pw.synthesize(f0_new, sp, ap, FS, FP).astype(np.float32)
p = os.path.join(OUT, "9_final_accent_repaired.wav")
sf.write(p, out, FS)

h = mora_hz(p, WORD)
d = 12 * np.log2(h / 100)
print(f"\n  target pattern (1=H): {lvl}")
print(f"  after per-mora F0: {np.round(h,1).tolist()} Hz")
print(f"  range {np.nanmin(h):.0f}-{np.nanmax(h):.0f} Hz   "
      f"drops {np.round(np.diff(d),2).tolist()} st")
print("output:", p)
