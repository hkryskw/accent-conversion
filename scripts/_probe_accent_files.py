#!/usr/bin/env python3
"""Are the 8 accent test files real recordings, and are their `_correct`/`_error` labels
consistent with the actual pitch contours?

Suspicious facts to test:
  * imouto_correct.wav and imouto_error.wav have IDENTICAL byte sizes (284242)
  * 箸.wav and tamago_error.wav both have 318802 bytes
That smells like a generator producing fixed-length pitch-modified variants, in which
case the labels describe an intent, not a speaker.
"""
import os

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
INBOX = os.path.join(AC, "test_inbox")

FILES = ["橋.wav", "箸.wav",
         "kokoro_correct.wav", "kokoro_error.wav",
         "tamago_correct.wav", "tamago_error.wav",
         "imouto_correct.wav", "imouto_error.wav"]

print(f"{'file':22} {'sr':>6} {'samples':>8} {'dur_s':>7} {'bytes':>8} {'rms':>7} {'peak':>6}")
info = {}
for f in FILES:
    p = os.path.join(INBOX, f)
    if not os.path.exists(p):
        print(f"{f:22} missing")
        continue
    y, sr = sf.read(p, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    info[f] = (y, sr)
    print(f"{f:22} {sr:6d} {len(y):8d} {len(y)/sr:7.3f} "
          f"{os.path.getsize(p):8d} {np.sqrt((y**2).mean()):7.4f} {np.abs(y).max():6.3f}")

print()
print("=== pair analysis: are the two files the same recording? ===")
for a, b in [("kokoro_correct.wav", "kokoro_error.wav"),
             ("tamago_correct.wav", "tamago_error.wav"),
             ("imouto_correct.wav", "imouto_error.wav"),
             ("橋.wav", "箸.wav")]:
    if a not in info or b not in info:
        continue
    ya, sra = info[a]
    yb, srb = info[b]
    n = min(len(ya), len(yb))
    za, zb = ya[:n], yb[:n]
    # normalised cross-correlation at zero lag
    den = np.sqrt((za**2).sum() * (zb**2).sum())
    corr = float((za * zb).sum() / den) if den else float("nan")
    same_len = len(ya) == len(yb)
    same_sr = sra == srb
    print(f"  {a:20} vs {b:20} len_equal={same_len} sr_equal={same_sr} "
          f"corr={corr:+.4f}")

print()
print("=== identical-byte-size groups (fixed-length generator?) ===")
groups = {}
for f in FILES:
    p = os.path.join(INBOX, f)
    if os.path.exists(p):
        groups.setdefault(os.path.getsize(p), []).append(f)
for size, fs in sorted(groups.items()):
    flag = "  <-- identical size" if len(fs) > 1 else ""
    print(f"  {size:8d}  {fs}{flag}")
