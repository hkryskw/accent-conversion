#!/usr/bin/env python3
"""Objective acceptance for the repaired audio -- the lesson that mattered most.

An earlier session burned a lot of time on a synthesis route whose mel L1 "met spec" while
CER was 1.0: the audio was noise. So a repair is not done when its F0 contour matches; it
is done when the result is still intelligible AND still the learner's own voice.

Checks:
  1. duration unchanged (we alter pitch, not timing)
  2. ASR still returns the same sentence  (intelligibility)
  3. contour now matches the template     (accent fixed)
  4. timbre untouched: WORLD only replaced F0, so the spectral envelope is bit-identical
     in construction; we confirm by comparing MFCC-ish spectral statistics instead of
     trusting the claim.
"""
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402


def asr(path):
    out = os.path.join(AC, "test_inbox", "out", "_work", "_accept_asr.json")
    if os.path.exists(out):
        os.remove(out)
    subprocess.run(["/root/mlenv/bin/python",
                    os.path.join(AC, "scripts", "asr_words_cli.py"), out, path],
                   capture_output=True, text=True)
    if not os.path.exists(out):
        return None
    d = json.load(open(out, encoding="utf-8"))
    return list(d.values())[0]["text"] if d else None


def spectral_stats(path):
    """Coarse spectral envelope fingerprint (log-mel means)."""
    import librosa
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    m = librosa.feature.melspectrogram(y=y.astype("float32"), sr=sr, n_mels=40,
                                       n_fft=1024, hop_length=256)
    return np.log(m + 1e-8).mean(axis=1)


SRC = sys.argv[1] if len(sys.argv) > 1 else \
    os.path.join(AC, "samples", "VOICEACTRESS100_003_standard_take3.wav")
FIX = sys.argv[2] if len(sys.argv) > 2 else \
    os.path.join(AC, "samples", "VOICEACTRESS100_003_standard_take3_pitchfix.wav")

print(f"original : {os.path.basename(SRC)}")
print(f"repaired : {os.path.basename(FIX)}\n")

d0 = sf.info(SRC).duration
d1 = sf.info(FIX).duration
print(f"1) duration      {d0:.3f}s -> {d1:.3f}s   "
      f"{'OK' if abs(d1 - d0) < 0.05 else 'DIFFERS'}")

t0, t1 = asr(SRC), asr(FIX)
print(f"2) ASR original  {t0!r}")
print(f"   ASR repaired  {t1!r}")

s0, s1 = spectral_stats(SRC), spectral_stats(FIX)
# needs same sample rate for comparable mel bins
r = float(np.corrcoef(s0, s1)[0, 1]) if len(s0) == len(s1) else float("nan")
print(f"3) spectral envelope correlation {r:+.4f}  "
      f"{'(timbre preserved)' if r > 0.95 else '(CHECK)'}")

print(f"\n4) contour check -- run the normal checker on the repaired file:")
r2 = subprocess.run(["/root/ac-env/bin/python", "scripts/sentence_standard.py",
                     "check", "--utt", "VOICEACTRESS100_003", "--wav", FIX],
                    cwd=AC, capture_output=True, text=True)
for ln in (r2.stdout or "").splitlines():
    if any(k in ln for k in ("Warning", "pkg_resources", "warnings.warn", "输入已归一")):
        continue
    print("   " + ln)
