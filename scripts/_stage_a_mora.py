#!/usr/bin/env python3
"""Stage A: exercise the mora_report integration in isolation (no TTS, no Seed-VC).

Reproduces exactly what process_inbox does at its tail:
    to_mono16k()  ->  mora_report.analyze(raw, text)
"""
import os
import sys

import numpy as np
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion"
SCRIPTS = os.path.join(AC, "scripts")
sys.path.insert(0, SCRIPTS)

from level_norm import load_normalised          # noqa: E402
from mora_report import analyze as analyze_mora  # noqa: E402

SRC = "/mnt/d/自研模型/test-audio/前に進んでください.wav"
TEXT = "まえにすすんでください"
WORK = os.path.join(AC, "test_inbox", "out", "_work")

os.makedirs(WORK, exist_ok=True)
raw = os.path.join(WORK, "前に進んでください_raw.wav")
y, sr = load_normalised(SRC, 16000)
sf.write(raw, y, sr)
print(f"raw -> {raw}  sr={sr}  dur={len(y)/sr:.2f}s  peak={np.abs(y).max():.3f} "
      f"rms={np.sqrt((y**2).mean()):.4f}")

lines, flagged = analyze_mora(raw, TEXT)
print("\n--- analyze() lines ---")
for ln in lines:
    print(ln)
print("\n--- flagged ---")
print(flagged)
