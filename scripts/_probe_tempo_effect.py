#!/usr/bin/env python3
"""Does tempo-normalising the learner to the model's tempo actually change the verdict?

Honest question, because the mora checker ALREADY removes one global scalar by dividing
per-mora ratios by the sentence median. Stretching to a target tempo also removes one
global scalar. So it may be a no-op. Measure instead of assuming.
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from mora_report import analyze          # noqa: E402
from p5_edit import expected_ms          # noqa: E402
from tempo_align import stretch_to      # noqa: E402

BASE = "/mnt/d/自研模型/test-audio"
WORK = os.path.join(AC, "test_inbox", "out", "_work")
os.makedirs(WORK, exist_ok=True)

CASES = [
    ("前に進んでください.wav", "まえにすすんでください"),
    ("後ろに見てください.wav", "うしろにみてください"),
    ("インターネットってなに1.wav", "インターネットってなに"),
    ("インターネットってなに2.wav", "インターネットってなに"),
]

for name, text in CASES:
    src = os.path.join(BASE, name)
    if not os.path.exists(src):
        continue
    target = sum(expected_ms(text)) / 1000.0
    dst = os.path.join(WORK, f"_tempo_{os.path.splitext(name)[0]}.wav")
    print("=" * 78)
    print(f"{name}   model total = {target:.3f}s")

    lines0, flag0 = analyze(src, text)
    print("  [ORIGINAL]")
    for ln in lines0:
        print("   " + ln)

    stretch_to(src, dst, target)
    print(f"  -> stretched to {target:.3f}s: {dst}")
    lines1, flag1 = analyze(dst, text)
    print("  [STRETCHED]")
    for ln in lines1:
        print("   " + ln)

    s0 = {(f[0], f[3]) for f in flag0}
    s1 = {(f[0], f[3]) for f in flag1}
    print(f"  flags original={len(s0)} stretched={len(s1)}  "
          f"new={sorted(s1 - s0)}  gone={sorted(s0 - s1)}")
    if os.path.exists(dst):
        os.remove(dst)
