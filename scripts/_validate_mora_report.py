#!/usr/bin/env python3
"""Validate the reworked mora-duration check does not hide TRUE positives.

Known real defects (from the previous session's findings) that must survive:
  インターネットってなに1: t ~2.6x, n ~1.9x, cl ~1.8x  (geminate+long-vowel dense)
And the false positives that must be gone:
  まえにすすんでください: bare-vowel え / 句末 い
"""
import os
import sys

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from mora_report import analyze  # noqa: E402

CASES = [
    ("前に進んでください.wav", "まえにすすんでください", "correct -> expect NO flags"),
    ("後ろに見てください.wav", "うしろにみてください", "correct みて -> expect NO flags"),
    ("インターネットってなに1.wav", "インターネットってなに", "dense geminate/long vowel"),
    ("インターネットってなに2.wav", "インターネットってなに", "dense geminate/long vowel"),
]
BASE = "/mnt/d/自研模型/test-audio"

for name, text, note in CASES:
    p = os.path.join(BASE, name)
    if not os.path.exists(p):
        print(f"{name}: missing")
        continue
    print("=" * 78)
    print(f"{name}  [{note}]")
    try:
        lines, flagged = analyze(p, text)
    except Exception as e:  # noqa: BLE001
        print(f"  ERROR {type(e).__name__}: {e}")
        continue
    for ln in lines:
        print(ln)
    print(f"  -> flagged {len(flagged)}: {[(f[0], f[3]) for f in flagged]}")
