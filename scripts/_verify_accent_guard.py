#!/usr/bin/env python3
"""Check the multi-word accent guard and re-confirm the single-word path."""
import os
import sys

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from accent_report import utterance_lines  # noqa: E402

RAW = os.path.join(AC, "test_inbox", "out", "前に進んでください_raw.wav")
print("--- multi-word (should refuse, not judge) ---")
for ln in utterance_lines(RAW, "まえにすすんでください"):
    print(ln)

print("\n--- single word: こころ_correct (should judge) ---")
p = os.path.join(AC, "test_inbox", "kokoro_correct.wav")
for ln in utterance_lines(p, "こころ"):
    print(ln)

print("\n--- single word: こころ_error ---")
p = os.path.join(AC, "test_inbox", "kokoro_error.wav")
for ln in utterance_lines(p, "こころ"):
    print(ln)
