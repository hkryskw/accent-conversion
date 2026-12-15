#!/usr/bin/env python3
"""Minimal usage examples for accent_api.

Run from the package root, e.g.:
    python examples/quickstart.py

Edit WAV/TEXT below to your own files.
"""
import os
import sys

# make `import accent_api` work when this file is launched from examples/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from accent_api import repair_file, analyze_file  # noqa: E402

WAV = "take.wav"                                     # ← your recording
TEXT = "心からの自信が満ちた"                          # ← its exact transcript

if __name__ == "__main__":
    if not os.path.exists(WAV):
        raise SystemExit(f"put a recording at {WAV} (or edit WAV)")

    # default: WORLD, strength 0.6, max_shift_st 2.5, style matching on
    info = repair_file(WAV, TEXT, "take_fixed.wav", verbose=True)
    print(f"r {info['r_before']:+.3f} -> {info['r_after']:+.3f}; "
          f"duration {info['final_dur_s']} s")

    prof = analyze_file(WAV, TEXT, top_k=3)
    print("timbre f0 median:", round(prof["timbre_profile"]["f0_med_hz"], 1), "Hz")
    for m in prof["matches"]:
        print("  style match:", m["speaker"], f"{m['cosine']:+.3f}")
