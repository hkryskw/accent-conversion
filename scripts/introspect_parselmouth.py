#!/usr/bin/env python3
"""Introspect parselmouth for the manipulation/pitch APIs actually available."""
import parselmouth

print("module Manipulation:", hasattr(parselmouth, "Manipulation"))
print("module PitchTier   :", hasattr(parselmouth, "PitchTier"))

snd = parselmouth.Sound("/mnt/d/自研模型/accent-conversion/baseline_outputs/bridge_v3/conv_s06.wav")
print("\nSound methods with manip/pitch/tier:",
      [m for m in dir(snd) if any(k in m.lower() for k in ("manip", "pitch", "tier"))])

if hasattr(parselmouth, "Manipulation"):
    print("\nManipulation methods:",
          [m for m in dir(parselmouth.Manipulation) if not m.startswith("_")])
if hasattr(parselmouth, "PitchTier"):
    print("\nPitchTier methods:",
          [m for m in dir(parselmouth.PitchTier) if not m.startswith("_")])
