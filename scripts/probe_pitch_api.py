#!/usr/bin/env python3
"""Probe the parselmouth Manipulation/PitchTier API for time-varying pitch modification."""
import parselmouth
from parselmouth.praat import call

path = "/mnt/d/自研模型/accent-conversion/baseline_outputs/bridge_v3/conv_s06.wav"
snd = parselmouth.Sound(path)
print("loaded", snd.duration, snd.sampling_frequency, snd.n_channels)

manip = call(snd, "To Manipulation", 0.01, 60, 500)
print("manipulation:", type(manip).__name__, "duration", manip.duration)

# current pitch tier from the manipulation
tier = call(manip, "Extract pitch tier")
print("pitch tier:", type(tier).__name__, "n_points", tier.get_number_of_points())

# build a new tier and set it
new_tier = parselmouth.PitchTier(manip)
print("new tier ok", new_tier.get_number_of_points())
new_tier.add_point(0.500, 150.0)
new_tier.add_point(1.000, 180.0)
print("after add:", new_tier.get_number_of_points())
call(manip, "Set pitch tier", new_tier)

out = call(manip, "Get resynthesis (overlap-add)")
print("resynth:", out.duration, out.sampling_frequency)

# sanity: measure F0 before/after around the edited window
for name, s in (("orig", snd), ("resynth", out)):
    p = s.to_pitch(pitch_floor=60, pitch_ceiling=350, time_step=0.01)
    xs, fs = p.xs(), p.selected_array["frequency"]
    import numpy as np
    m = (xs > 0.45) & (xs < 1.05) & (fs > 0)
    print(f"  {name}: median F0 in window = {np.median(fs[m]):.1f} Hz")
print("PROBE_OK")
