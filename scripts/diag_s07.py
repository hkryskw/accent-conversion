#!/usr/bin/env python3
"""Diagnose one utterance: is the F0 contour of s07 swinging far more than natural?"""
import os

import numpy as np
import pyworld as pw
import soundfile as sf

AC = "/mnt/d/自研模型/accent-conversion/baseline_outputs"
D16 = "/mnt/d/自研模型/accent-conversion/my_shadowing_16k"
NATIVE = "/mnt/d/自研模型/jvs_ver1/jvs_ver1/jvs001/parallel100/wav24kHz16bit"

import sys
UTT = sys.argv[1] if len(sys.argv) > 1 else "s07.wav"


def stats(path):
    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    f0, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=500, frame_period=5.0)
    v = f0 > 0
    if v.sum() < 10:
        return None
    st = 12 * np.log2(f0[v] / np.median(f0[v]))
    d = np.diff(12 * np.log2(np.maximum(f0[v], 1e-6)))
    return {
        "median_hz": float(np.median(f0[v])),
        "range_st": float(np.percentile(st, 97) - np.percentile(st, 3)),
        "p03": float(np.percentile(st, 3)),
        "p97": float(np.percentile(st, 97)),
        "max_jump_st": float(np.max(np.abs(d))) if d.size else 0.0,
        "p99_jump_st": float(np.percentile(np.abs(d), 99)) if d.size else 0.0,
        "voiced_frac": float(v.mean()),
    }


CASES = [
    ("learner", os.path.join(D16, UTT)),
    ("native jvs001", os.path.join(NATIVE, "VOICEACTRESS100_007.wav")),
    ("v3 (VC only)", os.path.join(AC, "bridge_v3", f"conv_{UTT}")),
    ("worldRT", os.path.join(AC, "bridge_world_roundtrip", f"conv_{UTT}")),
    ("v6 a0.7", os.path.join(AC, "bridge_v6_a0.7", f"conv_{UTT}")),
    ("v7 smooth", os.path.join(AC, "bridge_v7_smooth", f"conv_{UTT}")),
    ("v8 shape", os.path.join(AC, "bridge_v8_shape", f"conv_{UTT}")),
    ("v10 phone", os.path.join(AC, "bridge_v10_phonealign", f"conv_{UTT}")),
    ("v11 clamp", os.path.join(AC, "bridge_v11_clamp", f"conv_{UTT}")),
    ("ft500 a09", os.path.join(AC, "bridge_ft500_a09", f"conv_{UTT}")),
]

print(f"{'case':16}{'medF0':>8}{'range_st':>10}{'p03':>7}{'p97':>7}{'max_jump':>10}{'p99_jump':>10}")
print("-" * 70)
for label, p in CASES:
    if not os.path.exists(p):
        print(f"{label:16} (missing)")
        continue
    s = stats(p)
    if s is None:
        print(f"{label:16} (no voiced frames)")
        continue
    print(f"{label:16}{s['median_hz']:>8.1f}{s['range_st']:>10.2f}{s['p03']:>7.2f}"
          f"{s['p97']:>7.2f}{s['max_jump_st']:>10.2f}{s['p99_jump_st']:>10.2f}")

# the predicted plan for s07
import json
plan = os.path.join(AC, "bridge_v6_a0.7", "pitch_plan.json")
if os.path.exists(plan):
    rows = json.load(open(plan, encoding="utf-8"))
    for r in rows:
        if r["file"] == UTT:
            print("\npitch plan for s07:", r)
