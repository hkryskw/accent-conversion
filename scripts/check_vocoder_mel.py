#!/usr/bin/env python3
"""Confirm that the mel frontend we train on matches the BigVGAN vocoder exactly."""
import glob
import json
import os

paths = glob.glob("/root/.cache/huggingface/hub/models--nvidia--bigvgan_v2_22khz_80band_256x/"
                  "snapshots/*/config.json")
cfg = json.load(open(paths[0]))
keys = [k for k in cfg if any(t in k.lower() for t in
                              ("mel", "fft", "hop", "win", "fmin", "fmax", "sampling"))]
print("mel-related keys in BigVGAN config:")
for k in keys:
    print(f"  {k}: {cfg[k]}")

# the authoritative values live in the package's meldataset defaults
import inspect
import sys
sys.path.insert(0, "/mnt/d/自研模型/seed-vc")
try:
    from modules.bigvgan import meldataset
    src = inspect.getsource(meldataset)
    for line in src.splitlines():
        if any(t in line for t in ("n_fft", "hop_size", "win_size", "num_mels",
                                   "sampling_rate", "fmin", "fmax")):
            if "=" in line and "def " not in line:
                print("  pkg:", line.strip())
except Exception as e:
    print("  (package defaults unavailable:", e, ")")
