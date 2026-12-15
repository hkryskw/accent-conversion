#!/usr/bin/env python3
"""Show mel22_of and the BigVGAN mel settings."""
import json
import re

p = "/mnt/d/自研模型/accent-conversion/scripts/train_fs2_joint.py"
src = open(p, encoding="utf-8").read()
m = re.search(r"def mel22_of.*?(?=\n\ndef |\Z)", src, re.S)
print("=== mel22_of ===")
print(m.group(0)[:1800] if m else "not found")

c = json.load(open("/mnt/d/自研模型/seed-vc/modules/bigvgan/config.json"))
print("\n=== bigvgan config (mel-related) ===")
for k, v in c.items():
    lk = k.lower()
    if any(t in lk for t in ("mel", "sampling", "hop", "win", "fft", "fmin", "fmax")):
        print(f"  {k}: {v}")
