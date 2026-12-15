#!/usr/bin/env python3
"""Which JVS speakers lack lab/mon files?"""
import glob
import os
import sys

sys.path.insert(0, "/mnt/d/自研模型/accent-conversion/scripts")
import jvs_prosody as jp  # noqa: E402

JVS = jp.JVS
missing = []
for s in jp.speakers()[:100]:
    mon = os.path.join(JVS, s, "parallel100", "lab", "mon")
    n = len(glob.glob(os.path.join(mon, "*.lab"))) if os.path.isdir(mon) else 0
    ful = os.path.join(JVS, s, "parallel100", "lab", "ful")
    nf = len(glob.glob(os.path.join(ful, "*.lab"))) if os.path.isdir(ful) else 0
    if n == 0:
        missing.append((s, n, nf))
print(f"speakers with zero lab/mon: {len(missing)}")
for m in missing:
    print("  ", m)
