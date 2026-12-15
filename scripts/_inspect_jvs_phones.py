#!/usr/bin/env python3
"""Inspect JVS lab/mon phone inventory to design the special-mora features."""
import collections
import glob
import os

JVS = "/mnt/d/自研模型/jvs_ver1/jvs_ver1"
files = sorted(glob.glob(os.path.join(JVS, "jvs001", "parallel100", "lab", "mon",
                                      "*.lab")))[:20]
cnt = collections.Counter()
for f in files:
    for ln in open(f, encoding="utf-8", errors="replace"):
        p = ln.split()
        if len(p) >= 3:
            cnt[p[2]] += 1
print("phones (jvs001, first 20 sentences):")
print("  ", sorted(cnt.items(), key=lambda kv: -kv[1]))

# which symbols appear that are not simple vowels / consonants?
allp = set(cnt)
print("\n  all:", sorted(allp))
print("\n  length-3 ':' style:", [p for p in allp if ":" in p])
print("  has 'cl':", "cl" in allp, " has 'N':", "N" in allp)

# find a sentence with a long vowel and print its phone seq
for f in files:
    rows = [ln.split() for ln in open(f, encoding="utf-8", errors="replace")
            if len(ln.split()) >= 3]
    ph = [r[2] for r in rows]
    if ":" in ph or "cl" in ph or "N" in ph:
        print(f"\n  example {os.path.basename(f)}:")
        print("   ", " ".join(ph))
        break
