#!/usr/bin/env python3
"""Compare the official JVS gender labels with the ones we inferred from F0."""
import pandas as pd

OFF = "/mnt/d/自研模型/jvs_ver1/jvs_ver1/gender_f0range.txt"
SPK = "/mnt/d/自研模型/accent-conversion/dataset/speakers.parquet"

off = {}
for line in open(OFF, encoding="utf-8"):
    p = line.split()
    if len(p) >= 2 and p[0].startswith("jvs"):
        off[p[0]] = p[1]

s = pd.read_parquet(SPK)
ours = dict(zip(s["spk_id"], s["gender"]))
common = [k for k in ours if k in off]
mismatch = [k for k in common if ours[k] != off[k]]

print(f"official: M={sum(v=='M' for v in off.values())} F={sum(v=='F' for v in off.values())}")
print(f"ours    : M={sum(v=='M' for v in ours.values())} F={sum(v=='F' for v in ours.values())}")
print(f"overlap {len(common)}, mismatches {len(mismatch)}")
for k in mismatch[:20]:
    print(f"  {k}: official={off[k]} ours={ours[k]}")
print("male (official):", sorted([k for k, v in off.items() if v == "M"])[:12], "...")
