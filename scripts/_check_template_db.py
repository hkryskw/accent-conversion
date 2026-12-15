#!/usr/bin/env python3
"""Sanity check the 100-sentence template DB before trusting it.

The build printed "All-NaN slice encountered", so verify no template is NaN-corrupted, and
quantify how much per-sentence difficulty varies (which decides whether one global
threshold is even defensible).
"""
import json
import os

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
db = np.load(os.path.join(DS, "jvs_sentence_std_100.npz"), allow_pickle=True)
meta = json.load(open(os.path.join(DS, "jvs_sentence_std_100.json"), encoding="utf-8"))

bad = []
for k in db.files:
    v = db[k]
    if not np.isfinite(v).all():
        bad.append((k, int((~np.isfinite(v)).sum()), len(v)))
print(f"templates: {len(db.files)}")
print(f"含 NaN 的模板: {len(bad)}")
for k, n, tot in bad[:10]:
    print(f"  {k}: {n}/{tot} NaN")

lens = [len(db[k]) for k in db.files]
print(f"\n拍数分布: min {min(lens)}  median {int(np.median(lens))}  max {max(lens)}")

# per-sentence native p10 already in the report; recompute spread from cache metadata
p10s = [v["p10"] for v in meta["sentences"].values() if "p10" in v]
print(f"\n句子难度差异（母语 p10）: 若 {len(p10s)} 句有数据")
