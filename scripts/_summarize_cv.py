#!/usr/bin/env python3
"""Aggregate the 5-fold x seed CV results for the BiGRU predictor."""
import glob
import json
import re

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
files = sorted(glob.glob(AC + "/dataset/prosody_cv_probe/result_fold*_seed*.json"))
by_fold = {}
pooled_detail = []
for f in files:
    m = re.search(r"fold(\d+)_seed(\d+)", f)
    fold, seed = int(m.group(1)), int(m.group(2))
    d = json.load(open(f, encoding="utf-8"))
    by_fold.setdefault(fold, {})[seed] = d
    if seed == 0:
        pooled_detail.extend(d["detail"])
    print(f"fold {fold} seed {seed}: mean_r {d['mean_r']:.4f}  p10 "
          f"{np.percentile([x['r'] for x in d['detail']], 10):.4f}  n={len(d['detail'])}")

print("\nsentence-held-out CV (seed 0, pooled over folds):")
rs = np.array([x["r"] for x in pooled_detail])
print(f"  n={len(rs)}  mean={rs.mean():.4f}  p10={np.percentile(rs,10):.4f}  "
      f"min={rs.min():.4f}  max={rs.max():.4f}")

fold_means = []
for fold in sorted(by_fold):
    seeds = by_fold[fold]
    mr = [seeds[s]["mean_r"] for s in sorted(seeds)]
    mean_seed = float(np.mean(mr))
    fold_means.append(mean_seed)
    print(f"fold {fold}: seeds {sorted(seeds)} -> mean of seed means {mean_seed:.4f} "
          f"(individual {[round(x,4) for x in mr]})")
print(f"\nmean over folds (seed means): {np.mean(fold_means):.4f}  "
      f"std over folds: {np.std(fold_means, ddof=1):.4f}")

f0 = by_fold.get(0)
if f0 and len(f0) > 1:
    v = [f0[s]["mean_r"] for s in sorted(f0)]
    print(f"seed variance at fold 0: mean {np.mean(v):.4f}  std {np.std(v, ddof=1):.4f}")
