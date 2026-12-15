#!/usr/bin/env python3
"""Does ΔF0 correlation actually improve downstep-shift detection?

Context: contour-r catches "flattened" 100% but a single downstep shifted 1-2 morae only
~45-58%. The user expects the difference series to push that above 85%.
Measure on cached native contours: corrupt each, then compare how well contour-r and
delta-r separate corrupted from clean.
"""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from sentence_standard import delta_corr  # noqa: E402

CACHE = os.path.join(AC, "dataset", "jvs_contours_all100.npz")
TDB = os.path.join(AC, "dataset", "jvs_sentence_std_100.npz")
META = os.path.join(AC, "dataset", "jvs_sentence_std_100.json")

d = np.load(CACHE, allow_pickle=True)
raw = {}
for k in d.files:
    u, s = k.split("|")
    raw.setdefault(u, {})[s] = d[k]
tdb = np.load(TDB, allow_pickle=True)
meta = json.load(open(META, encoding="utf-8"))
spks = sorted({s for u in raw for s in raw[u]})
rng = np.random.default_rng(0)
perm = rng.permutation(len(spks))
hold = [spks[i] for i in perm[int(round(0.8 * len(spks))):]]


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 5 else float("nan")


def corrupt(v, mode):
    d = np.diff(v)
    k = int(np.argmin(d))
    if mode == "flatten":
        return np.maximum.accumulate(v)
    w = v.copy()
    lo, hi = max(k - 1, 0), min(k + 3, len(v))
    w[lo:hi] = np.roll(v[lo:hi], 1 if mode == "shift1" else 2)
    return w


clean_r, clean_d = [], []
per_mode = {"shift1": ([], []), "shift2": ([], []), "flatten": ([], [])}
for u in tdb.files:
    tmpl = tdb[u]
    tmpl_c = tmpl - np.nanmedian(tmpl)
    for s in hold:
        v = raw.get(u, {}).get(s)
        if v is None or len(v) != len(tmpl):
            continue
        base = v - np.nanmedian(v)
        clean_r.append(corr(base, tmpl_c))
        clean_d.append(delta_corr(base, tmpl_c))
        for mode in per_mode:
            c = corrupt(base, mode)
            per_mode[mode][0].append(corr(c, tmpl_c))
            per_mode[mode][1].append(delta_corr(c, tmpl_c))

cr = np.array(clean_r); cd = np.array(clean_d)
print(f"母语干净样本 n={len(cr)}")
print(f"  轮廓 r : mean {np.nanmean(cr):.3f}  p10 {np.nanpercentile(cr,10):.3f}")
print(f"  差分 Δr: mean {np.nanmean(cd):.3f}  p10 {np.nanpercentile(cd,10):.3f}")
print()
print(f"{'corruption':10} {'r mean':>8} {'r p90':>7} {'Δr mean':>8} {'Δr p90':>8}")
for mode, (rs, ds) in per_mode.items():
    rs = np.array(rs); ds = np.array(ds)
    print(f"{mode:10} {np.nanmean(rs):8.3f} {np.nanpercentile(rs,90):7.3f} "
          f"{np.nanmean(ds):8.3f} {np.nanpercentile(ds,90):8.3f}")

print()
print("检出率 = 被破坏样本落在「母语 p10 阈值」之下的比例：")
for metric, clean, idx in (("轮廓 r", cr, 0), ("差分 Δr", cd, 1)):
    thr = float(np.nanpercentile(clean, 10))
    print(f"\n  {metric} 阈值(母语p10) = {thr:.3f}")
    for mode, (rs, ds) in per_mode.items():
        a = np.array(rs if idx == 0 else ds)
        print(f"    {mode:8} 检出 {np.nanmean(a < thr)*100:5.1f}%")
