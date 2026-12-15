#!/usr/bin/env python3
"""Do male and female speakers have DIFFERENT pitch-contour shapes for the same sentence?

Everything so far was built from medians over all ~98 speakers, mixing genders. If the male
and female median contours are essentially the same shape, a female learner is fine with the
existing template and only the F0 range differs (which the mean-centring already removes).
If they differ, the standard itself is wrong for female voices and a gender-matched template
and model are needed.

Measures, per sentence: correlation between the male-median and female-median contours, and
the per-gender dispersion, so the answer is a distribution rather than an anecdote.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
CACHE = os.path.join(DS, "jvs_contours_all100.npz")

d = np.load(CACHE, allow_pickle=True)
per_utt = {}
for k in d.files:
    u, s = k.split("|")
    per_utt.setdefault(u, {})[s] = d[k]

pairs = pd.read_parquet(os.path.join(DS, "pairs.parquet"),
                        columns=["spk_id", "gender", "subset"])
spk_gender = (pairs[pairs.subset == "parallel100"]
              .drop_duplicates("spk_id").set_index("spk_id")["gender"].to_dict())
n_m = sum(1 for v in spk_gender.values() if v == "M")
n_f = sum(1 for v in spk_gender.values() if v == "F")
print(f"speakers: M={n_m}  F={n_f}  total={len(spk_gender)}")

rs, sd_m, sd_f, n_m_list, n_f_list = [], [], [], [], []
for u, byspk in per_utt.items():
    males, females = [], []
    for s, c in byspk.items():
        g = spk_gender.get(s)
        if g == "M":
            males.append(c)
        elif g == "F":
            females.append(c)
    if len(males) < 10 or len(females) < 10:
        continue
    M = np.nanmedian(np.array(males, dtype=float), axis=0)
    F = np.nanmedian(np.array(females, dtype=float), axis=0)
    ok = np.isfinite(M) & np.isfinite(F)
    if ok.sum() < 5:
        continue
    rs.append(float(np.corrcoef(M[ok] - np.nanmean(M[ok]),
                                F[ok] - np.nanmean(F[ok]))[0, 1]))
    sd_m.append(float(np.nanmean(np.nanstd(np.array(males, dtype=float), axis=0))))
    sd_f.append(float(np.nanmean(np.nanstd(np.array(females, dtype=float), axis=0))))
    n_m_list.append(len(males))
    n_f_list.append(len(females))

rs = np.array(rs)
print(f"\nsentences compared: {len(rs)}")
print(f"  r(male median, female median) : mean {rs.mean():.4f}  "
      f"p10 {np.percentile(rs,10):.4f}  min {rs.min():.4f}")
print(f"  per-mora SD within males     : {np.mean(sd_m):.2f} st")
print(f"  per-mora SD within females   : {np.mean(sd_f):.2f} st")
print(f"  speakers per sentence        : M {np.mean(n_m_list):.1f}  F {np.mean(n_f_list):.1f}")

print("\n  含义：")
if rs.mean() > 0.97:
    print("  男女中位轮廓几乎相同 -> 现有模板对女声可用，只需按性别换中位模板（小幅收益）")
elif rs.mean() > 0.90:
    print("  男女中位轮廓有可测差异 -> 建议为女声单独建模板")
else:
    print("  男女中位轮廓差异明显 -> 必须为女声单独建模板与模型")

json.dump({"mean_r": float(rs.mean()), "p10": float(np.percentile(rs, 10)),
           "min": float(rs.min()), "n": int(len(rs)),
           "sd_male": float(np.mean(sd_m)), "sd_female": float(np.mean(sd_f))},
          open(os.path.join(DS, "gender_contour_diff.json"), "w", encoding="utf-8"),
          indent=2)
