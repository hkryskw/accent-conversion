#!/usr/bin/env python3
"""Where does a learner's r sit among the professional narrators themselves?

No recording needed: uses the JVS takes that already exist. This turns an abstract ❌ into
a concrete, human statement -- "N of these 98 professionals scored lower than you on this
same sentence" -- which is the honest context for a non-native score of ~0.79.
"""
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
import jvs_prosody as jp  # noqa: E402

CACHE = os.path.join(AC, "dataset", "jvs_contours_cache.npz")
UTT = sys.argv[1] if len(sys.argv) > 1 else "VOICEACTRESS100_003"
LEARNER_R = float(sys.argv[2]) if len(sys.argv) > 2 else 0.794

d = np.load(CACHE, allow_pickle=True)
per = {}
for k, v in d.items():
    u, s = k.split("|")
    if u == UTT:
        per[s] = v

counts = [len(v) for v in per.values()]
modal = max(set(counts), key=counts.count)
per = {s: v for s, v in per.items() if len(v) == modal}
norm = {s: (v - np.nanmean(v)) for s, v in per.items()}
tmpl = np.nanmedian(np.array(list(norm.values())), axis=0)

rs = {}
for s, v in norm.items():
    ok = np.isfinite(v) & np.isfinite(tmpl)
    if ok.sum() > 5:
        rs[s] = float(np.corrcoef(v[ok], tmpl[ok])[0, 1])

vals = np.array(sorted(rs.values()))
print(f"{UTT}  {modal} morae  —  {len(rs)} professional narrators, same sentence\n")
for q in (0, 5, 10, 25, 50, 75, 90, 100):
    print(f"  p{q:<3} = {np.percentile(vals, q):.3f}")

below = [(s, r) for s, r in sorted(rs.items(), key=lambda x: x[1]) if r < LEARNER_R]
print(f"\n母语者中 r 低于 {LEARNER_R:.3f} 的：{len(below)} / {len(rs)}"
      f"（{len(below)/len(rs)*100:.1f}%）")
for s, r in below:
    print(f"    {s}  r={r:+.3f}")

print(f"\n结论：你的 {LEARNER_R:.3f} 落在母语者第 "
      f"{(vals < LEARNER_R).mean()*100:.1f} 百分位。")
print(f"  也就是说，{len(below)} 位专业播音员在这个句子上比你「更不像标准」。")
print(f"  但请注意：他们的偏差通常不是重音位置错，而是语速/音域/停顿习惯不同。")

print("\n--- 参考梯度（同一句，母语者）---")
ladder = [("最好", vals.max()), ("p90", np.percentile(vals, 90)),
          ("p50", np.percentile(vals, 50)),
          ("p10", np.percentile(vals, 10)), ("最差", vals.min())]
for name, v in ladder:
    who = [s for s, r in rs.items() if abs(r - v) < 1e-9]
    print(f"  {name:5} r={v:.3f}   ({who[0] if who else ''})")
