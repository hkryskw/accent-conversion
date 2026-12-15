#!/usr/bin/env python3
"""Is the natives' CONTOUR SHAPE consistent even though absolute pitch is not?

Per-mora SD across natives was 1.70 st, so judging absolute pitch against one mean would
condemn >50% of native morae. But a downstep is an 8-9 st contrast, far above that noise.
If shape is consistent, the standard should be judged on shape (downstep position), not
on absolute pitch.
"""
import numpy as np

C = np.load("/tmp/jvs_consistency.npy")     # speakers x morae, each speaker offset-removed
med = np.nanmedian(C, axis=0)
n, m = C.shape
print(f"speakers={n} morae={m}\n")

print(f"{'spk':>4} {'pearson_r':>10} {'mae_st':>7} {'largest_fall_pos':>17}")
rs = []
for i in range(n):
    v = C[i]
    ok = np.isfinite(v) & np.isfinite(med)
    r = float(np.corrcoef(v[ok], med[ok])[0, 1])
    mae = float(np.nanmean(np.abs(v - med)))
    d = np.diff(v)
    pos = int(np.argmin(d)) + 1 if np.isfinite(d).any() else -1
    rs.append(r)
    print(f"{i+1:4d} {r:10.3f} {mae:7.2f} {pos:17d}")

print(f"\nmean r = {np.mean(rs):.3f}   min r = {np.min(rs):.3f}")
print(f"  -> shape agreement {'HIGH' if np.mean(rs) > 0.7 else 'LOW'}")

# Downstep positions: how many distinct places do natives put their single largest fall?
pos_list = [int(np.argmin(np.diff(C[i]))) + 1 for i in range(n)]
print(f"\nlargest-fall position across {n} natives: "
      f"{sorted(set(pos_list))}  (mode={np.bincount(pos_list).argmax()}, "
      f"mode_share={np.bincount(pos_list).max()/n:.0%})")

# Big downsteps (>=4 st) are the real accent events; do natives agree on where?
print("\n   downstep events |Δ| >= 4 st, per mora boundary:")
counts = np.zeros(m, dtype=int)
for i in range(n):
    d = np.diff(C[i])
    for k, val in enumerate(d):
        if val <= -4.0:
            counts[k + 1] += 1
for k in range(m):
    if counts[k]:
        share = counts[k] / n
        print(f"     after mora {k:2d}: {counts[k]:2d}/{n} speakers ({share:.0%})")
agree = (counts >= 0.5 * n).sum()
print(f"\n  mora boundaries where a >=4 st fall appears in >=50% of natives: {agree}")
