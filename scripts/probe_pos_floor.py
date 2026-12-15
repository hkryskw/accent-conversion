#!/usr/bin/env python3
"""Is the +/-1.2 mora physical floor what prevents the position test from working?

Observation from evaluate_downstep_position.py: most calibrated position bounds have width
exactly 2.40 = the ±1.2 floor, meaning the data-driven percentile is INSIDE the floor for
nearly every position. If natives really cluster within ±0.2, a ±1.2 tolerance can only de
tect displacements larger than that -- and shift1 moves the centroid by ~1.0.

Measure the native offset distribution, then re-run the joint rule with tighter floors
(pure percentile, no floor) to see the attainable trade-off.
"""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from sentence_standard import drop_centroid_offset, gate_contour, judge  # noqa: E402

CACHE = os.path.join(AC, "dataset", "jvs_contours_all100.npz")
DB_NPZ = os.path.join(AC, "dataset", "jvs_sentence_std_100.npz")
DB_JSON = os.path.join(AC, "dataset", "jvs_sentence_std_100.json")
SEED, BUILD_FRAC, POS_ALPHA_BUDGET = 0, 0.8, 0.04


def corrupt(v, mode):
    dd = np.diff(v)
    k = int(np.argmin(dd))
    if mode == "flatten":
        return np.maximum.accumulate(v)
    w = v.copy()
    lo, hi = max(k - 1, 0), min(k + 3, len(w))
    w[lo:hi] = np.roll(w[lo:hi], 1 if mode == "shift1" else 2)
    return w


def main():
    d = np.load(CACHE, allow_pickle=True)
    raw = {}
    for k in d.files:
        u, s = k.split("|")
        raw.setdefault(u, {})[s] = d[k]
    tdb = np.load(DB_NPZ, allow_pickle=True)
    meta = json.load(open(DB_JSON, encoding="utf-8"))
    spks = sorted({s for u in raw for s in raw[u]})
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(spks))
    n_b = int(round(BUILD_FRAC * len(spks)))
    build = {spks[i] for i in perm[:n_b]}
    hold = [spks[i] for i in perm[n_b:]]

    # ---- native centroid offsets on BUILD --------------------------------------------
    all_abs, widths = [], []
    per_pos = {}
    for u, m in meta["sentences"].items():
        cons = m.get("downsteps") or []
        if not cons or u not in tdb.files:
            continue
        n = len(tdb[u])
        per = [v for s, v in raw.get(u, {}).items() if s in build and len(v) == n]
        if len(per) < 20:
            continue
        M = len(cons)
        alpha = POS_ALPHA_BUDGET / max(M, 1)
        for j, p in enumerate(cons):
            offs = []
            for v in per:
                st = np.asarray(v, float)
                vg, _ = gate_contour(st - np.nanmedian(st))
                off, wsum = drop_centroid_offset(vg, p)
                if np.isfinite(off) and wsum > 1e-6:
                    offs.append(off)
            if len(offs) < 10:
                continue
            arr = np.array(offs)
            all_abs.extend(np.abs(arr).tolist())
            lo_q, hi_q = np.percentile(arr, [alpha * 100, (1 - alpha) * 100])
            widths.append(hi_q - lo_q)
            per_pos.setdefault(u, []).append((lo_q, hi_q))

    all_abs = np.array(all_abs)
    widths = np.array(widths)
    print(f"母语质心偏移 |offset| 分布（build, n={len(all_abs)}）：")
    for q in (50, 75, 90, 95, 96, 99):
        print(f"  p{q:<2} = {np.percentile(all_abs, q):.3f} 拍")
    print(f"\n数据驱动界限宽度：median {np.median(widths):.2f} 拍，"
          f"p90 {np.percentile(widths, 90):.2f}，max {widths.max():.2f}")
    print(f"  其中宽度 < 2.4（即被 ±1.2 下限覆盖）的比例: "
          f"{(widths < 2.4).mean()*100:.1f}%")

    # ---- joint rule with tighter floors ---------------------------------------------
    print("\n" + "=" * 84)
    print("联合规则（amplitude + position），改变位置下限 floor")
    print("=" * 84)
    print(f"{'floor':>7} {'native':>8} {'shift1':>8} {'shift2':>8} {'flatten':>8}")
    for floor in (1.2, 0.6, 0.3, 0.0):
        bounds = {}
        for u, lst in per_pos.items():
            bounds[u] = [[round(min(lo, -floor), 3), round(max(hi, floor), 3)]
                         for lo, hi in lst]
        st = {"nat": [0, 0], "shift1": [0, 0], "shift2": [0, 0], "flatten": [0, 0]}
        for u in tdb.files:
            cons = meta["sentences"][u].get("downsteps") or []
            if not cons or u not in bounds:
                continue
            m = meta["sentences"][u]
            for s in hold:
                v = raw.get(u, {}).get(s)
                if v is None or len(v) != len(tdb[u]):
                    continue
                base = v - np.nanmedian(v)
                variants = {"nat": v}
                dd = np.diff(base)
                if len(dd):
                    variants["shift1"] = corrupt(base, "shift1")
                    variants["shift2"] = corrupt(base, "shift2")
                    variants["flatten"] = corrupt(base, "flatten")
                for kind, cv in variants.items():
                    res = judge(cv, tdb[u], cons, 0.870,
                                downstep_bounds=m.get("downstep_bounds"),
                                downstep_pos_bounds=bounds[u],
                                require_local=True, use_position=True)
                    if res.get("ok") is None:
                        continue
                    st[kind][1] += 1
                    if kind == "nat":
                        st[kind][0] += int(res["ok"])
                    else:
                        st[kind][0] += int(not res["ok"])
        nat = st["nat"][0] / max(st["nat"][1], 1)
        d1 = st["shift1"][0] / max(st["shift1"][1], 1)
        d2 = st["shift2"][0] / max(st["shift2"][1], 1)
        df = st["flatten"][0] / max(st["flatten"][1], 1)
        print(f"{floor:7.1f} {nat*100:7.1f}% {d1*100:7.1f}% {d2*100:7.1f}% {df*100:7.1f}%")


if __name__ == "__main__":
    main()
