#!/usr/bin/env python3
"""Four-rule comparison for the local downstep POSITION test.

Rules (all on the same 1998 hold-out natives + the same corrupted variants):
  1  global r >= 0.870                                    (baseline)
  2  + local amplitude only                               (previous round)
  3  + local amplitude + centroid position                (this round)
  4  rule 3 but global threshold relaxed to 0.860         (can the joint test be paid for?)

Corruptions are identical to evaluate_delta_metric.py so numbers stay comparable:
shift1/shift2 roll the widest-fall neighbourhood by 1/2 morae, flatten removes all falls.
"""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from sentence_standard import judge  # noqa: E402

CACHE = os.path.join(AC, "dataset", "jvs_contours_all100.npz")
DB_NPZ = os.path.join(AC, "dataset", "jvs_sentence_std_100.npz")
DB_JSON = os.path.join(AC, "dataset", "jvs_sentence_std_100.json")
SEED, BUILD_FRAC = 0, 0.8


def corrupt(v, mode):
    dd = np.diff(v)
    k = int(np.argmin(dd))
    if mode == "flatten":
        return np.maximum.accumulate(v)
    w = v.copy()
    lo, hi = max(k - 1, 0), min(k + 3, len(v))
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
    if "local_downstep" not in meta:
        raise SystemExit("先跑 scripts/calibrate_local_downsteps.py")

    spks = sorted({s for u in raw for s in raw[u]})
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(spks))
    hold = [spks[i] for i in perm[int(round(BUILD_FRAC * len(spks))):]]

    n_pos_written = sum(1 for m in meta["sentences"].values()
                        if m.get("downstep_pos_bounds"))
    pos_all = [b for m in meta["sentences"].values()
               for b in (m.get("downstep_pos_bounds") or [])]
    if pos_all:
        loos = np.array([b[1] - b[0] for b in pos_all])
        print(f"位置界限已写入 {n_pos_written} 句；宽度 mean {loos.mean():.2f} 拍 "
              f"min {loos.min():.2f} max {loos.max():.2f}")
        print(f"  最窄 3 个: {sorted(pos_all, key=lambda b: b[1]-b[0])[:3]}")
        print(f"  最宽 3 个: {sorted(pos_all, key=lambda b: b[1]-b[0])[-3:]}\n")

    def evaluate(u, contour, thr, require_local, use_position):
        m = meta["sentences"][u]
        return judge(contour, tdb[u], m.get("downsteps") or [], thr,
                     downstep_bounds=m.get("downstep_bounds"),
                     downstep_pos_bounds=m.get("downstep_pos_bounds"),
                     require_local=require_local, use_position=use_position)

    RULES = [
        ("1 global r>=0.870", 0.870, False, False),
        ("2 +local amp r>=0.870", 0.870, True, False),
        ("3 +local amp+pos r>=0.870", 0.870, True, True),
        ("4 +local amp+pos r>=0.860", 0.860, True, True),
    ]

    stats = {name: {"nat": [0, 0], "shift1": [0, 0], "shift2": [0, 0],
                    "flatten": [0, 0]} for name, *_ in RULES}

    for u in tdb.files:
        cons = meta["sentences"][u].get("downsteps") or []
        tmpl = tdb[u]
        for s in hold:
            v = raw.get(u, {}).get(s)
            if v is None or len(v) != len(tmpl):
                continue
            base = v - np.nanmedian(v)
            variants = {"nat": v}
            dd = np.diff(base)
            if len(dd):
                variants["shift1"] = corrupt(base, "shift1")
                variants["shift2"] = corrupt(base, "shift2")
                variants["flatten"] = corrupt(base, "flatten")
            for name, thr, req, usepos in RULES:
                for kind, cv in variants.items():
                    res = evaluate(u, cv, thr, req, usepos)
                    if res.get("ok") is None:
                        continue
                    st = stats[name][kind]
                    st[1] += 1
                    if kind == "nat":
                        st[0] += int(res["ok"])
                    else:
                        st[0] += int(not res["ok"])

    print("=" * 92)
    print(f"{'rule':30} {'native pass':>12} {'shift1':>8} {'shift2':>8} "
          f"{'flatten':>8}  {'达标?':>6}")
    print("-" * 92)
    for name, *_ in RULES:
        st = stats[name]
        nat = st["nat"][0] / max(st["nat"][1], 1)
        d1 = st["shift1"][0] / max(st["shift1"][1], 1)
        d2 = st["shift2"][0] / max(st["shift2"][1], 1)
        df = st["flatten"][0] / max(st["flatten"][1], 1)
        ok = "✅" if (nat >= 0.90 and min(d1, d2) >= 0.85) else "✗"
        print(f"{name:30} {nat*100:11.1f}% {d1*100:7.1f}% {d2*100:7.1f}% "
              f"{df*100:7.1f}%  {ok:>6}")

    print("\n达标 = 母语通过率 >= 90% 且 shift1/shift2 检出均 >= 85%")
    print(f"样本量：native {stats[RULES[0][0]]['nat'][1]}，"
          f"各破坏 {stats[RULES[0][0]]['shift1'][1]}")


if __name__ == "__main__":
    main()
