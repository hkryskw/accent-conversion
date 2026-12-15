#!/usr/bin/env python3
"""Does the local downstep check actually buy detection, and at what native cost?

Compares three decision rules on identical data:
  global      r >= threshold                     (historical)
  local       every consensus downstep >= its calibrated bound
  combined    global AND local

Measured on
  * hold-out NATIVE contours  -> false-positive rate (must stay <= 10%)
  * corrupted natives         -> shift1 / shift2 / flatten detection

Everything reuses dataset/jvs_contours_all100.npz; no JVS re-extraction.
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
SEED = 0
BUILD_FRAC = 0.8


def load():
    d = np.load(CACHE, allow_pickle=True)
    raw = {}
    for k in d.files:
        u, s = k.split("|")
        raw.setdefault(u, {})[s] = d[k]
    return raw


def corrupt(v, mode):
    dd = np.diff(v)
    k = int(np.argmin(dd))
    if mode == "flatten":
        return np.maximum.accumulate(v)
    w = v.copy()
    lo, hi = max(k - 1, 0), min(k + 3, len(v))
    w[lo:hi] = np.roll(v[lo:hi], 1 if mode == "shift1" else 2)
    return w


def main():
    raw = load()
    tdb = np.load(DB_NPZ, allow_pickle=True)
    meta = json.load(open(DB_JSON, encoding="utf-8"))
    spks = sorted({s for u in raw for s in raw[u]})
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(spks))
    n_b = int(round(BUILD_FRAC * len(spks)))
    hold = [spks[i] for i in perm[n_b:]]

    if "local_downstep" not in meta:
        raise SystemExit("先跑 scripts/calibrate_local_downsteps.py")

    def run(u, contour, thr, require_local):
        m = meta["sentences"][u]
        return judge(contour, tdb[u], m.get("downsteps") or [], thr,
                     downstep_bounds=m.get("downstep_bounds"),
                     require_local=require_local)

    # collect per-sample results for clean natives and for each corruption
    thr_grid = [0.80, 0.838, 0.85, 0.862, 0.87, 0.88]
    clean = []
    bad = {k: [] for k in ("shift1", "shift2", "flatten")}
    for u in tdb.files:
        tmpl = tdb[u]
        for s in hold:
            v = raw.get(u, {}).get(s)
            if v is None or len(v) != len(tmpl):
                continue
            clean.append(run(u, v, 0.0, False))
            base = v - np.nanmedian(v)
            for mode in bad:
                bad[mode].append(run(u, corrupt(base, mode), 0.0, False))

    print(f"留出母语样本 {len(clean)}，破坏样本各 {len(bad['shift1'])}\n")

    def rate(rows, thr, require_local, invert=False):
        n_pass = 0
        tot = 0
        for res in rows:
            if res.get("r") is None:
                continue
            tot += 1
            okg = res["r"] >= thr
            lok = res.get("local_ok")
            ok = (okg and (lok is not False)) if require_local else okg
            n_pass += int(ok)
        return n_pass / max(tot, 1)

    print("=" * 78)
    print("A. 母语假阳性（越低越好）与破坏检出率（越高越好）")
    print("=" * 78)
    print(f"{'rule':28} {'native pass':>12} {'shift1':>8} {'shift2':>8} {'flatten':>8}")
    for thr in thr_grid:
        for require_local, name in ((False, f"global r>={thr:.3f}"),
                                    (True, f"global+local r>={thr:.3f}")):
            np_ = rate(clean, thr, require_local)
            d1 = 1 - rate(bad["shift1"], thr, require_local)
            d2 = 1 - rate(bad["shift2"], thr, require_local)
            df = 1 - rate(bad["flatten"], thr, require_local)
            print(f"{name:28} {np_*100:11.1f}% {d1*100:7.1f}% {d2*100:7.1f}% "
                  f"{df*100:7.1f}%")
        print()

    print("=" * 78)
    print("B. 仅局部判据的母语通过率（阈值无关）")
    print("=" * 78)
    lok = [r.get("local_ok") for r in clean if r.get("local_ok") is not None]
    print(f"  留出母语中局部核验全过的比例: {np.mean(lok)*100:.1f}%  (n={len(lok)})")
    fails = [r for r in clean if r.get("local_ok") is False]
    if fails:
        cnt = {}
        for r in fails:
            for p in r.get("local_fail") or []:
                cnt[p] = cnt.get(p, 0) + 1
        print(f"  失败样本 {len(fails)}，最常见失败位置: "
              f"{sorted(cnt.items(), key=lambda kv: -kv[1])[:5]}")

    print()
    print("=" * 78)
    print("C. 局部核验在破坏样本上的检出（它是针对错位设计的）")
    print("=" * 78)
    for mode in ("shift1", "shift2", "flatten"):
        lk = [r.get("local_ok") for r in bad[mode] if r.get("local_ok") is not None]
        print(f"  {mode:8} 局部核验检出率 {100 - np.mean(lk)*100:5.1f}%")


if __name__ == "__main__":
    main()
