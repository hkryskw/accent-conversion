#!/usr/bin/env python3
"""Sensitivity: does the +/-1 tolerance window itself blind the local check?

Hypothesis: the window that makes the test fair to natives (they place a downstep one mora
either side) also ABSORBS a 1-mora displacement, so shift1/shift2 are barely detected.
Test by re-calibrating in memory with a narrow window (exact position only) and comparing
native cost vs detection.

Nothing is written to disk; the JSON stays as calibrated.
"""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from sentence_standard import _fill_isolated_nan, gate_contour  # noqa: E402

CACHE = os.path.join(AC, "dataset", "jvs_contours_all100.npz")
DB_NPZ = os.path.join(AC, "dataset", "jvs_sentence_std_100.npz")
DB_JSON = os.path.join(AC, "dataset", "jvs_sentence_std_100.json")
SEED, BUILD_FRAC, FWE, CAP = 0, 0.8, 0.08, -2.0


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

    def falls(v, positions, half):
        st = np.asarray(v, float)
        vg, _ = gate_contour(st - np.nanmedian(st))
        diffs = np.diff(_fill_isolated_nan(vg))
        out = []
        for p in positions:
            lo = max(0, p - 1 - half)
            hi = min(len(diffs), p + half)
            win = diffs[lo:hi]
            fin = win[np.isfinite(win)]
            out.append(float(fin.min()) if fin.size else np.nan)
        return out

    def calibrate(half):
        bounds = {}
        for u, m in meta["sentences"].items():
            cons = m.get("downsteps") or []
            if not cons or u not in tdb.files:
                continue
            n = len(tdb[u])
            per = [v for s, v in raw.get(u, {}).items() if s in build and len(v) == n]
            if len(per) < 20:
                continue
            arr = np.array([falls(v, cons, half) for v in per])
            q = 100.0 * (1.0 - FWE / max(len(cons), 1))
            b = []
            for j in range(len(cons)):
                col = arr[:, j]
                col = col[np.isfinite(col)]
                b.append(round(min(float(np.percentile(col, q)), CAP), 3)
                         if col.size >= 10 else None)
            bounds[u] = b
        return bounds

    def evaluate(half, bounds):
        nat_pass = nat_tot = 0
        det = {k: [0, 0] for k in ("shift1", "shift2", "flatten")}
        for u in tdb.files:
            cons = meta["sentences"][u].get("downsteps") or []
            if not cons or u not in bounds:
                continue
            b = bounds[u]
            for s in hold:
                v = raw.get(u, {}).get(s)
                if v is None or len(v) != len(tdb[u]):
                    continue
                variants = {"clean": v}
                base = v - np.nanmedian(v)
                dd = np.diff(base)
                if len(dd):
                    k = int(np.argmin(dd))
                    for mode in ("shift1", "shift2"):
                        w = base.copy()
                        lo, hi = max(k - 1, 0), min(k + 3, len(w))
                        w[lo:hi] = np.roll(w[lo:hi], 1 if mode == "shift1" else 2)
                        variants[mode] = w
                    variants["flatten"] = np.maximum.accumulate(base)
                for name, cv in variants.items():
                    f = falls(cv, cons, half)
                    okall = True
                    for got, bd in zip(f, b):
                        if bd is None:
                            continue
                        if not (np.isfinite(got) and got <= bd):
                            okall = False
                            break
                    if name == "clean":
                        nat_tot += 1
                        nat_pass += int(okall)
                    else:
                        det[name][1] += 1
                        det[name][0] += int(not okall)
        return nat_pass / max(nat_tot, 1), {
            k: v[0] / max(v[1], 1) for k, v in det.items()}

    print(f"{'window':10} {'native pass':>12} {'shift1':>8} {'shift2':>8} {'flatten':>8}")
    print("-" * 54)
    for half, label in ((1, "+/-1 (当前)"), (0, "exact only")):
        b = calibrate(half)
        npass, det = evaluate(half, b)
        print(f"{label:10} {npass*100:11.1f}% {det['shift1']*100:7.1f}% "
              f"{det['shift2']*100:7.1f}% {det['flatten']*100:7.1f}%")

    print("\n注：这是纯局部判据（不含全局 r），阈值已按同一 Bonferroni 标定。")


if __name__ == "__main__":
    main()
