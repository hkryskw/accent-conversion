#!/usr/bin/env python3
"""Calibrate a LOCAL downstep lower bound per (sentence, consensus downstep).

Why local: the global contour correlation over ~40 morae is dominated by the other morae,
so a single downstep displaced by 1-2 positions barely moves it (measured 28-41% detection
for shift1/shift2). A local test asks the right question instead -- "at THIS consensus
position, does the speaker actually produce a fall at least as deep as natives do?"

Calibration protocol (deliberately leak-free)
---------------------------------------------
* Identical speaker split to overnight_expand_templates.py: seed=0, 80/20, BUILD only.
  The hold-out 20 speakers are never touched here, so every pass rate measured later on
  them is honest.
* Contours go through the SAME processing `judge` uses: median-centre -> outlier gate ->
  isolated-NaN linear interpolation -> np.diff.
* For consensus position p (1-based mora index, so diff index p-1) take the tolerance
  window diff[p-2 : p+1] and record its largest fall, `min(window)`. The window exists
  because a native may place the downstep one mora either side.
* Bonferroni over the M consensus positions of that sentence: allow a family-wise 8%
  failure, i.e. q = 100 * (1 - 0.08 / max(M, 1)) per position.
* The hard cap -2.0 st keeps a lenient percentile from declaring "no fall required".
  min(pctl, -2.0) picks the stricter of the two (more negative == deeper fall required).

Writes `downstep_bounds` into dataset/jvs_sentence_std_100.json, aligned with `downsteps`,
leaving every existing field untouched.
"""
import json
import os
import sys

import numpy as np

AC = "/mnt/d/自研模型/accent-conversion"
sys.path.insert(0, os.path.join(AC, "scripts"))
from sentence_standard import (_fill_isolated_nan, drop_centroid_offset,  # noqa: E402
                               gate_contour, POS_BASE_TOL)

CACHE = os.path.join(AC, "dataset", "jvs_contours_all100.npz")
DB_JSON = os.path.join(AC, "dataset", "jvs_sentence_std_100.json")
DB_NPZ = os.path.join(AC, "dataset", "jvs_sentence_std_100.npz")

BUILD_FRAC = 0.8           # must match overnight_expand_templates.py
SEED = 0
FAMILYWISE_ERR = 0.08      # amplitude test budget
POS_FAMILYWISE_ERR = 0.04  # position test budget (tighter: it is the new constraint)
HARD_CAP_ST = -2.0
POS_BASE_TOL = 1.2         # re-exported from sentence_standard below


def speaker_split():
    d = np.load(CACHE, allow_pickle=True)
    raw = {}
    for k in d.files:
        u, s = k.split("|")
        raw.setdefault(u, {})[s] = d[k]
    spks = sorted({s for u in raw for s in raw[u]})
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(spks))
    n_b = int(round(BUILD_FRAC * len(spks)))
    build = [spks[i] for i in perm[:n_b]]
    hold = [spks[i] for i in perm[n_b:]]
    return raw, build, hold


def per_position_falls(contour, positions):
    """Largest fall within +/-1 mora of each 1-based position (NaN if none)."""
    st = np.asarray(contour, dtype=float)
    v = st - np.nanmedian(st)
    vg, _ = gate_contour(v)
    filled = _fill_isolated_nan(vg)
    diffs = np.diff(filled)
    out = []
    for p in positions:
        lo = max(0, p - 2)
        hi = min(len(diffs), p + 1)
        win = diffs[lo:hi]
        fin = win[np.isfinite(win)]
        out.append(float(fin.min()) if fin.size else float("nan"))
    return out


def main():
    raw, build, hold = speaker_split()
    tdb = np.load(DB_NPZ, allow_pickle=True)
    meta = json.load(open(DB_JSON, encoding="utf-8"))
    build_set = set(build)

    print(f"build speakers {len(build)} / hold {len(hold)} (seed {SEED}); "
          f"sentences {len(meta['sentences'])}")

    updated = 0
    for u, m in meta["sentences"].items():
        cons = list(m.get("downsteps") or [])
        if not cons:
            m["downstep_bounds"] = []
            continue
        if u not in tdb.files:
            continue
        n_need = len(tdb[u])
        per = {s: v for s, v in raw.get(u, {}).items()
               if s in build_set and len(v) == n_need}
        if len(per) < 20:
            print(f"  skip {u}: only {len(per)} build speakers")
            m["downstep_bounds"] = [None] * len(cons)
            continue
        falls = np.array([per_position_falls(v, cons) for v in per.values()])
        bounds = []
        M = len(cons)
        q = 100.0 * (1.0 - FAMILYWISE_ERR / max(M, 1))
        for j in range(M):
            col = falls[:, j]
            col = col[np.isfinite(col)]
            if col.size < 10:
                bounds.append(None)
                continue
            pctl = float(np.percentile(col, q))
            bounds.append(round(min(pctl, HARD_CAP_ST), 3))
        m["downstep_bounds"] = bounds
        m["bound_q"] = round(q, 2)
        m["bound_n"] = int(falls.shape[0])

        # ---- centroid POSITION bounds ------------------------------------------------
        # Calibrated only on build samples that actually produced a measurable fall:
        # a speaker with no fall there has no centroid, and including NaNs would bias the
        # interval. alpha mirrors the amplitude test's family-wise budget.
        offsets = [[] for _ in range(M)]
        for v in per.values():
            st = np.asarray(v, dtype=float)
            vg, _ = gate_contour(st - np.nanmedian(st))
            for j, p in enumerate(cons):
                off, wsum = drop_centroid_offset(vg, p)
                if np.isfinite(off) and wsum > 1e-6:
                    offsets[j].append(off)
        alpha = POS_FAMILYWISE_ERR / max(M, 1)
        pos_bounds = []
        for j in range(M):
            col = np.array(offsets[j], dtype=float)
            col = col[np.isfinite(col)]
            if col.size < 10:
                pos_bounds.append([-POS_BASE_TOL, POS_BASE_TOL])
                continue
            lo_q, hi_q = np.percentile(col, [alpha * 100.0, (1.0 - alpha) * 100.0])
            pos_bounds.append([round(min(float(lo_q), -POS_BASE_TOL), 3),
                               round(max(float(hi_q), POS_BASE_TOL), 3)])
        m["downstep_pos_bounds"] = pos_bounds
        m["pos_alpha"] = round(alpha, 5)
        m["pos_n"] = [len(x) for x in offsets]
        updated += 1

    meta["local_downstep"] = {
        "seed": SEED, "build_frac": BUILD_FRAC,
        "familywise_err": FAMILYWISE_ERR, "hard_cap_st": HARD_CAP_ST,
        "pos_familywise_err": POS_FAMILYWISE_ERR, "pos_base_tol": POS_BASE_TOL,
        "window": "diff[max(0,p-2):min(len,p+1)]",
        "centroid_window": "diff[max(0,p-3):min(len,p+2)], weight=(-diff)^2",
        "note": "calibrated on BUILD speakers only; hold-out never used",
    }
    json.dump(meta, open(DB_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"updated {updated} sentences -> {DB_JSON}")

    # show the hardest / easiest bounds
    rows = []
    for u, m in meta["sentences"].items():
        for p, b in zip(m.get("downsteps") or [], m.get("downstep_bounds") or []):
            if b is not None:
                rows.append((u, p, b))
    rows.sort(key=lambda r: r[2])
    print(f"\ndownstep bounds: n={len(rows)}  "
          f"min {rows[0][2]:.2f}  median {np.median([r[2] for r in rows]):.2f}  "
          f"max {rows[-1][2]:.2f}")
    print("\n最严格的 5 个（要求降幅最大）：")
    for u, p, b in rows[:5]:
        print(f"  {u} 第{p}拍后  需降 {b:+.2f} st")
    print("最宽松的 5 个：")
    for u, p, b in rows[-5:]:
        print(f"  {u} 第{p}拍后  需降 {b:+.2f} st")


if __name__ == "__main__":
    main()
