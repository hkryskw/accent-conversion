#!/usr/bin/env python3
"""Build gender-matched native templates for the 100 parallel sentences.

Measured first (evaluate_gender_contours.py): male and female median contours correlate
0.9756, so the SHAPE is shared and a separate model has little to learn. But the per-mora
spread inside the female group is 2.14 st versus 3.06 st for males -- a female-only median
is therefore a sharper standard for a female learner. That is where the gain is.

Each template is built from 80% of that gender's speakers and the 90%-native-pass threshold
is calibrated on the held-out 20%, so the threshold is measured rather than assumed.
"""
import json
import os

import numpy as np
import pandas as pd

AC = "/mnt/d/自研模型/accent-conversion"
DS = os.path.join(AC, "dataset")
CACHE = os.path.join(DS, "jvs_contours_all100.npz")
SEED = 0
BUILD_FRAC = 0.8
TARGET_NATIVE_PASS = 0.90
DEFAULT_THRESHOLDS = {"male": 0.870, "female": 0.870}


def main():
    d = np.load(CACHE, allow_pickle=True)
    per_utt = {}
    for k in d.files:
        u, s = k.split("|")
        per_utt.setdefault(u, {})[s] = d[k]

    pairs = pd.read_parquet(os.path.join(DS, "pairs.parquet"),
                            columns=["spk_id", "gender", "subset"])
    gmap = (pairs[pairs.subset == "parallel100"]
            .drop_duplicates("spk_id").set_index("spk_id")["gender"].to_dict())

    for gender, tag in (("F", "female"), ("M", "male")):
        spks = sorted(s for s, g in gmap.items() if g == gender)
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(len(spks))
        n_b = int(round(BUILD_FRAC * len(spks)))
        build = {spks[i] for i in perm[:n_b]}
        hold = [spks[i] for i in perm[n_b:]]
        print(f"\n=== {tag}: {len(spks)} speakers -> build {len(build)} / hold {len(hold)}")

        tmpl, per_sentence = {}, {}
        rs = []
        for u, byspk in sorted(per_utt.items()):
            arr = [c for s, c in byspk.items() if s in build]
            if len(arr) < 10:
                continue
            T = np.nanmedian(np.array(arr, dtype=float), axis=0)
            ok = np.isfinite(T)
            if ok.sum() < 5:
                continue
            T = T - np.nanmean(T[ok])
            tmpl[u] = T
            # held-out natives of the SAME gender against this template
            hr = []
            for s in hold:
                c = byspk.get(s)
                if c is None or len(c) != len(T):
                    continue
                m = np.isfinite(c) & np.isfinite(T)
                if m.sum() < 5:
                    continue
                hr.append(float(np.corrcoef(c[m] - np.nanmean(c[m]),
                                            T[m] - np.nanmean(T[m]))[0, 1]))
            if hr:
                rs.extend(hr)
            per_sentence[u] = {"morae": int(len(T)),
                               "n_speakers": int(len(arr)),
                               "median_r": round(float(np.median(hr)), 4) if hr else None}
        if not tmpl:
            print(f"  {tag}: no templates built")
            continue
        rs = np.array(rs)
        thr = float(np.percentile(rs, (1 - TARGET_NATIVE_PASS) * 100))
        np.savez(os.path.join(DS, f"jvs_sentence_std_100_{tag}.npz"), **tmpl)
        meta = {"gender": tag, "thresholds": {"pass_90": round(thr, 3)},
                "threshold": round(thr, 3),
                "n_build_speakers": len(build), "n_hold_speakers": len(hold),
                "hold_native_mean_r": round(float(rs.mean()), 4),
                "hold_native_p10_r": round(float(np.percentile(rs, 10)), 4),
                "hold_native_pass_at_thr": round(float(np.mean(rs >= thr)), 4),
                "sentences": per_sentence}
        json.dump(meta, open(os.path.join(DS, f"jvs_sentence_std_100_{tag}.json"), "w",
                             encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"  templates {len(tmpl)}  held-out native mean r {rs.mean():.4f}  "
              f"p10 {np.percentile(rs,10):.4f}")
        print(f"  threshold for {int(TARGET_NATIVE_PASS*100)}% native pass: "
              f"{thr:.3f}  (current {DEFAULT_THRESHOLDS[tag]:.3f})")


if __name__ == "__main__":
    main()
